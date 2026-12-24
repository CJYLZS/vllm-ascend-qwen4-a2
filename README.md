# vllm-ascend-qwen4-a2

在 **Ascend 910B3（A2，64 GiB HBM）** 上部署与优化 **Qwen4 系列模型**的独立补丁与启动脚本仓库（Apache-2.0）。

- **当前首发规格**：`Qwen4-35B-A3B-w4a8`（**单卡 `TP=1`**，支持 `512K` 上下文、`MTP=2`、`PLE CPU Offload`、`static_kernel` 秒级快启）
- **实测权重来源**：[Eco-Tech/Qwen4-35B-A3B-w4a8](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8)（约 46 GiB，基于 [Qwen/Qwen4-35B-A3B](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B) 由 [msModelSlim 26.1.0](https://gitcode.com/Ascend/msmodelslim) 量化，Apache-2.0；本仓库不包含权重文件）
- **基座镜像**：`quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1`（`vllm-ascend@4ec488863` / `vllm@4cc0dd4` / CANN `9.3.0.P253` / Python `3.12.13`）
- **侵入范围**：仅维护 12 个 `vllm-ascend` 补丁（`0001–0012`），**`vllm` 零侵入**；通过 `models/<variant>.conf` 扩展后续 Qwen4 规格与部署模式。

## 支持矩阵 & Roadmap

| 模型 | 部署拓扑 | 配置文件 | 单流 ITL (`8K / 256K`) | `c=32` 实测聚合 (`8K`) | 状态 |
|---|---|---|---:|---:|---|
| `Qwen4-35B-A3B-w4a8` | 单卡 `TP=1` (`512K`, `MTP=2`, `SK=1`) | `models/35b-a3b.conf` | **18.26 / 18.98 ms** | **1,351.3 tok/s** | 已发布 (`v0.1.0`) |
| `Qwen4-35B-A3B-w4a8` | 双卡 `TP=2` / 单机 PD 分离 | 规划中 | — | — | 计划中 |
| Qwen4 其他尺寸规格 | 按需扩展 `models/<variant>.conf` | 规划中 | — | — | 计划中 |

---

## 实测性能（单卡 910B3，`TP=1`，`512K` 上下文，`MTP=2`，`STATIC_KERNEL=1`）

### 1. Decode 稳态吞吐与时延

> 以下由 `bench.py` 实测（`reps=3` 取中位数，Prefix Cache 预热 / 共享前缀稳态 Decode，`ignore_eos=True`）。`每步 ITL` 为引擎单步耗时（`ITL_step`，ms/步）；为消除 MTP 接受率 `A_spec` 随采样内容的波动，单流与聚合吞吐统一按固定 `A = 2.0 / 2.5 / 3.0` 归一化：`TPS_stream(A) = 1000 * A / ITL_step`，`TPS_agg(A) = C * TPS_stream(A)`（实测 `A_spec` 落在 `2.06–2.39`）。

#### 短上下文问答（`8K → 1K`）

| 并发 `C` | 每步 ITL (`ms`) | 单流吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 聚合吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 采样 TTFT (`s`) |
|---:|---:|---:|---:|---:|
| 1 | **18.26** | 109.5 / 136.9 / 164.3 | 109.5 / 136.9 / 164.3 | 0.33 |
| 4 | **23.42** | 85.4 / 106.7 / 128.1 | 341.6 / 427.0 / 512.4 | 0.67 |
| 8 | **28.24** | 70.8 / 88.5 / 106.2 | 566.6 / 708.2 / 849.9 | 0.64 |
| 16 | **34.87** | 57.4 / 71.7 / 86.0 | 917.7 / 1,147.1 / 1,376.5 | 0.68 |
| 32 | **47.02** | 42.5 / 53.2 / 63.8 | 1,361.1 / 1,701.4 / 2,041.7 | 1.07 |

*(对比裸 `v0.35.0rc1` 基线：`8K c=1` `26.42 ms → 18.26 ms` **-30.9%**；`c=32` `65.39 ms → 47.02 ms` **-28.1%**，实测聚合吞吐 `908.5 → 1,351.3 tok/s` **+48.7%**)*

#### Agent 多轮对话（`128K → 1K`）

| 并发 `C` | 每步 ITL (`ms`) | 单流吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 聚合吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 采样 TTFT (`s`) |
|---:|---:|---:|---:|---:|
| 1 | **18.83** | 106.2 / 132.8 / 159.3 | 106.2 / 132.8 / 159.3 | 0.38 |
| 4 | **25.08** | 79.7 / 99.7 / 119.6 | 319.0 / 398.7 / 478.5 | 0.77 |
| 8 | **30.58** | 65.4 / 81.8 / 98.1 | 523.2 / 654.0 / 784.8 | 1.19 |
| 16 | **40.05** | 49.9 / 62.4 / 74.9 | 799.0 / 998.8 / 1,198.5 | 1.70 |
| 32 | **56.64** | 35.3 / 44.1 / 53.0 | 1,130.0 / 1,412.4 / 1,694.9 | 2.68 |

#### 长上下文编程（`256K → 1K`）

| 并发 `C` | 每步 ITL (`ms`) | 单流吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 聚合吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 采样 TTFT (`s`) |
|---:|---:|---:|---:|---:|
| 1 | **18.98** | 105.4 / 131.7 / 158.1 | 105.4 / 131.7 / 158.1 | 0.48 |
| 4 | **25.68** | 77.9 / 97.4 / 116.8 | 311.5 / 389.4 / 467.3 | 0.86 |
| 8 | **31.04** | 64.4 / 80.5 / 96.6 | 515.5 / 644.3 / 773.2 | 1.45 |
| 16 | **40.62** | 49.2 / 61.5 / 73.9 | 787.8 / 984.7 / 1,181.7 | 2.01 |
| 32 | **58.60** | 34.1 / 42.7 / 51.2 | 1,092.2 / 1,365.2 / 1,638.2 | 2.65 |

---

### 2. 冷启动 Prefill（`cached_tokens=0`, `max_tokens=1`）

| Prompt 长度 | 单流 `c=1` 吞吐 / TTFT | 多并发峰值吞吐（`c=4` / `c=2`） |
|---:|---:|---:|
| ~7.2K | **7,969.5 tok/s** (`0.91s`) | **10,632.5 tok/s** (`c=4`) |
| ~28.8K | **9,422.9 tok/s** (`3.06s`) | **10,531.4 tok/s** (`c=4`) |
| ~115.2K | **9,392.9 tok/s** (`12.27s`) | **9,634.5 tok/s** (`c=2`) |

---

### 3. 真实任务精度验收（对比裸 `v0.35.0rc1` 冻结基线）

| 评测集 | 裸基线 (`v0.35.0rc1`) | 优化后 (`0001–0012`, `MTP=2`, `SK=1`) | 差值 |
|---|---:|---:|---:|
| **GSM8K (100)** | 99/100 (99.0%) | **99/100 (99.0%)** | `+0.0pp`（0 题翻转） |
| **LongCodeQA (30)** | 24/30 (80.0%) | **23/30 (76.7%)** | `-3.3pp`（+1 / -2 题正常边界波动） |
| **Multi-Needle (15, 16K–256K)** | 15/15 (100.0%) | **15/15 (100.0%)** | `+0.0pp`（0 题翻转） |
| **合计 (145)** | 138/145 (95.2%) | **137/145 (94.5%)** | 无系统性精度损失 |

> 人工核查：GSM8K 100 题与 Multi-Needle 15 题与基线逐题完全一致（0 翻转）；`0009` 仅量化 MTP Draft LM Head（Target 保持 100% BF16），`SK=0` 下同题库为 `139/145 (95.9%)`，`SK=1` 下 LongCodeQA 仅 3 题四选一边界正常波动（`+1 / -2`），无精度漂移。

---

## 快速开始

### 0. 下载量化权重

```bash
modelscope download --model Eco-Tech/Qwen4-35B-A3B-w4a8 --local_dir /path/to/Qwen4-35B-A3B-w4a8
```

### 1. 准备带补丁的 `vllm-ascend` 源码树

从容器导出基线源码并按 `series.conf` 依次应用 `patches/0001–0012`：

```bash
# 从镜像提取 vllm-ascend 源码到 ./tree-v0350/vllm-ascend
mkdir -p ./tree-v0350
docker run --rm --entrypoint bash -v "$(pwd)/tree-v0350:/out" \
  quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1 \
  -c "cp -a /vllm-workspace/vllm-ascend /out/vllm-ascend"

# 按顺序打入 12 个补丁
cd ./tree-v0350/vllm-ascend
while read -r p; do
  [[ -z "$p" || "$p" == \#* ]] && continue
  git apply --whitespace=nowarn "../../patches/$p"
done < ../../series.conf
```

### 2. 启动单卡推理服务

```bash
MODEL=/path/to/Qwen4-35B-A3B-w4a8 \
VARIANT=35b-a3b \
SRC_DIR="$(pwd)/tree-v0350" \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b \
bash start-server.sh
```

> 首次开启 `STATIC_KERNEL=1` 会执行一次静态核编译（约 35–40 分钟）并自动保存 `0001` 快照至 `$CACHE_DIR/static_kernel_install_cache/`；后续重启只需约 **0.6 秒**恢复快照，整机就绪约 2 分钟。调试验证可传 `STATIC_KERNEL=0` 快速拉起。

### 常用环境变量覆盖

| 变量 | 默认值 (`models/35b-a3b.conf`) | 说明 |
|---|---|---|
| `MODEL` | *必填* | 模型权重目录（如 `Qwen4-35B-A3B-w4a8`） |
| `NPU_DEVICES` / `TP` | `0` / `1` | 使用的 NPU 卡号与张量并行数 |
| `PORT` | `8010` | OpenAI API 监听端口 |
| `GPU_UTIL` / `NUM_GPU_BLOCKS_OVERRIDE` | `0.94` / `1109` | 单卡 64 GiB 甜点配置（`27.86 GiB` KV 池 / `1.24M tokens`，锁 block 保证 `0001` 快照精确命中） |
| `SPEC_TOKENS` | `2` | MTP 投机步数（单卡实测 `MTP=2` 综合时延与净吞吐优于 `MTP=3`） |
| `STATIC_KERNEL` | `1` | `1` 启用静态核 + 快照秒级快加载；`0` 跳过静态核快速调试 |
| `MULTISTREAM_SHARED_EXPERT` | `true` | 配合 `0010` 仅在 `num_tokens <= 512`（Decode）启用多流重叠，Prefill 自动关闭 |
| `PGO_SO` | *(可选)* | 注入 PGO 优化 `libpython3.12.so.1.0`，不设置时自动使用容器默认 Python |

---

## 补丁清单与开源来源

所有补丁均遵循 **Apache-2.0** 协议，详细说明见 [patches/MANIFEST.md](patches/MANIFEST.md)：

| 补丁 | 核心内容 | 来源 / 致谢 |
|---|---|---|
| `0001` | `static_kernel` 预装快照持久化与秒级快加载 | 自研移植（[vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2)） |
| `0002` | A2 小批量 `TextGatedResidual` 融合（消除 `~4.1 ms/step` 瓶颈） | 上游 [vllm-ascend#26815](https://github.com/vllm-project/vllm-ascend/pull/26815) |
| `0003` | GDN `in_proj` 融合投影 | 上游 [vllm-ascend#26863](https://github.com/vllm-project/vllm-ascend/pull/26863) |
| `0004` | A2 Triton 块级批处理优化 | 上游 [vllm-ascend#27589](https://github.com/vllm-project/vllm-ascend/pull/27589) |
| `0005` | Qwen4 2D Tiled Triton 核函数 | 上游 [vllm-ascend#27093](https://github.com/vllm-project/vllm-ascend/pull/27093) |
| `0006` | PLE + 投机解码元数据准备优化 | 上游 [vllm-ascend#26923](https://github.com/vllm-project/vllm-ascend/pull/26923) |
| `0007` | PLE KV 组并入 GDN KV 组（`6 → 5` 组） | 参考 [ndsryy/qwen4-35b-a3b-ascend-tp1-opt](https://modelscope.cn/models/ndsryy/qwen4-35b-a3b-ascend-tp1-opt/) 思路重写 |
| `0008` | MoE unpermute 移除冗余 `abs`（位精确无损） | 参考 [ndsryy/qwen4-35b-a3b-ascend-tp1-opt](https://modelscope.cn/models/ndsryy/qwen4-35b-a3b-ascend-tp1-opt/) 思路重写 |
| `0009` | 仅 Draft LM Head W8A8 (`FRACTAL_NZ`) + `LocalArgmaxMixin`（Target 保持 BF16 无损） | 参考 [ndsryy/qwen4-35b-a3b-ascend-tp1-opt](https://modelscope.cn/models/ndsryy/qwen4-35b-a3b-ascend-tp1-opt/) 思路独立实现 |
| `0010` | Shared Expert 多流按 `num_tokens <= 512` 门控（Decode 享并行收益、Prefill 零回退） | 自研原创 |
| `0011` | Qwen4 Triton GDN / Shared Expert Gate-Add / QSA 核优化 | 上游 [vllm-ascend#28188](https://github.com/vllm-project/vllm-ascend/pull/28188) |
| `0012` | QSA RoPE 缓存行融合 Gather Triton 核 | 上游 [vllm-ascend#26924](https://github.com/vllm-project/vllm-ascend/pull/26924) |

---

## License

本仓库所有脚本、配置与补丁均采用 [Apache-2.0](LICENSE) 开源许可。
