# vllm-ascend-qwen4-a2

在 **Ascend 910B3（A2，64 GiB HBM）** 上部署与优化 **Qwen4 系列模型**的独立补丁、启动脚本与基准测试仓库（Apache-2.0）。

- **实测权重来源**：[Eco-Tech/Qwen4-35B-A3B-w4a8c8](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8c8)（约 44 GiB，基于 [Qwen/Qwen4-35B-A3B](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B) 由 [msModelSlim 26.1.0](https://gitcode.com/Ascend/msmodelslim) 量化，原生开启 `INT8_C8` 量化 KV Cache 与 `W8A8_DYNAMIC` 线性层，Apache-2.0；本仓库不包含权重文件）
- **基座镜像**：`quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1`（`vllm-ascend@4ec488863` / `vllm@4cc0dd4` / CANN `9.3.0.P253` / Python `3.12.13`）
- **侵入范围**：仅维护 15 个 `vllm-ascend` 补丁（`0001–0015`），**`vllm` 零侵入**；通过 `models/<variant>.conf` 与 `docs/` 模块化扩展后续 Qwen4 规格与部署拓扑。

---

## 支持矩阵与文档导航

| 模型 | 部署模式 | 启动脚本 / 配置 | 核心实测亮点（`512K`, `MTP=2`, 静态核优化） | 详细文档与实测 |
|---|---|---|---|---|
| `Qwen4-35B-A3B-w4a8c8` | **单卡 `TP=1` 混跑** | `start-server.sh` + `models/35b-a3b.conf` | 单卡 KV 容量 **`2.54M tokens`（`4.84× @ 512K`）**；冷 Prefill **`12.0K tok/s`**（`30K c=4`）；`8K/256K` 单流 ITL **`18.27 / 18.82 ms`**（纯 Decode `c=32` **`45.89 ms`**）；`Multi-Needle 15/15` | [docs/35b-a3b-tp1.md](docs/35b-a3b-tp1.md) |
| `Qwen4-35B-A3B-w4a8c8` | **单机 PD 分离（任意 `xP+yD`）** | `start-pd.sh` + `bench/pd_vs_colocated_bench.py` | **`5P3D`**：冷 Prefill **`58.7K tok/s`**（`121K` **`51.6K tok/s`**）；**`2P6D`**：`c=96/192` ITL **`31.73 / 36.40 ms`**、`128K c=1` **`17.88 ms`**；128K 跨卡传输 **`96 ms`（`1.57 GB`）** | [docs/35b-a3b-pd.md](docs/35b-a3b-pd.md) |
| Qwen4 其他尺寸规格 | 按需扩展 | `models/<variant>.conf` | 规划中 | — |

---

## 公共前置步骤（所有部署模式共用）

### 0. 下载量化权重

```bash
modelscope download --model Eco-Tech/Qwen4-35B-A3B-w4a8c8 --local_dir /path/to/Qwen4-35B-A3B-w4a8c8
```

### 1. 准备带补丁的 `vllm-ascend` 源码树

从基座镜像导出源码并按 `series.conf` 依次应用 `patches/0001–0015`：

```bash
# 从镜像提取 vllm-ascend 源码到 ./tree-v0350/vllm-ascend
mkdir -p ./tree-v0350
docker run --rm --entrypoint bash -v "$(pwd)/tree-v0350:/out" \
  quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1 \
  -c "cp -a /vllm-workspace/vllm-ascend /out/vllm-ascend"

# 按顺序打入 15 个补丁
cd ./tree-v0350/vllm-ascend
while read -r p; do
  [[ -z "$p" || "$p" == \#* ]] && continue
  git apply --whitespace=nowarn "../../patches/$p"
done < ../../series.conf
```

### 2. 选择部署模式启动

- **单卡 `TP=1` 混跑**：见 [docs/35b-a3b-tp1.md](docs/35b-a3b-tp1.md)（使用 `start-server.sh`）
- **单机 `xP+yD` PD 分离（含 `5P3D` / `2P6D` / `2P2D` / `1P1D`）**：见 [docs/35b-a3b-pd.md](docs/35b-a3b-pd.md)（使用 `start-pd.sh`）

---

## 补丁清单与开源来源

所有补丁均遵循 **Apache-2.0** 协议，详细说明见 [patches/MANIFEST.md](patches/MANIFEST.md)：

| 补丁 | 核心内容 | 来源 / 致谢 |
|---|---|---|
| `0001` | 静态核（`static_kernel`）编译产物持久化缓存，重启秒级加载跳过重复编译 | 自研移植（[vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2)） |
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
| `0013` | PD Proxy 支持 Decode 侧前缀亲和、无偏斜均衡 LRU 与非对称过载溢出保护 | 上游 [vllm-ascend#27287](https://github.com/vllm-project/vllm-ascend/pull/27287) |
| `0014` | 主模型 `lm_head` 转 `FRACTAL_NZ` + MTP 隐状态快速缓冲 + Triton 融合 GBSA 元数据准备 | 上游 [vllm-ascend#27039](https://github.com/vllm-project/vllm-ascend/pull/27039) + [#27040](https://github.com/vllm-project/vllm-ascend/pull/27040)（本仓库适配 `v0.35.0rc1`） |
| `0015` | 放开单卡/混部模式下 `INT8_C8` 量化 KV 的 Union BF16 Prefill 门控，消除长文与并发 Prefill 回退 | 自研原创 |

---

## License

本仓库所有脚本、配置与补丁均采用 [Apache-2.0](LICENSE) 开源许可。
