# Qwen4-35B-A3B 单卡部署与实测（`TP=1`, `512K`, `MTP=2`）

> 返回主入口：[README.md](../README.md) | 多卡 PD 分离部署：[docs/35b-a3b-pd.md](35b-a3b-pd.md)

- **硬件与基座**：单卡 Ascend 910B3（A2，64 GiB HBM），`TP=1`，`Qwen4-35B-A3B-w4a8`，`max_model_len=524288`（**512K**）。
- **默认开启优化**：静态核编译优化（`STATIC_KERNEL=1`，首次编译后持久化缓存至 `CACHE_DIR`）+ `0002–0006` / `0011–0012` / `0014` 上游融合核、MTP 隐状态快速缓冲、`lm_head FRACTAL_NZ` 与 Triton 融合元数据优化 + `0007` PLE 并入 GDN KV 组（`6 → 5` 组）+ `0008` MoE unpermute 去冗余 `abs` + `0009` 仅 Draft LM Head W8A8 + `0010` Decode 专属 Shared Expert 多流门控 + `PLE CPU Offload`。
- **KV 容量**：默认 `GPU_UTIL=0.94`、`NUM_GPU_BLOCKS_OVERRIDE=1109`，HBM KV 池 **`27.86 GiB`（`1.24M tokens / 2.4× @ 512K`）**；可选 `ENABLE_KV_POOL=1` 扩展 Host RAM 二级缓存（每 `100K tokens` 约占 `2.4 GB` Host RAM）。

---

## 1. 实测数据

### 1.1 Decode 稳态吞吐与时延（`512K` 上下文启动）

> 由 `bench.py` 实测（`reps=3` 取中位数，Prefix Cache 预热 / 共享前缀稳态 Decode，`ignore_eos=True`）。`每步 ITL` 为引擎单步耗时（`ITL_step`，ms/步）；为消除 MTP 接受率 `A_spec` 随采样内容的波动，单流与聚合吞吐统一按固定 **`A = 2.0 / 2.5 / 3.0`** 归一化（本轮实测 `A_spec = 2.06–2.39`）：
> `TPS_stream(A) = 1000 × A / ITL_step`，`TPS_agg(A) = C × TPS_stream(A)`。

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **17.64** | **22.97** | **27.44** | **34.11** | **47.12** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 113.4 / 141.7 / 170.1 | 87.1 / 108.8 / 130.6 | 72.9 / 91.1 / 109.3 | 58.6 / 73.3 / 88.0 | 42.4 / 53.1 / 63.7 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 113.4 / 141.7 / 170.1 | 348.3 / 435.4 / 522.4 | 583.1 / 728.9 / 874.6 | 938.1 / 1,172.7 / 1,407.2 | 1,358.2 / 1,697.8 / 2,037.4 |
| 采样 TTFT (s) | 0.34 | 0.62 | 0.77 | 1.06 | 1.45 |

> 对比裸 `v0.35.0rc1` 基线：`8K c=1` `26.42 ms → 17.64 ms`（**-33.2%**）；`c=32` `65.39 ms → 47.12 ms`（**-27.9%**），实测聚合吞吐 `908.5 → 1,343.9 tok/s`（**+47.9%**）。

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.15** | **23.91** | **28.82** | **38.06** | **53.53** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 110.2 / 137.7 / 165.3 | 83.6 / 104.6 / 125.5 | 69.4 / 86.7 / 104.1 | 52.5 / 65.7 / 78.8 | 37.4 / 46.7 / 56.0 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 110.2 / 137.7 / 165.3 | 334.6 / 418.2 / 501.9 | 555.2 / 694.0 / 832.8 | 840.8 / 1,051.0 / 1,261.2 | 1,195.6 / 1,494.5 / 1,793.4 |
| 采样 TTFT (s) | 0.39 | 0.80 | 1.24 | 1.69 | 2.68 |

**长上下文编程（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.37** | **24.56** | **30.27** | **39.24** | **55.83** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 108.9 / 136.1 / 163.3 | 81.4 / 101.8 / 122.1 | 66.1 / 82.6 / 99.1 | 51.0 / 63.7 / 76.5 | 35.8 / 44.8 / 53.7 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 108.9 / 136.1 / 163.3 | 325.7 / 407.2 / 488.6 | 528.6 / 660.7 / 792.9 | 815.5 / 1,019.4 / 1,223.2 | 1,146.3 / 1,432.9 / 1,719.5 |
| 采样 TTFT (s) | 0.51 | 0.96 | 1.43 | 2.00 | 2.65 |

### 1.2 冷启动 Prefill（`cached_tokens=0`, `max_tokens=1`）

| Prompt 长度 | 单流 `c=1` 吞吐 / TTFT | 多并发峰值吞吐 |
|---|---:|---:|
| ~7.2K | **7,969.5 tok/s** (`0.91 s`) | **10,632.5 tok/s** (`c=4`) |
| ~28.8K | **9,422.9 tok/s** (`3.06 s`) | **10,531.4 tok/s** (`c=4`) |
| ~115.2K | **9,392.9 tok/s** (`12.27 s`) | **9,634.5 tok/s** (`c=2`) |

### 1.3 Host RAM KV 缓存池实测（`ENABLE_KV_POOL=1`, 64 GiB 池）

真实 HBM LRU 驱逐验证（灌入 `11×93K` 独立长文将原前缀完全挤出 HBM 后复测，零代码补丁、零 hugepages 宿主机改动）：

| 上下文 | Cold Prefill TTFT | **纯 Host RAM 召回 TTFT** | 加速比 | Local HBM 命中 | Needle 精度 |
|---|---:|---:|---:|---:|---:|
| `23K tokens`（`kvpool hit 95.1%`） | `2.687 s` | **`0.385 s`** | **`6.98×`** | `0.351 s` | `100%` |
| `92.6K tokens`（`kvpool hit 99.5%`） | `10.301 s` | **`0.559 s`** | **`18.43×`** | `0.465 s` | `100%` |

> 有效 Host→NPU 拉取带宽约 **`22 GB/s`**；容量密度约 **`2.4 GB / 100K tokens`**（`64 GiB` 常驻约 `2.6M tokens`，`512 GiB` 可常驻约 `21M tokens`）。

### 1.4 真实任务精度验收（对比裸 `v0.35.0rc1` 冻结基线）

| 评测集 | 裸基线 (`v0.35.0rc1`) | 优化后 (`0001–0012`, `MTP=2`, `STATIC_KERNEL=1`) | 差值 |
|---|---:|---:|---:|
| **GSM8K (100)** | 99/100 (99.0%) | **99/100 (99.0%)** | `+0.0 pp`（0 题翻转） |
| **LongCodeQA (30)** | 24/30 (80.0%) | **23/30 (76.7%)** | `-3.3 pp`（+1 / -2 题边界波动） |
| **Multi-Needle (15, 16K–256K)** | 15/15 (100.0%) | **15/15 (100.0%)** | `+0.0 pp`（0 题翻转） |
| **合计 (145)** | 138/145 (95.2%) | **137/145 (94.5%)** | 无系统性精度损失 |

> 叠加 `0014` 后复测：`Multi-Needle 15/15 (100.0%, +0.0 pp)`、`GSM8K 98/100 (98.0%, trunc=1)`，无精度漂移。

---

## 2. 快速开始

完成主文档中的[下载权重与打补丁步骤](../README.md#公共前置步骤所有部署模式共用)后，按需启动：

### 2.1 默认一键启动（静态核优化 + `MTP=2`）

```bash
export MODEL=/path/to/Qwen4-35B-A3B-w4a8

SRC_DIR="$(pwd)/tree-v0350" bash start-server.sh           # 默认起服（NPU 0, :8010）
SRC_DIR="$(pwd)/tree-v0350" FORCE=1 bash start-server.sh   # 强制重建并复用全套缓存（~2 min READY）
DRY_RUN=1 bash start-server.sh                             # 仅打印 docker 命令，不起容器
```

- 首次开启 `STATIC_KERNEL=1`（默认）会执行一次静态核编译（约 35–40 分钟）并自动持久化至 `$CACHE_DIR/static_kernel_install_cache/`；后续同参数重启可秒级加载，跳过重复编译。快速验证可传 `STATIC_KERNEL=0` 关闭静态核。

### 2.2 进阶组合（本地 SSD 缓存 + Host RAM KV 池 + PGO）

```bash
MODEL=/path/to/Qwen4-35B-A3B-w4a8 \
SRC_DIR=/var/cache/qwen4-v035/tree-v0350 \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b \
PGO_SO=/path/to/libpython3.12.so.1.0 \
ENABLE_KV_POOL=1 KV_POOL_SEG_SIZE=64GB \
FORCE=1 bash start-server.sh
```

---

## 3. 完整参数参考（`start-server.sh`）

均可通过同名环境变量覆盖，基础规格默认值定义在 [`models/35b-a3b.conf`](../models/35b-a3b.conf)：

| 分类 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| **基础与卡位** | `MODEL` | *必填* | 模型权重绝对路径（如 `Qwen4-35B-A3B-w4a8`） |
| | `VARIANT` / `NAME` | `35b-a3b` / `qwen4-35b-a3b` | 模型规格配置名与容器名 |
| | `NPU_DEVICES` / `TP` | `0` / `1` | 使用的 NPU 卡号与张量并行数 |
| | `PORT` | `8010` | OpenAI API 监听端口 |
| | `FORCE` / `DRY_RUN` | `0` / `0` | `FORCE=1` 删除同名旧容器；`DRY_RUN=1` 仅打印启动命令 |
| **推理与显存** | `MAXLEN` | `524288` | 上下文长度（512K） |
| | `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `32` / `4096` | 最大并发序列数与单步批处理 token 上限 |
| | `GPU_UTIL` / `NUM_GPU_BLOCKS_OVERRIDE` | `0.94` / `1109` | 64 GiB HBM 甜点配置（固定块数避免每次重启触发静态核重编；设 `0` 回退动态分配） |
| | `SPEC_TOKENS` | `2` | MTP 投机步数（单卡实测 `MTP=2` 综合时延与净吞吐优于 `MTP=3`） |
| | `PLE_CPU_OFFLOAD` | `1` | 开启 PLE 嵌入表 CPU Offload，释放约 `19 GiB` HBM |
| **图与算子优化** | `CUDAGRAPH_MODE` / `ENFORCE_EAGER` | `FULL_DECODE_ONLY` / `0` | Decode 图捕获模式（`ENFORCE_EAGER=1` 强制 eager） |
| | `STATIC_KERNEL` / `ENABLE_SUPER_KERNEL` | `1` / `false` | 开启 Ascend 静态核编译优化及缓存持久化（默认关闭 `super_kernel`） |
| | `MULTISTREAM_SHARED_EXPERT` | `true` | 配合 `0010` 仅在 `num_tokens <= 512`（Decode）启用多流重叠，Prefill 自动关闭 |
| **缓存与 PGO** | `SRC_DIR` / `CACHE_DIR` / `LOG_DIR` | `$INST_DIR/{tree-v0350,cache,logs}` | 补丁源码树、编译与静态核缓存、日志目录（多机共享 NFS 时建议改到本地 SSD） |
| | `PGO_SO` | *(空)* | 可选 PGO 优化 `libpython3.12.so.1.0` 路径（未设时使用镜像默认 Python） |
| **Host RAM KV 池** | `ENABLE_KV_POOL` | `0` | 设为 `1` 自动起 `mooncake_master` 并挂载 `AscendStoreConnector`（零 hugepages 改动） |
| | `KV_POOL_SEG_SIZE` | `64GB` | 注册给 Mooncake Store 的本机 Host RAM 容量（需按 `1GB` 对齐） |
| | `KV_POOL_MASTER_PORT` / `KV_POOL_METRICS_PORT` | `50088` / `9003` | `mooncake_master` RPC 与 Prometheus 指标端口 |
| | `KV_POOL_TENANT` | `qwen4_35b_a3b` | Mooncake Store 租户命名空间 |
| **底层透传** | `VLLM_KV_CACHE_LAYOUT` / `HCCL_INTRA_ROCE_ENABLE` | *(空)* | 供 PD 或 KV 池场景透传（`ENABLE_KV_POOL=1` 自动设 `BLHNC` 与 `PYTHONHASHSEED=0`） |

---

## 4. 部署后验证

```bash
# 1) 探活
curl -sf http://127.0.0.1:8010/health && echo "OK"

# 2) 检查静态核加载与 KV 块数
docker logs qwen4-35b-a3b 2>&1 | grep -iE "static_kernel|fast-reload|num_blocks" | tail -n 10

# 3) 若开启 ENABLE_KV_POOL=1，检查 Mooncake Store Host RAM 容量与缓存键数
curl -sf http://127.0.0.1:9003/metrics | grep -E '^master_(total_capacity_bytes|active_clients|key_count)'
```
