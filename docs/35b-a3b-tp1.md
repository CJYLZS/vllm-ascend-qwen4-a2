# Qwen4-35B-A3B 单卡部署与实测（`TP=1`, `512K`, `MTP=2`, `w4a8c8`）

> 返回主入口：[README.md](../README.md) | 多卡 PD 分离部署：[docs/35b-a3b-pd.md](35b-a3b-pd.md)

- **硬件与基座**：单卡 Ascend 910B3（A2，64 GiB HBM），`TP=1`，`Qwen4-35B-A3B-w4a8c8`（原生 `INT8_C8` 量化 KV Cache + `W8A8_DYNAMIC` 线性层），`max_model_len=524288`（**512K**）。
- **默认开启优化**：静态核编译优化（`STATIC_KERNEL=1`，首次编译后持久化缓存至 `CACHE_DIR`）+ `0002–0006` / `0011–0012` / `0014` 上游融合核、MTP 隐状态快速缓冲、`lm_head FRACTAL_NZ` 与 Triton 融合元数据优化 + `0007` PLE 并入 GDN KV 组（`6 → 5` 组）+ `0008` MoE unpermute 去冗余 `abs` + `0009` 仅 Draft LM Head W8A8 + `0010` Decode 专属 Shared Expert 多流门控 + `0015` 单卡/混部 `INT8_C8` Union BF16 Prefill + `PLE CPU Offload`。
- **KV 容量与批处理对齐**：默认 `GPU_UTIL=0.94`、`NUM_GPU_BLOCKS_OVERRIDE=1230`（`block_size=2176`），HBM KV 池 **`29.81 GiB`（`2.54M tokens / 4.84× @ 512K`，较 BF16 KV 翻倍）**；默认 `MAX_NUM_BATCHED_TOKENS=8704`（`4 × 2176` 整块对齐，消除 Mamba/Hybrid 前缀缓存向下取整导致的 CPU Dispatch 气泡）；可选 `ENABLE_KV_POOL=1` 扩展 Host RAM 二级缓存。

---

## 1. 实测数据

### 1.1 Decode 稳态吞吐与时延（`512K` 上下文启动）

> 由 `bench.py` 实测（`reps=2` 取中位数，Prefix Cache 预热 / 共享前缀稳态 Decode，`ignore_eos=True`）。`每步 ITL` 为引擎单步耗时（`ITL_step`，ms/步）；为消除 MTP 接受率 `A_spec` 随采样内容的波动，单流与聚合吞吐统一按固定 **`A = 2.0 / 2.5 / 3.0`** 归一化（本轮实测 `A_spec = 2.20–2.53`）：
> `TPS_stream(A) = 1000 × A / ITL_step`，`TPS_agg(A) = C × TPS_stream(A)`。

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.27** | **23.51** | **28.07** | **35.83** | **50.95** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 109.5 / 136.8 / 164.2 | 85.1 / 106.3 / 127.6 | 71.3 / 89.1 / 106.9 | 55.8 / 69.8 / 83.7 | 39.3 / 49.1 / 58.9 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 109.5 / 136.8 / 164.2 | 340.3 / 425.4 / 510.4 | 570.0 / 712.5 / 855.0 | 893.1 / 1,116.4 / 1,339.7 | 1,256.1 / 1,570.2 / 1,884.2 |
| 采样 TTFT (s) | 0.33 | 0.73 | 1.35 | 2.11 | 3.19 |

> 注：`w4a8c8` 的 `block_size=2176`，`8192` token 存在未对齐尾块，高并发进场时会夹杂少量尾块 Chunked Prefill；若按 `4 × 2176 = 8704` 对齐消除尾块预填充干扰，纯稳态 Decode `c=1 / 8 / 32` ITL 可达 **`18.09 / 26.23 / 45.89 ms`**（`c=32` 聚合 **`1,394.6 / 1,743.3 / 2,092.0 tok/s`**，实测 `1,382.4 tok/s`）。

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.61** | **24.95** | **29.92** | **37.84** | **54.46** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 107.5 / 134.3 / 161.2 | 80.2 / 100.2 / 120.2 | 66.8 / 83.6 / 100.3 | 52.9 / 66.1 / 79.3 | 36.7 / 45.9 / 55.1 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 107.5 / 134.3 / 161.2 | 320.6 / 400.8 / 481.0 | 534.8 / 668.4 / 802.1 | 845.7 / 1,057.1 / 1,268.5 | 1,175.2 / 1,469.0 / 1,762.8 |
| 采样 TTFT (s) | 0.41 | 0.77 | 0.92 | 1.45 | 3.73 |

**长上下文编程（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.82** | **25.45** | **29.68** | **39.42** | **60.61** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 106.3 / 132.8 / 159.4 | 78.6 / 98.2 / 117.9 | 67.4 / 84.2 / 101.1 | 50.7 / 63.4 / 76.1 | 33.0 / 41.2 / 49.5 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 106.3 / 132.8 / 159.4 | 314.3 / 392.9 / 471.5 | 539.1 / 673.9 / 808.6 | 811.8 / 1,014.7 / 1,217.7 | 1,055.9 / 1,319.9 / 1,583.9 |
| 采样 TTFT (s) | 0.52 | 1.07 | 1.74 | 4.16 | 7.39 |

### 1.2 冷启动 Prefill（`cached_tokens=0`, `max_tokens=1`）

| Prompt 长度 | 单流 `c=1` 吞吐 / TTFT | 多并发峰值吞吐 |
|---|---:|---:|
| ~7.6K | **9,715.1 tok/s** (`0.79 s`) | **10,626.1 tok/s** (`c=4`) |
| ~30.4K | **11,285.9 tok/s** (`2.70 s`) | **12,006.4 tok/s** (`c=4`) |
| ~121.6K | **10,509.1 tok/s** (`11.58 s`) | **10,565.8 tok/s** (`c=2`) |

### 1.3 Host RAM KV 缓存池（`ENABLE_KV_POOL=1`, 64 GiB 池）

支持一键挂载 Mooncake Store 宿主机大内存二级 KV 池（零代码补丁、零 hugepages 宿主机改动）。在 `w4a8c8` 下单 token KV 体积较 BF16 近似减半（每 `100K tokens` 约占 `~1.3 GB` Host RAM，`64 GiB` 池可常驻约 `~5M tokens`）；此前同架构真实 HBM LRU 驱逐实测（`23K / 92.6K` 上下文）：纯 Host RAM 召回较 Cold Prefill 提速 **`6.98× / 18.43×`**，Needle 精度 **`100%`**。

### 1.4 真实任务精度验收（对比裸 `v0.35.0rc1` 冻结基线）

| 评测集 | 裸基线 (`v0.35.0rc1`, `w4a8`) | **`w4a8c8` (`0001–0015`, `MTP=2`)** | 差值 |
|---|---:|---:|---:|
| **GSM8K (100)** | 99/100 (99.0%) | **98/100 (98.0%)** (`trunc=0`) | `-1.0 pp` |
| **LongCodeQA (30)** | 24/30 (80.0%) | **22/30 (73.3%)** (`32K:10/10, 64K:5/10, 128K:7/10`) | `-6.7 pp` |
| **Multi-Needle (15, 16K–256K)** | 15/15 (100.0%) | **15/15 (100.0%)** | **`+0.0 pp`** |
| **合计 (145)** | 138/145 (95.2%) | **135/145 (93.1%)** | `-2.1 pp` |

---

## 2. 快速开始

完成主文档中的[下载权重与打补丁步骤](../README.md#公共前置步骤所有部署模式共用)后，按需启动：

### 2.1 默认一键启动（静态核优化 + `MTP=2`）

```bash
export MODEL=/path/to/Qwen4-35B-A3B-w4a8c8

SRC_DIR="$(pwd)/tree-v0350" bash start-server.sh           # 默认起服（NPU 0, :8010）
SRC_DIR="$(pwd)/tree-v0350" FORCE=1 bash start-server.sh   # 强制重建并复用全套缓存（~2 min READY）
DRY_RUN=1 bash start-server.sh                             # 仅打印 docker 命令，不起容器
```

- 首次开启 `STATIC_KERNEL=1`（默认）会执行一次静态核编译（约 30–35 分钟）并自动持久化至 `$CACHE_DIR/static_kernel_install_cache/`；后续同参数重启可秒级加载，跳过重复编译。快速验证可传 `STATIC_KERNEL=0` 关闭静态核。

### 2.2 进阶组合（本地 SSD 缓存 + Host RAM KV 池 + PGO）

```bash
MODEL=/path/to/Qwen4-35B-A3B-w4a8c8 \
SRC_DIR=/var/cache/qwen4-v035/tree-v0350 \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b-c8 \
PGO_SO=/path/to/libpython3.12.so.1.0 \
ENABLE_KV_POOL=1 KV_POOL_SEG_SIZE=64GB \
FORCE=1 bash start-server.sh
```

---

## 3. 完整参数参考（`start-server.sh`）

均可通过同名环境变量覆盖，基础规格默认值定义在 [`models/35b-a3b.conf`](../models/35b-a3b.conf)：

| 分类 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| **基础与卡位** | `MODEL` | *必填* | 模型权重绝对路径（如 `Qwen4-35B-A3B-w4a8c8`） |
| | `VARIANT` / `NAME` | `35b-a3b` / `qwen4-35b-a3b` | 模型规格配置名与容器名 |
| | `NPU_DEVICES` / `TP` | `0` / `1` | 使用的 NPU 卡号与张量并行数 |
| | `PORT` | `8010` | OpenAI API 监听端口 |
| | `FORCE` / `DRY_RUN` | `0` / `0` | `FORCE=1` 删除同名旧容器；`DRY_RUN=1` 仅打印启动命令 |
| **推理与显存** | `MAXLEN` | `524288` | 上下文长度（512K） |
| | `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `32` / `8704` | 最大并发序列数与单步批处理 token 上限（`4 × 2176` 整块对齐） |
| | `GPU_UTIL` / `NUM_GPU_BLOCKS_OVERRIDE` | `0.94` / `1230` | 64 GiB HBM 甜点配置（`2.54M tokens`；固定块数避免每次重启触发静态核重编；设 `0` 回退动态分配） |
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
