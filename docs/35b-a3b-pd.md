# Qwen4-35B-A3B 单机 PD 分离部署与实测（`xP+yD`, `MooncakeConnectorV2`, `D SK=1`）

> 返回主入口：[README.md](../README.md) | 单卡混跑部署：[docs/35b-a3b-tp1.md](35b-a3b-tp1.md)

- **核心架构**：全 `TP=1` 积木式 **`xP + yD`**（支持单机 2–8 卡任意配比，如 `1P1D`、`2P2D`、`5P3D`、`2P6D`、`4P4D`）+ `MooncakeConnectorV2`（机内 ADXL 直连）+ `0013`（上游 `#27287`）P+D 双侧前缀亲和 Proxy。
- **Decode 零损耗复用**：所有 D 节点通过 `VLLM_KV_CACHE_LAYOUT=BLHNC` 在 **`0.55–0.58 s`** 内直接复用单卡 `SK=1` 静态核快照；P 节点关闭图捕获与静态核（`CUDAGRAPH_MODE=NONE`, `STATIC_KERNEL=0`）专注长上下文 Prefill。
- **可选跨 P Host RAM KV 池**：设 `ENABLE_KV_POOL=1` 即可让全部 P 节点共享宿主机大内存池（`MultiConnector`），**D 节点保持纯 `MooncakeConnectorV2 + SK=1` 零侵入**。

---

## 1. 实测数据

### 1.1 两种典型 8 卡配比总览（`5P3D` vs `2P6D`，D 节点全开 `SK=1`）

| 维度 | **`5P3D`**（重 Prefill / 长上下文 Agent） | **`2P6D`**（重 Decode / 深度思考高并发输出） |
|---|---:|---:|
| **冷 Prefill `28.8K` 峰值** | **`55,125 tok/s`** (`c=15`) | **`20,288 tok/s`** (`c=8`) |
| **冷 Prefill `115K` 并发** | **`47,879 tok/s`** (`c=5`, `11.99 s`) | **`19,241 tok/s`** (`c=2`, `11.95 s`) |
| **稳态 Decode `8K` 单流 (`c=1`)** | **`18.32 ms/step`** (`114.8 tok/s`) | **`18.13 ms/step`** (`110.3–165.4 tok/s`, `A=2.0–3.0`) |
| **满载 Decode 聚合 (`32/D`)** | **`4,668 tok/s`** (`c=96`, `8K→512`, `45.02 ms/step`) | **`8,572 / 10,715 / 12,858 tok/s`** (`c=192`, `8K→1K`, `A=2.0/2.5/3.0`) |
| **D 节点 `SK=1` 启动复用** | `0.56–0.58 s`（3/3 命中） | `0.55–0.58 s`（6/6 命中） |
| **跨卡 Mooncake 带宽** | `16.1–16.5 GB/s`（HCCS）/ `20.6 GB/s`（RoCE） | `16.1–16.5 GB/s`（HCCS）/ `20.6 GB/s`（RoCE） |
| **适用业务画像** | 冷输入 : 输出 > `12:1`（多文档分析、重冷输入 Agent） | 冷输入 : 输出 ≤ `3:1`（长思考链、高缓存命中、大并发生成） |

### 1.2 `2P6D`（`6D SK=1`）标准 `1K` 输出稳态 Decode（`ignore_eos=True`）

> 归一化公式与单卡文档一致：`TPS_stream(A) = 1000 × A / ITL_step`，`TPS_agg(A) = C × TPS_stream(A)`（实测 `A_spec = 2.19–2.27`）。

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 48 (8/D) | 96 (16/D) | 192 (32/D) |
|---|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.13** | **27.77** | **34.20** | **44.80** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 110.3 / 137.9 / 165.4 | 72.0 / 90.0 / 108.0 | 58.5 / 73.1 / 87.7 | 44.6 / 55.8 / 67.0 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 110 / 138 / 165 | 3,457 / 4,322 / 5,186 | 5,614 / 7,017 / 8,421 | **8,572 / 10,715 / 12,858** |
| 采样 TTFT (s) | 0.34 | 1.91 | 2.56 | 4.36 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 48 (8/D) | 96 (16/D) |
|---|---:|---:|---:|
| **每步 ITL (ms)** | **18.65** | **28.87** | **35.95** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 107.3 / 134.1 / 160.9 | 69.3 / 86.6 / 103.9 | 55.6 / 69.5 / 83.5 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 107 / 134 / 161 | 3,326 / 4,157 / 4,989 | **5,341 / 6,677 / 8,012** |
| 采样 TTFT (s) | 0.67 | 2.84 | 4.05 |

### 1.3 PD 分离 vs 单节点混跑：混合负载隔离（`bench/pd_vs_colocated_bench.py`）

> 复现：`python3 bench/pd_vs_colocated_bench.py --colocated-url http://127.0.0.1:8010/v1 --pd-url http://127.0.0.1:8020/v1 --model Qwen4-35B-A3B`

**场景 A：突发冷 Prefill 冲击（背景 `2×33K` 冷 Prefill + 前景 `c=8` 流式 Decode 300 tokens）**：

| 指标 | 单卡混跑 (`SK=1`) | `5P3D` (`D SK=1`) | `2P6D` (`D SK=1`) |
|---|---:|---:|---:|
| 背景 `33K` 冷 Prefill 平均时延 | `11.62 s` | **`3.23 s`** (-3.6×) | **`3.21 s`** (-3.6×) |
| 前景 TTFT P50 | `2,386 ms` | **`735 ms`** (-3.2×) | **`1,664 ms`** |
| **前景 Decode ITL P50** | `665.91 ms` | **`21.57 ms`** (-30.9×) | **`19.76 ms`** (-33.7×) |
| **前景 Decode ITL P99 / Max** | `680.65 / 684.27 ms` | **`23.02 / 23.88 ms`** | **`20.70 / 21.65 ms`** |
| **前景单流吞吐 (med)** | `3.1 tok/s` | **`94.9 tok/s`** (+30.6×) | **`103.0 tok/s`** (+33.2×) |

**场景 B：多轮 Agent 长上下文（4 会话 × 4 轮 ~`16K` + 后台 `1×33K` 冷 Prefill）**：

| 指标 | 单卡混跑 (`SK=1`) | `5P3D` (`D SK=1`) | `2P6D` (`D SK=1`) |
|---|---:|---:|---:|
| Turn 1 冷启动 TTFT P50 | `8,173 ms` | **`1,599 ms`** (-5.1×) | **`3,691 ms`** (-2.2×) |
| **Turn 2–4 热前缀 TTFT P50** | `2,288 ms` | **`384 ms`** (-6.0×) | **`664 ms`** (-3.4×) |
| **Decode ITL P50 / P99 / Max** | `338.63 / 721.35 / 737.03 ms` | **`19.09 / 22.00 / 24.77 ms`** | **`18.44 / 19.81 / 22.06 ms`** |
| **单流吞吐 (med)** | `6.4 tok/s` | **`110.7 tok/s`** (+17.3×) | **`114.3 tok/s`** (+17.9×) |
| 16 条多轮任务总耗时 | `97.38 s` | **`9.84 s`** (-9.9×) | **`14.16 s`** (-6.9×) |

### 1.4 跨 P 节点共享 Host RAM KV 池实测（`ENABLE_KV_POOL=1`, `2P1D` 128 GiB 池）

P0 冷预填充写池 → 本地 0% 缓存的 P1 跨卡从 Host RAM 召回 → D0（纯 `MooncakeConnectorV2 + SK=1`）无损解码并回答文档中**不同的第二枚密码**：

| 上下文 | `P0→D0` Cold Prefill | **`P1→D0` 跨 P Host RAM 命中** | 加速比 | P1 外部命中率 | 跨 P 新问题 Needle 精度 |
|---|---:|---:|---:|---:|---:|
| `23K tokens` | `2.442 s` | **`0.622 s`** | **`3.93×`** | `95.7%` | `100%` |
| `93K tokens` | `9.456 s` | **`0.695 s`** | **`13.60×`** | `99.2%` | `100%` |

- **跨 P 全量精度回归**：3 份独立 `20K` 文档 × 5 枚密码（P0 写池 → P1 跨卡召回 → D0 解码）实测 **`15/15 (100.0%)`**；常规 PD `Multi-Needle (15 题, 16K–256K)` 同样 **`15/15 (100.0%)`**。
- **RoCE RDMA 带宽**：开启 `ENABLE_KV_POOL=1`（自动注入 `HCCL_INTRA_ROCE_ENABLE=1`）后，P→D 搬运实测达 **`20.57 GB/s`**（93K `2.21 GB` 仅 `107.3 ms`，跨 P 增量 `92.3 MB` 仅 `4.96 ms`）。
- **`#27287` 双侧亲和收益**：4×4 多轮 16K 对话 Turn 2–4 时延 `-72%`，D 节点 RDMA 搬运 `440.3 MB → 92.3 MB`（**-79.0%**）；热点租户 12 并发在 2D 下按 `8 : 4` 自动溢出（`max-slack=4`）。

---

## 2. 快速开始（`start-pd.sh`）

完成主文档中的[下载权重与打补丁步骤](../README.md#公共前置步骤所有部署模式共用)（含 `0013` 补丁）后，一键编排任意 `xP+yD`：

### 2.1 默认启动（8 卡 `5P3D` / `2P6D`）

```bash
export MODEL=/path/to/Qwen4-35B-A3B-w4a8
export SRC_DIR="$(pwd)/tree-v0350"
export CACHE_DIR=/var/cache/qwen4-v035/35b-a3b   # 建议复用单卡生成的 SK=1 快照目录

# 场景 1：5P3D（重 Prefill / 长上下文 Agent）
P_DEVS=0,1,2,3,4 D_DEVS=5,6,7 bash start-pd.sh up

# 场景 2：2P6D（重 Decode / 深度思考高并发输出）
P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 bash start-pd.sh up

# 查看集群健康与指标 / 停止集群
P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 bash start-pd.sh status
P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 bash start-pd.sh stop
```

### 2.2 进阶：开启跨 P 节点共享 Host RAM KV 池（`ENABLE_KV_POOL=1`）

```bash
MODEL=/path/to/Qwen4-35B-A3B-w4a8 \
SRC_DIR="$(pwd)/tree-v0350" \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b \
P_DEVS=0,1 D_DEVS=2,3 \
ENABLE_KV_POOL=1 KV_POOL_SEG_SIZE=64GB \
bash start-pd.sh up
```

> **注意**：A2 跨容器共享 Host RAM 池需走 RoCE（脚本自动设 `HCCL_INTRA_ROCE_ENABLE=1`），参与 `P_DEVS` / `D_DEVS` 的 NPU 需确保 `hccn_tool -i <id> -link -g` 处于 `link status: UP`。若本机尚未生成 `SK=1` 快照，可首次传 `D_STATIC_KERNEL=0` 快速验证，或先单卡运行一次 `start-server.sh` 生成共享快照。

---

## 3. 完整参数参考（`start-pd.sh`）

均可通过同名环境变量覆盖；通用底座参数（`MODEL`、`SRC_DIR`、`CACHE_DIR`、`PGO_SO` 等）会透传给底层 [`start-server.sh`](35b-a3b-tp1.md#3-完整参数参考start-serversh)：

| 分类 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| **拓扑与端口** | `P_DEVS` / `D_DEVS` | `0,1` / `2,3` | Prefill / Decode 绑定的 NPU 卡号列表（自动组建 `xP+yD`） |
| | `PROXY_HOST` / `PROXY_PORT` | `0.0.0.0` / `8020` | OpenAI Proxy 入口监听地址与端口 |
| | `P_PORT_BASE` / `D_PORT_BASE` | `8101` / `8201` | P / D 节点 API 端口起始值（按索引递增） |
| | `P_KV_PORT_BASE` / `D_KV_PORT_BASE` | `20101` / `20201` | MooncakeConnectorV2 握手端口起始值 |
| | `NAME_PREFIX` / `READY_TIMEOUT` | `qwen4-35b-a3b` / `600` | 容器名前缀与集群就绪等待超时（秒） |
| **Prefill 角色** | `P_MAX_BATCHED_TOKENS` | `16384` | P 节点单步最大批处理 token 数（大 chunk 减少切分开销） |
| | `P_CUDAGRAPH_MODE` / `P_STATIC_KERNEL` | `NONE` / `0` | P 节点免图捕获、免静态核编译（`0.0 GiB` 图显存） |
| | `P_MULTISTREAM_SHARED_EXPERT` | `false` | P 节点关闭共享专家多流（Prefill 阶段无实际并行，消除同步事件） |
| | `P_GPU_UTIL` / `P_BLOCKS_OVERRIDE` | `0.94` / `1109` | P 节点 HBM 利用率与块数配置 |
| **Decode 角色** | `D_MAX_BATCHED_TOKENS` | `4096` | D 节点单步最大批处理 token 数 |
| | `D_CUDAGRAPH_MODE` / `D_STATIC_KERNEL` | `FULL_DECODE_ONLY` / `1` | D 节点默认启用 `SK=1` 秒级复用单卡静态核快照 |
| | `D_MULTISTREAM_SHARED_EXPERT` | `true` | D 节点开启共享专家多流并行 |
| | `D_GPU_UTIL` / `D_BLOCKS_OVERRIDE` | `0.94` / `1109` | D 节点锁 `1109` blocks 确保精确命中 `0001` 快照 |
| **跨卡传输** | `HCCL_INTRA_ROCE_ENABLE` | `1` | 默认启用机内 RoCE（20.6 GB/s vs HCCS 16.1 GB/s，降低 P→D 传输延迟） |
| **双侧亲和 Proxy** | `PROXY_PREFILL_AFFINITY` / `PROXY_DECODE_AFFINITY` | `1` / `1` | 启用 `0013`（`#27287`）P+D 双侧前缀亲和，削减跨卡 RDMA |
| | `PROXY_AFFINITY_STRATEGY` | `balanced` | 均衡 LRU 放置策略（防长尾偏斜） |
| | `PROXY_DECODE_MAX_SLACK` | `4` | 热点租户 Decode 非对称过载溢出阈值（`none` 关闭） |
| **跨 P Host RAM 池** | `ENABLE_KV_POOL` | `0` | 设为 `1` 自动起 `mooncake_master`、P 挂 `MultiConnector`、开 `HCCL_INTRA_ROCE_ENABLE=1` |
| | `KV_POOL_SEG_SIZE` | `64GB` | 每张 P 卡贡献给共享池的 Host RAM 容量（`2P` 即 `128 GiB`，`5P` 即 `320 GiB`） |
| | `KV_POOL_MASTER_PORT` / `KV_POOL_METRICS_PORT` | `50088` / `9003` | `mooncake_master` RPC 与 Prometheus 指标端口 |
| | `KV_POOL_TENANT` | `qwen4_35b_a3b_pd` | 共享 KV 池租户命名空间 |
| **通用透传** | `MODEL` / `SRC_DIR` / `CACHE_DIR` / `PGO_SO` | 同 `start-server.sh` | 权重、补丁树、共享 `SK=1` 缓存目录、PGO 优化库 |

---

## 4. 架构设计要点与部署后验证

### 4.1 为什么采用全 `TP=1` 的 `xP+yD` 架构？
- **Prefill 侧（`2P(TP=1)` vs `1P(TP=2)`）**：3B 激活参数小 MoE 在 `TP=2` 下冷 Prefill 仅 `11.7K tok/s`（Ascend Profile 显示 `hcom_allReduce_` 独占全部 Kernel `37.7%` / `1.11 s`，触达双卡 ~24 GB/s 通信墙）；改为 2 个独立 `TP=1` 节点后冷 Prefill 翻倍至 **`22.4K tok/s`（+77.8%）**，`5P` 线性扩展至 **`55.1K tok/s`**。
- **P 节点为何保留 `MTP=2`**：Qwen4 MTP 草稿模型含 3 层独立 QSA KV Cache，`MooncakeConnectorV2` 握手校验要求 P/D 层数完全一致（64 层）；通过关闭 `CUDAGRAPH_MODE=NONE` 与 `STATIC_KERNEL=0` 实现轻量化启动。

### 4.2 部署后验证

```bash
# 1) 查看所有 P/D 容器、Proxy 与（若开启）Mooncake Store 共享池容量
P_DEVS=0,1 D_DEVS=2,3 bash start-pd.sh status

# 2) 开启 ENABLE_KV_POOL=1 前检查参与 NPU 的 RoCE 光口状态
for d in 0 1 2 3; do echo -n "NPU $d: "; hccn_tool -i "$d" -link -g; done

# 3) 验证 Proxy 端到端推理
curl -s http://127.0.0.1:8020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"1+1="}],"max_tokens":32,"temperature":0}'
```
