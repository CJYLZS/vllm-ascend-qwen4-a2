# Qwen4-35B-A3B 单机 PD 分离部署与实测（`xP+yD`, `MooncakeConnectorV2`, `D SK=1`）

> 返回主入口：[README.md](../README.md) | 单卡混跑部署：[docs/35b-a3b-tp1.md](35b-a3b-tp1.md)

本方案基于 `MooncakeConnectorV2`（Ascend Direct ADXL 机内直连，实测跨卡带宽 **`16.1–16.5 GB/s`**）与上游 `#27287` 双侧前缀亲和 Proxy（`0013` 补丁），支持在单机 2–8 张 Ascend 910B3 上按任意 **`xP + yD`** 积木式编排（如 `1P1D`、`2P2D`、`5P3D`、`2P6D`、`4P4D`）。

---

## 为什么选择全 `TP=1` 的 `xP+yD` 架构？

- **Prefill 侧实测结论（`2P(TP=1)` vs `1P(TP=2)`）**：
  - 3B 激活参数的小 MoE 在 2 卡 `TP=2` 下冷 Prefill 仅 `11.7K tok/s`（相对单卡 `10.5K` 仅 `+7%`）；Ascend Profile 拆解显示 `hcom_allReduce_` 独占全部 Kernel 总和 `37.7%`（850 次共 `1.11 s`，触达双卡 ~24 GB/s 通信墙），吃掉了双卡计算增益。
  - 改为 **2 个独立 `TP=1` Prefill 节点**（零 HCCL 通信 + `CUDAGRAPH_MODE=NONE` + `MAX_NUM_BATCHED_TOKENS=8192`）后，冷 Prefill 吞吐直接翻倍至 **`22.4K tok/s`（+77.8%）**；扩展到 **`5P`** 可线性达到 **`55.1K tok/s`**。
- **Decode 侧直接秒级复用单卡 `SK=1` 快照**：
  - 配合 `VLLM_KV_CACHE_LAYOUT=BLHNC`（满足 `MooncakeConnectorV2` HND 家族要求且兼容 `0007` 5-group KV），所有 `TP=1` Decode 节点均在 **`0.55–0.58 s`** 内直接命中复用单卡编译好的 `SK=1` 快照，单流 ITL 保持 **`18.1–18.3 ms`**。
- **P 节点为何保留 `MTP=2`**：
  - Qwen4 的 MTP 草稿模型含 3 层独立 QSA KV Cache，`MooncakeConnectorV2` 握手校验要求 P 节点注册层与 D 节点完全对齐（64 层）；P 节点通过关闭 `STATIC_KERNEL=0` 与 `CUDAGRAPH_MODE=NONE` 实现轻量化启动（`0.0 GiB` 图显存）。

---

## 快速启动（`start-pd.sh`）

完成主文档中的[下载权重与打补丁步骤](../README.md#公共前置步骤所有部署模式共用)（含 `0013` 补丁）后，按业务配比一键拉起：

```bash
# 典型场景 1：8 卡 5P3D（重 Prefill：长上下文 Agent / 高冷输入比）
MODEL=/path/to/Qwen4-35B-A3B-w4a8 \
SRC_DIR="$(pwd)/tree-v0350" \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b \
P_DEVS=0,1,2,3,4 D_DEVS=5,6,7 \
bash start-pd.sh up

# 典型场景 2：8 卡 2P6D（重 Decode：深度思考 / 高并发长输出）
MODEL=/path/to/Qwen4-35B-A3B-w4a8 \
SRC_DIR="$(pwd)/tree-v0350" \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b \
P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 \
bash start-pd.sh up

# 查看健康状态 / 停止集群
P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 bash start-pd.sh status
P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 bash start-pd.sh stop
```

### 关键配置默认值（`start-pd.sh`）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `P_DEVS` / `D_DEVS` | `0,1` / `2,3` | Prefill / Decode 节点绑定的 NPU 卡列表（自动按数量组建 `xP+yD`） |
| `PROXY_PORT` | `8020` | OpenAI Proxy 入口端口（支持 `/v1/chat/completions` 与 `/v1/completions`） |
| `P_MAX_BATCHED_TOKENS` / `P_CUDAGRAPH_MODE` / `P_STATIC_KERNEL` | `8192` / `NONE` / `0` | 纯 Prefill 节点吞吐优先配置，免图捕获与静态核编译 |
| `D_MAX_BATCHED_TOKENS` / `D_CUDAGRAPH_MODE` / `D_STATIC_KERNEL` | `4096` / `FULL_DECODE_ONLY` / `1` | Decode 节点默认开启 `SK=1` + 锁 `1109` blocks，秒级复用快照 |
| `PROXY_PREFILL_AFFINITY` / `PROXY_DECODE_AFFINITY` | `1` / `1` | 启用 `#27287` P+D 双侧前缀亲和，最大化复用双端 APC 并削减 RDMA 流量 |
| `PROXY_AFFINITY_STRATEGY` / `PROXY_DECODE_MAX_SLACK` | `balanced` / `4` | 无偏斜均衡 LRU 放置 + 热点租户 Decode 非对称过载溢出保护 |

> 建议：若本机尚未生成 `SK=1` 快照，可先单卡跑一次 `start-server.sh`（或首次令 `D_STATIC_KERNEL=0` 快速验证，再切 `D_STATIC_KERNEL=1`）。

---

## 实测数据（8 卡 910B3，`D` 节点全开 `SK=1`，启用 `#27287` 双侧亲和）

### 1. 两种典型 8 卡配比总览（`5P3D` vs `2P6D`）

| 维度 | **`5P3D`**（重 Prefill / 长上下文 Agent） | **`2P6D`**（重 Decode / 深度思考高并发输出） |
|---|---:|---:|
| **冷 Prefill `28.8K` 峰值** | **`55,125 tok/s`** (`c=15`) | **`20,288 tok/s`** (`c=8`) |
| **冷 Prefill `115K` 并发** | **`47,879 tok/s`** (`c=5`, `11.99 s`) | **`19,241 tok/s`** (`c=2`, `11.95 s`) |
| **稳态 Decode `8K` 单流 (`c=1`)** | **`18.32 ms/step`** (`114.8 tok/s`) | **`18.13 ms/step`** (`110.3–165.4 tok/s`, `A=2.0–3.0`) |
| **满载 Decode 聚合 (`32/D`)** | **`4,668 tok/s`** (`c=96`, `8K→512`, `45.02 ms/step`) | **`8,572 / 10,715 / 12,858 tok/s`** (`c=192`, `8K→1K`, `A=2.0/2.5/3.0`) |
| **D 节点 `SK=1` 启动复用** | `0.56–0.58 s`（3/3 命中） | `0.55–0.58 s`（6/6 命中） |
| **跨卡 Mooncake D2D 带宽** | `16.1–16.5 GB/s`（128K `3.92 GB` 仅 `243 ms`） | `16.1–16.5 GB/s`（128K `3.92 GB` 仅 `243 ms`） |
| **适用业务画像** | 冷输入 : 输出 > `12:1`（多文档分析、重冷输入 Agent） | 冷输入 : 输出 ≤ `3:1`（长思考链、高 Prefix Cache 命中、大并发生成） |

### 2. `2P6D`（`6D SK=1`）标准 `1K` 输出稳态 Decode（`ignore_eos=True`）

> 归一化公式与单卡文档完全一致：`TPS_stream(A) = 1000 * A / ITL_step`，`TPS_agg(A) = C * TPS_stream(A)`（本轮实测 `A_spec = 2.19–2.27`）。

| 场景 | 并发 `C` | 每步 ITL (`ms`) | 单流吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 聚合吞吐 `A=2.0 / 2.5 / 3.0` (`tok/s`) | 采样 TTFT (`s`) |
|---|---:|---:|---:|---:|---:|
| `8K → 1K` | 1 | **18.13** | 110.3 / 137.9 / 165.4 | 110 / 138 / 165 | 0.34 |
| `8K → 1K` | 48 (8/D) | **27.77** | 72.0 / 90.0 / 108.0 | 3,457 / 4,322 / 5,186 | 1.91 |
| `8K → 1K` | 96 (16/D) | **34.20** | 58.5 / 73.1 / 87.7 | 5,614 / 7,017 / 8,421 | 2.56 |
| `8K → 1K` | 192 (32/D) | **44.80** | 44.6 / 55.8 / 67.0 | **8,572 / 10,715 / 12,858** | 4.36 |
| `128K → 1K` | 1 | **18.65** | 107.3 / 134.1 / 160.9 | 107 / 134 / 161 | 0.67 |
| `128K → 1K` | 48 (8/D) | **28.87** | 69.3 / 86.6 / 103.9 | 3,326 / 4,157 / 4,989 | 2.84 |
| `128K → 1K` | 96 (16/D) | **35.95** | 55.6 / 69.5 / 83.5 | **5,341 / 6,677 / 8,012** | 4.05 |

### 3. PD 分离 vs 单节点混跑：混合负载隔离实测（`bench/pd_vs_colocated_bench.py`）

> 复现命令：`python3 bench/pd_vs_colocated_bench.py --colocated-url http://127.0.0.1:8010/v1 --pd-url http://127.0.0.1:8020/v1 --model Qwen4-35B-A3B`

#### 场景 A：突发冷 Prefill 冲击（背景 `2×33K` 冷 Prefill + 前景 `c=8` 流式 Decode 300 tokens）

| 指标 | 单卡混跑 (`SK=1`) | `5P3D` (`D SK=1`) | `2P6D` (`D SK=1`) |
|---|---:|---:|---:|
| 背景 `33K` 冷 Prefill 平均时延 | `11.62 s` | **`3.23 s`** (-3.6×) | **`3.21 s`** (-3.6×) |
| 前景 TTFT P50 | `2,386 ms` | **`735 ms`** (-3.2×) | **`1,664 ms`** |
| **前景 Decode ITL P50** | `665.91 ms` | **`21.57 ms`** (-30.9×) | **`19.76 ms`** (-33.7×) |
| **前景 Decode ITL P99 / Max** | `680.65 / 684.27 ms` | **`23.02 / 23.88 ms`** | **`20.70 / 21.65 ms`** |
| **前景单流吞吐 (med)** | `3.1 tok/s` | **`94.9 tok/s`** (+30.6×) | **`103.0 tok/s`** (+33.2×) |

#### 场景 B：多轮 Agent 长上下文（4 会话 × 4 轮 ~`16K` + 后台 `1×33K` 冷 Prefill）

| 指标 | 单卡混跑 (`SK=1`) | `5P3D` (`D SK=1`) | `2P6D` (`D SK=1`) |
|---|---:|---:|---:|
| Turn 1 冷启动 TTFT P50 | `8,173 ms` | **`1,599 ms`** (-5.1×) | **`3,691 ms`** (-2.2×) |
| **Turn 2–4 热前缀 TTFT P50** | `2,288 ms` | **`384 ms`** (-6.0×) | **`664 ms`** (-3.4×) |
| **Decode ITL P50 / P99 / Max** | `338.63 / 721.35 / 737.03 ms` | **`19.09 / 22.00 / 24.77 ms`** | **`18.44 / 19.81 / 22.06 ms`** |
| **单流吞吐 (med)** | `6.4 tok/s` | **`110.7 tok/s`** (+17.3×) | **`114.3 tok/s`** (+17.9×) |
| 16 条多轮任务总耗时 | `97.38 s` | **`9.84 s`** (-9.9×) | **`14.16 s`** (-6.9×) |

### 4. `#27287` 双侧缓存亲和与精度验证
- **多轮 RDMA 流量削减（4 会话 × 4 轮 ~`16K`）**：启用 `--enable-prefill-affinity --enable-decode-affinity --affinity-strategy balanced` 后，Turn 2–4 端到端时延下降 **-72%**，D 节点跨卡拉取量从 **`440.3 MB (27.3 ms)`** 降至 **`92.3 MB (5.2 ms)`**（**RDMA 字节削减 -79.0%，传输提速 5.2×**）。
- **热点过载溢出（`--decode-affinity-max-slack 4`）**：同 `user` 12 路并发请求在 2D 下自动按 `8 : 4` 溢出到空闲 D 卡，防单卡尾延迟崩盘。
- **长上下文精度无损**：`Multi-Needle (15 题, 16K–256K)` **`15/15 (100.0%)`**（与单卡基线完全一致）。

---

### 5. 可选：多 P 节点共享 Host RAM KV 池（`ENABLE_KV_POOL=1`）

当多 P 节点并发处理大量长上下文会话或发生亲和溢出时，可一键开启跨 P 共享 Host RAM KV 池（P 节点自动挂载 `MultiConnector(MooncakeConnectorV2 + AscendStoreConnector)` 并启用 `HCCL_INTRA_ROCE_ENABLE=1`，**D 节点保持纯 `MooncakeConnectorV2 + SK=1` 零侵入、零 Decode 损耗**）：

```bash
MODEL=/path/to/Qwen4-35B-A3B-w4a8 \
SRC_DIR=./tree-v0350 \
P_DEVS=0,1 D_DEVS=2,3 \
ENABLE_KV_POOL=1 KV_POOL_SEG_SIZE=64GB \
bash start-pd.sh up
```

> 注意：A2 跨容器共享 Host RAM 池需走 RoCE（脚本自动设 `HCCL_INTRA_ROCE_ENABLE=1`），参与 `P_DEVS` / `D_DEVS` 的 NPU 需确保 `hccn_tool` 光口处于 `link status: UP`。

**`2P1D` 跨 P 节点共享池实测（P0 冷预填充写池 → 本地 0% 缓存的 P1 跨卡命中 Host RAM → D0 无损解码并回答新问题）**：

| 上下文 | `P0→D0` Cold Prefill | **`P1→D0` 跨 P Host RAM 命中** | 加速比 | P1 外部命中率 | 跨 P 新问题 Needle 精度 |
|---|---:|---:|---:|---:|---:|
| `23K tokens` | `2.442 s` | **`0.622 s`** | **`3.93×`** | `95.7%` | `100%` |
| `93K tokens` | `9.456 s` | **`0.695 s`** | **`13.60×`** | `99.2%` | `100%` |

- **跨 P 全量精度回归**：3 份独立 `20K` 文档 × 5 枚密码（P0 写池 → P1 跨卡召回 → D0 解码）实测 **`15/15 (100.0%)`**。
- **RoCE RDMA 带宽**：开启 `HCCL_INTRA_ROCE_ENABLE=1` 后，P→D 跨卡搬运实测达 **`20.57 GB/s`**（93K `2.21 GB` 仅 `107.3 ms`，跨 P 多轮增量 `92.3 MB` 仅 `4.96 ms`）。
