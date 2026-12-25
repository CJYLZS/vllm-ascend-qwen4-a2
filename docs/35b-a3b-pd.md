# Qwen4-35B-A3B 单机 PD 分离部署与实测（`xP+yD`, `MooncakeConnectorV2`, `w4a8c8`）

> 返回主入口：[README.md](../README.md) | 单卡混跑部署：[docs/35b-a3b-tp1.md](35b-a3b-tp1.md)

- **核心架构**：全 `TP=1` 积木式 **`xP + yD`**（支持单机 2–8 卡任意配比，如 `1P1D`、`2P2D`、`5P3D`、`2P6D`、`4P4D`）+ `Qwen4-35B-A3B-w4a8c8`（单卡 KV 容量 **`2.54M tokens / 4.84× @ 512K`**，跨卡 KV 传输体积与耗时砍半）+ `MooncakeConnectorV2`（机内 ADXL 直连）+ `0013`（上游 `#27287`）P+D 双侧前缀亲和 Proxy。
- **角色差异化配置**：P 节点关闭图捕获与静态核（`CUDAGRAPH_MODE=NONE`, `STATIC_KERNEL=0`）并放大单步批处理上限（`16384`，自动对齐 `7 × 2176 = 15,232`）专注长上下文 Prefill；D 节点开启 `FULL_DECODE_ONLY` 与静态核优化（`D_STATIC_KERNEL=1`、`D_MAX_BATCHED_TOKENS=8704`、`D_BLOCKS_OVERRIDE=1230`，与单卡默认一致可直接共享同一份静态核缓存）专注低时延高并发 Decode。
- **可选跨 P Host RAM KV 池**：设 `ENABLE_KV_POOL=1` 即可让全部 P 节点共享宿主机大内存池（`MultiConnector`），**D 节点保持纯 `MooncakeConnectorV2` 零侵入**。

---

## 1. 实测数据

### 1.1 两种典型 8 卡配比总览（`5P3D` vs `2P6D`，`w4a8c8` + `D_STATIC_KERNEL=1`）

| 维度 | **`5P3D`**（重 Prefill / 长上下文 Agent） | **`2P6D`**（重 Decode / 深度思考高并发输出） |
|---|---:|---:|
| **单卡 KV 容量** | **`2.54M tokens`**（`4.84× @ 512K`，`1,230 blocks`） | **`2.54M tokens`**（`4.84× @ 512K`，`1,230 blocks`） |
| **冷 Prefill `30.4K` 峰值** | **`58,671 tok/s`** (`c=15`) | **`24,001 tok/s`** (`c=8`) |
| **冷 Prefill `121.6K` 并发** | **`51,555 tok/s`** (`c=5`, `11.80 s`) | **`19,041 tok/s`** (`c=2`, `12.78 s`) |
| **稳态 Decode `8K` 单流 (`c=1`)** | **`18.13 ms/step`** (`127.9 tok/s`) | **`18.83 ms/step`** (`123.4 tok/s`) |
| **满载 Decode（`32/D`, `8K→1K`）** | **`42.48 ms/step`** (`c=96`, 归一化 `4,520–6,780 tok/s`) | **`36.40 ms/step`** (`c=192`, `A=2.42`, 实测 `4,838 tok/s`) |
| **128K 跨卡 Mooncake 传输** | **`96.1 ms`（`1.57 GB`, `16.3 GB/s` HCCS）** | **`96.1 ms`（`1.57 GB`, `16.3 GB/s` HCCS）** |
| **适用业务画像** | 冷输入 : 输出 > `12:1`（多文档分析、重冷输入 Agent） | 冷输入 : 输出 ≤ `3:1`（长思考链、高缓存命中、大并发生成） |

### 1.2 `2P6D` 标准 `1K` 输出稳态 Decode（`ignore_eos=True`）

> 归一化公式与单卡文档一致：`TPS_stream(A) = 1000 × A / ITL_step`，`TPS_agg(A) = C × TPS_stream(A)`（本轮实测 `A_spec = 2.11–2.44`）。

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 48 (8/D) | 96 (16/D) | 192 (32/D) |
|---|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.83** | **26.70** | **31.73** | **36.40** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 106.2 / 132.8 / 159.3 | 74.9 / 93.6 / 112.4 | 63.0 / 78.8 / 94.5 | 54.9 / 68.7 / 82.4 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 106 / 133 / 159 | 3,596 / 4,494 / 5,393 | 6,051 / 7,564 / 9,077 | **10,549 / 13,187 / 15,824** |
| 采样 TTFT (s) | 0.37 | 4.33 | 7.87 | 13.66 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 48 (8/D) | 96 (16/D) |
|---|---:|---:|---:|
| **每步 ITL (ms)** | **17.88** | **30.34** | **36.48** |
| 单流吞吐 (tok/s, `A=2.0/2.5/3.0`) | 111.9 / 139.8 / 167.8 | 65.9 / 82.4 / 98.9 | 54.8 / 68.5 / 82.2 |
| 聚合吞吐 (tok/s, `A=2.0/2.5/3.0`) | 112 / 140 / 168 | 3,164 / 3,955 / 4,746 | **5,263 / 6,579 / 7,895** |
| 采样 TTFT (s) | 3.10 | 3.21 | 4.61 |

### 1.3 PD 分离 vs 单节点混跑：混合负载隔离（`bench/pd_vs_colocated_bench.py`）

> 复现：`python3 bench/pd_vs_colocated_bench.py --colocated-url http://127.0.0.1:8010/v1 --pd-url http://127.0.0.1:8020/v1 --model Qwen4-35B-A3B`

**场景 A：突发冷 Prefill 冲击（背景 `2×33K` 冷 Prefill + 前景 `c=8` 流式 Decode 300 tokens）**：

| 指标 | 单卡混跑 (`w4a8c8`) | `5P3D` (`w4a8c8`) | `2P6D` (`w4a8c8`) |
|---|---:|---:|---:|
| 背景 `33K` 冷 Prefill 平均时延 | `10.45 s` | **`5.80 s`** (-1.8×) | **`4.64 s`** (-2.3×) |
| 前景 TTFT P50 | `11,729 ms` | **`1,501 ms`** (-7.8×) | **`5,989 ms`** (-2.0×) |
| **前景 Decode ITL P50** | `314.47 ms` | **`18.13 ms`** (-17.3×) | **`19.35 ms`** (-16.3×) |
| **前景 Decode ITL P99 / Max** | `334.21 / 334.28 ms` | **`20.30 / 21.32 ms`** | **`24.98 / 32.94 ms`** |
| **前景单流吞吐 (med)** | `6.5 tok/s` | **`108.5 tok/s`** (+16.7×) | **`107.7 tok/s`** (+16.6×) |

**场景 B：多轮 Agent 长上下文（4 会话 × 4 轮 ~`16K` + 后台 `1×33K` 冷 Prefill）**：

| 指标 | 单卡混跑 (`w4a8c8`) | `5P3D` (`w4a8c8`) | `2P6D` (`w4a8c8`) |
|---|---:|---:|---:|
| Turn 1 冷启动 TTFT P50 | `10,340 ms` | **`1,586 ms`** (-6.5×) | **`3,991 ms`** (-2.6×) |
| **Turn 2–4 热前缀 TTFT P50** | `637 ms` | **`405 ms`** (-1.6×) | **`707 ms`** |
| **Decode ITL P50 / P99 / Max** | `310.61 / 350.75 / 355.72 ms` | **`17.97 / 21.22 / 23.20 ms`** | **`18.93 / 19.82 / 24.52 ms`** |
| **单流吞吐 (med)** | `8.4 tok/s` | **`123.4 tok/s`** (+14.7×) | **`117.3 tok/s`** (+14.0×) |
| 16 条多轮任务总耗时 | `75.23 s` | **`13.16 s`** (-5.7×) | **`14.53 s`** (-5.2×) |

### 1.4 跨 P 节点共享 Host RAM KV 池（`ENABLE_KV_POOL=1`, `2P1D` 128 GiB 池）

支持 P 节点间共享宿主机大内存 KV 池（`MultiConnector`），**D 节点保持纯 `MooncakeConnectorV2` 零侵入**：
- **跨 P 召回加速**：P0 冷预填充写池 → 本地 0% 缓存的 P1 跨卡从 Host RAM 召回 → D0 无损解码，实测 `23K / 93K` 加速 **`3.93× / 13.60×`**（P1 外部命中率 `95.7% / 99.2%`），跨 P 新问题 Needle 精度 **`15/15 (100.0%)`**；
- **`w4a8c8` 传输减半**：`128K`（`126.7K tokens`）跨卡 KV 体积由 BF16 的 `~3.0 GB` 降至 **`1.57 GB`**，HCCS 传输仅 **`96.1 ms`（`16.3 GB/s`）**；若参与卡 RoCE 光口全部 `UP` 可传 `HCCL_INTRA_ROCE_ENABLE=1` 获 `~20.6 GB/s`；
- **`#27287` 双侧亲和收益**：4×4 多轮 16K 对话 Turn 2–4 时延 `-72%`，D 节点 RDMA 搬运减少 **`-79.0%`**；热点租户 12 并发在 2D 下按 `8 : 4` 自动溢出（`max-slack=4`）。

---

## 2. 快速开始（`start-pd.sh`）

完成主文档中的[下载权重与打补丁步骤](../README.md#公共前置步骤所有部署模式共用)（含 `0013–0015` 补丁）后，一键编排任意 `xP+yD`：

### 2.1 默认启动（8 卡 `5P3D` / `2P6D`）

```bash
export MODEL=/path/to/Qwen4-35B-A3B-w4a8c8
export SRC_DIR="$(pwd)/tree-v0350"
export CACHE_DIR=/var/cache/qwen4-v035/35b-a3b-c8   # 编译与静态核缓存目录（与单卡共用可避免重复编译）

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
MODEL=/path/to/Qwen4-35B-A3B-w4a8c8 \
SRC_DIR="$(pwd)/tree-v0350" \
CACHE_DIR=/var/cache/qwen4-v035/35b-a3b-c8 \
P_DEVS=0,1 D_DEVS=2,3 \
ENABLE_KV_POOL=1 KV_POOL_SEG_SIZE=64GB \
bash start-pd.sh up
```

> **注意**：A2 跨容器共享 Host RAM 池需走 RoCE（脚本自动设 `HCCL_INTRA_ROCE_ENABLE=1`），参与 `P_DEVS` / `D_DEVS` 的 NPU 需确保 `hccn_tool -i <id> -link -g` 处于 `link status: UP`。若本机尚未编译静态核缓存，首次快速验证可传 `D_STATIC_KERNEL=0`，或先单卡运行一次 `start-server.sh` 完成静态核编译后与多个 D 节点共享 `CACHE_DIR`。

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
| **Prefill 角色** | `P_MAX_BATCHED_TOKENS` | `16384` | P 节点单步最大批处理 token 数（自动对齐 `7 × 2176 = 15,232`） |
| | `P_CUDAGRAPH_MODE` / `P_STATIC_KERNEL` | `NONE` / `0` | P 节点免图捕获、免静态核编译（`0.0 GiB` 图显存） |
| | `P_MULTISTREAM_SHARED_EXPERT` | `false` | P 节点关闭共享专家多流（Prefill 阶段无实际并行，消除同步事件） |
| | `P_GPU_UTIL` / `P_BLOCKS_OVERRIDE` | `0.94` / `1230` | P 节点 HBM 利用率与块数配置（`2.54M tokens / 卡`） |
| **Decode 角色** | `D_MAX_BATCHED_TOKENS` | `8704` | D 节点单步最大批处理 token 数（与单卡默认一致，可直接共享静态核缓存） |
| | `D_CUDAGRAPH_MODE` / `D_STATIC_KERNEL` | `FULL_DECODE_ONLY` / `1` | D 节点默认开启图捕获与静态核编译优化（首次快速调试可设为 `0`） |
| | `D_MULTISTREAM_SHARED_EXPERT` | `true` | D 节点开启共享专家多流并行 |
| | `D_GPU_UTIL` / `D_BLOCKS_OVERRIDE` | `0.94` / `1230` | D 节点默认 `1230` blocks 与单卡一致（`2.54M tokens / 卡`） |
| **跨卡传输** | `HCCL_INTRA_ROCE_ENABLE` | `0` | 默认走机内 HCCS（`16.3 GB/s`，128K `w4a8c8` 仅 `96 ms`，兼容性最好）；若全部参测卡 RoCE 光口健康可设 `1` 获 `~20.6 GB/s` |
| **双侧亲和 Proxy** | `PROXY_PREFILL_AFFINITY` / `PROXY_DECODE_AFFINITY` | `1` / `1` | 启用 `0013`（`#27287`）P+D 双侧前缀亲和，削减跨卡 RDMA |
| | `PROXY_AFFINITY_STRATEGY` | `balanced` | 均衡 LRU 放置策略（防长尾偏斜） |
| | `PROXY_DECODE_MAX_SLACK` | `4` | 热点租户 Decode 非对称过载溢出阈值（`none` 关闭） |
| **跨 P Host RAM 池** | `ENABLE_KV_POOL` | `0` | 设为 `1` 自动起 `mooncake_master`、P 挂 `MultiConnector`、开 `HCCL_INTRA_ROCE_ENABLE=1` |
| | `KV_POOL_SEG_SIZE` | `64GB` | 每张 P 卡贡献给共享池的 Host RAM 容量（`2P` 即 `128 GiB`，`5P` 即 `320 GiB`） |
| | `KV_POOL_MASTER_PORT` / `KV_POOL_METRICS_PORT` | `50088` / `9003` | `mooncake_master` RPC 与 Prometheus 指标端口 |
| | `KV_POOL_TENANT` | `qwen4_35b_a3b_pd` | 共享 KV 池租户命名空间 |
| **通用透传** | `MODEL` / `SRC_DIR` / `CACHE_DIR` / `PGO_SO` | 同 `start-server.sh` | 权重、补丁树、编译与静态核缓存目录、PGO 优化库 |

---

## 4. 架构设计要点与部署后验证

### 4.1 为什么采用全 `TP=1` 的 `xP+yD` 架构？
- **Prefill 侧（`2P(TP=1)` vs `1P(TP=2)`）**：3B 激活参数小 MoE 在 `TP=2` 下冷 Prefill 仅 `11.7K tok/s`（Ascend Profile 显示 `hcom_allReduce_` 独占全部 Kernel `37.7%` / `1.11 s`，触达双卡 ~24 GB/s 通信墙）；改为 2 个独立 `TP=1` 节点后冷 Prefill 翻倍至 **`24.0K tok/s`**，`5P` 线性扩展至 **`58.7K tok/s`**（`121K` 长文 `51.6K tok/s`）。
- **P 节点为何保留 `MTP=2`**：Qwen4 MTP 草稿模型含 3 层独立 QSA KV Cache，`MooncakeConnectorV2` 握手校验要求 P/D 层数完全一致（64 层）；通过关闭 `CUDAGRAPH_MODE=NONE` 与 `STATIC_KERNEL=0` 实现轻量化启动。

### 4.2 部署后验证

```bash
# 1) 查看所有 P/D 容器、Proxy 与（若开启）Mooncake Store 共享池容量
P_DEVS=0,1 D_DEVS=2,3 bash start-pd.sh status

# 2) 开启 ENABLE_KV_POOL=1 或 HCCL_INTRA_ROCE_ENABLE=1 前检查参与 NPU 的 RoCE 光口状态
for d in 0 1 2 3; do echo -n "NPU $d: "; hccn_tool -i "$d" -link -g; done

# 3) 验证 Proxy 端到端推理
curl -s http://127.0.0.1:8020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"1+1="}],"max_tokens":32,"temperature":0}'
```
