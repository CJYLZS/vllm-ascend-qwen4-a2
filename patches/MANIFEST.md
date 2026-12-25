# 补丁清单与来源说明（`vllm-ascend v0.35.0rc1` 基座）

本仓库所有补丁均仅作用于 `vllm-ascend`（基线提交 `4ec488863`，`vllm` 零侵入），统一遵循 **Apache-2.0** 协议发布。各补丁来源与职责如下：

| 序号 | 补丁文件 | 核心作用 | 来源 / 致谢（Apache-2.0） |
|---|---|---|---|
| `0001` | `0001-static-kernel-fast-reload.patch` | 静态核（`static_kernel`）编译产物持久化缓存，重启秒级加载跳过重复编译 | 自研移植（源自 [vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2)，适配 `v0.35.0rc1`） |
| `0002` | `0002-pr26815-a2-textgr-small-batch.patch` | 910B (A2) 小批量 `TextGatedResidual` 融合优化，消除 Decode 阶段 `~4.1 ms/step` 瓶颈 | 上游 [vllm-ascend PR #26815](https://github.com/vllm-project/vllm-ascend/pull/26815) |
| `0003` | `0003-pr26863-gdn-fused-inproj.patch` | GDN 层 `in_proj` 融合投影，减少算子下发与访存开销 | 上游 [vllm-ascend PR #26863](https://github.com/vllm-project/vllm-ascend/pull/26863) |
| `0004` | `0004-pr27589-a2-triton-block-batching.patch` | 910B (A2) Triton 块级批处理调度优化 | 上游 [vllm-ascend PR #27589](https://github.com/vllm-project/vllm-ascend/pull/27589) |
| `0005` | `0005-pr27093-2d-tiled-triton.patch` | Qwen4 线性注意力 / 相关核函数 2D Tiled Triton 实现 | 上游 [vllm-ascend PR #27093](https://github.com/vllm-project/vllm-ascend/pull/27093) |
| `0006` | `0006-pr26923-ple-spec-decode-metadata.patch` | PLE + MTP 投机解码元数据准备路径优化 | 上游 [vllm-ascend PR #26923](https://github.com/vllm-project/vllm-ascend/pull/26923) |
| `0007` | `0007-ple-into-gdn-kv-merge.patch` | 将 PLE KV 组并入 GDN KV 组（`6 → 5` 组），减少缓存分组碎片 | 参考 [ndsryy/qwen4-35b-a3b-ascend-tp1-opt](https://modelscope.cn/models/ndsryy/qwen4-35b-a3b-ascend-tp1-opt/) 思路，在 `v0.35.0rc1` 重写 |
| `0008` | `0008-moe-unpermute-no-abs.patch` | MoE unpermute 移除冗余 `abs` 计算（位精确无损） | 参考 [ndsryy/qwen4-35b-a3b-ascend-tp1-opt](https://modelscope.cn/models/ndsryy/qwen4-35b-a3b-ascend-tp1-opt/) 思路，在 `v0.35.0rc1` 重写 |
| `0009` | `0009-draft-lm-head-w8a8-local-argmax.patch` | 仅对 MTP Draft LM Head 启用 W8A8 (`FRACTAL_NZ`) + `LocalArgmaxMixin`，Target 保持 100% BF16 无损 | 参考 [ndsryy/qwen4-35b-a3b-ascend-tp1-opt](https://modelscope.cn/models/ndsryy/qwen4-35b-a3b-ascend-tp1-opt/) 思路，在 `v0.35.0rc1` 独立实现（Target 无损版） |
| `0010` | `0010-decode-only-multistream-shared-expert.patch` | 基于 `forward_context.num_tokens <= 512` 的 Shared Expert 多流门控：Decode 享并行重叠收益，Eager Prefill 自动关闭避免同步与 AICore 争用 | 自研（本仓库原创，定位并修复多流导致短 Prefill 回退问题） |
| `0011` | `0011-pr28188-qwen4-triton-gdn-gate-qsa.patch` | Qwen4 Triton GDN / Shared Expert Gate-Add / QSA 核函数优化 | 上游 [vllm-ascend PR #28188](https://github.com/vllm-project/vllm-ascend/pull/28188) |
| `0012` | `0012-pr26924-qsa-rope-cache-gather.patch` | QSA RoPE 缓存行融合 Gather Triton 核函数 | 上游 [vllm-ascend PR #26924](https://github.com/vllm-project/vllm-ascend/pull/26924) |
| `0013` | `0013-pr27287-pd-proxy-decode-affinity-balanced-lru.patch` | PD Proxy 支持 Decode 侧前缀亲和、无偏斜均衡 LRU 放置与非对称过载溢出保护 | 上游 [vllm-ascend PR #27287](https://github.com/vllm-project/vllm-ascend/pull/27287) |
| `0014` | `0014-pr27039-pr27040-qwen4-mtp-lmhead-nz-and-fused-metadata.patch` | 主模型 `lm_head` 转 `FRACTAL_NZ`、MTP 隐状态快速缓冲（兼容未开启静态核的 `npugraph_ex` 模式）与 Triton 融合 GBSA 元数据准备，Decode 全并发再提速 `3.4%–4.2%` | 上游 [vllm-ascend PR #27039](https://github.com/vllm-project/vllm-ascend/pull/27039) + [PR #27040](https://github.com/vllm-project/vllm-ascend/pull/27040)（本仓库适配 `v0.35.0rc1`） |
| `0015` | `0015-qwen4-enable-c8-colocated-union-prefill.patch` | 放开单卡/混部模式下 `INT8_C8` 量化 KV 的 Union BF16 Prefill 门控，避免长文与并发 Prefill 回退至慢速 per-row INT8 GBSA（121K Prefill +18.0%，对非量化权重零影响） | 自研（本仓库原创，定位并修复 `uses_prefill_union()` 仅放行 PD 纯 P 节点的限制） |
