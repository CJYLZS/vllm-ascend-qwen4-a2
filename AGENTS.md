# Qwen4 补丁仓工作规范

1. 动手优化前必须先做 Upstream Pre-check，按 L1 / L2 / L3 维护 `patches/MANIFEST.md`，严格 1 特性 = 1 独立 patch。
2. `repo/` 内严禁写入内网 IP、NFS 绝对路径、运行日志与 `.so` 二进制；本地集群偏好统一放在外层 `../LOCAL.md` 与 `../run-local.sh`。
3. 规格参数（TP/卡数/图桶/显存比例）统一放在 `models/<variant>.conf`，不硬编码进 `start-server.sh`。
