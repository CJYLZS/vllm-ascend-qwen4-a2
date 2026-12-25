#!/usr/bin/env bash
# Qwen4 系列通用启动脚本（自包含，可推送 GitHub；本地集群可通过 run-local.sh 注入共享路径）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_DIR="${COMMON_LIB_DIR:-$HERE/lib}"

# 加载系列基座与规格配置
# shellcheck source=/dev/null
source "$LIB_DIR/base.sh"
# shellcheck source=/dev/null
source "$LIB_DIR/docker_ascend.sh"

VARIANT="${VARIANT:-35b-a3b}"
MODEL_CONF="$HERE/models/${VARIANT}.conf"
[ -f "$MODEL_CONF" ] || { echo "FATAL: 找不到规格配置 $MODEL_CONF" >&2; exit 1; }
# shellcheck source=/dev/null
source "$MODEL_CONF"

IMAGE="${IMAGE:-${BASE_IMAGE:?}}"
MODEL="${MODEL:?请指定 MODEL 权重绝对路径}"
NAME="${NAME:-qwen4-${VARIANT}}"
RUNTIME_ROOT="${RUNTIME_ROOT:-$HERE/runtime}"
HOST="$(hostname -s)"
INST_DIR="$RUNTIME_ROOT/$HOST/$NAME"
LOG_DIR="${LOG_DIR:-$INST_DIR/logs}"
CACHE_DIR="${CACHE_DIR:-$INST_DIR/cache}"
SRC_DIR="${SRC_DIR:-$INST_DIR/${BASE_TREE_DIR:-tree-v0350}}"
PGO_SO="${PGO_SO:-}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

STATIC_KERNEL_CACHE_DIR="${STATIC_KERNEL_CACHE_DIR:-$CACHE_DIR/static_kernel_compile_outputs}"
STATIC_KERNEL_INSTALL_CACHE_DIR="${STATIC_KERNEL_INSTALL_CACHE_DIR:-$CACHE_DIR/static_kernel_install_cache}"
mkdir -p "$LOG_DIR" "$CACHE_DIR" "$STATIC_KERNEL_CACHE_DIR" "$STATIC_KERNEL_INSTALL_CACHE_DIR"

if [ "$DRY_RUN" != "1" ]; then
  if [ "$FORCE" = "1" ]; then
    docker rm -f "$NAME" >/dev/null 2>&1 || true
  fi
  ascend_check_devices_free "$NAME" "$NPU_DEVICES"
  ascend_check_port_free "$PORT"
fi

ascend_device_args "$NPU_DEVICES"

EXTRA_MOUNTS=()
if [ -n "$PGO_SO" ]; then
  if [ -f "$PGO_SO" ]; then
    PGO_DEST="$(base_pgo_dest "$IMAGE" 2>/dev/null || true)"
    if [ -n "$PGO_DEST" ]; then
      EXTRA_MOUNTS+=(-v "$PGO_SO:$PGO_DEST:ro")
      echo "[start] pgo=1 $PGO_SO -> $PGO_DEST"
    fi
  else
    echo "[start] 提示：PGO_SO=$PGO_SO 不存在，跳过 PGO 挂载" >&2
  fi
fi

# 若存在已打补丁的本地源码树，则挂载覆盖镜像内 vllm-ascend
if [ -d "$SRC_DIR/vllm-ascend" ]; then
  EXTRA_MOUNTS+=(-v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend")
  echo "[start] overlay vllm-ascend=$SRC_DIR/vllm-ascend"
fi

JEMALLOC_PATH="$(base_jemalloc "$IMAGE" 2>/dev/null || true)"
EXTRA_ENVS=()

# 可选：单卡一键启用 Mooncake Store Host RAM KV 池（ENABLE_KV_POOL=1）
ENABLE_KV_POOL="${ENABLE_KV_POOL:-0}"
KV_POOL_AUTO_CFG=""
if [ "$ENABLE_KV_POOL" = "1" ]; then
  HAS_EXT_KV_CFG=0
  for _arg in "$@"; do
    [ "$_arg" = "--kv-transfer-config" ] && HAS_EXT_KV_CFG=1
  done
  if [ "$HAS_EXT_KV_CFG" = "0" ]; then
    KV_POOL_SEG_SIZE="${KV_POOL_SEG_SIZE:-64GB}"
    KV_POOL_MASTER_NAME="${KV_POOL_MASTER_NAME:-${NAME}-mooncake-master}"
    KV_POOL_MASTER_HOST="${KV_POOL_MASTER_HOST:-127.0.0.1}"
    KV_POOL_MASTER_PORT="${KV_POOL_MASTER_PORT:-50088}"
    KV_POOL_METRICS_PORT="${KV_POOL_METRICS_PORT:-9003}"
    KV_POOL_TENANT="${KV_POOL_TENANT:-qwen4_${VARIANT//-/_}}"
    KV_POOL_LOOKUP_RPC_PORT="${KV_POOL_LOOKUP_RPC_PORT:-0}"
    MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-$INST_DIR/mooncake.json}"
    VLLM_KV_CACHE_LAYOUT="${VLLM_KV_CACHE_LAYOUT:-BLHNC}"
    PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
    if [ "$DRY_RUN" != "1" ]; then
      cat > "$MOONCAKE_CONFIG_PATH" <<MCEOF
{
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend",
    "device_name": "",
    "master_server_address": "${KV_POOL_MASTER_HOST}:${KV_POOL_MASTER_PORT}",
    "global_segment_size": "${KV_POOL_SEG_SIZE}",
    "preferred_segment": true,
    "prefer_alloc_in_same_node": true,
    "enable_ssd_offload": false,
    "tenant_id": "${KV_POOL_TENANT}"
}
MCEOF
      if ! curl -sf --max-time 2 "http://${KV_POOL_MASTER_HOST}:${KV_POOL_METRICS_PORT}/metrics" >/dev/null 2>&1; then
        docker rm -f "$KV_POOL_MASTER_NAME" >/dev/null 2>&1 || true
        docker run -d --name "$KV_POOL_MASTER_NAME" --network host \
          "$IMAGE" \
          /usr/local/python3.12.13/bin/mooncake_master \
            --rpc_port "$KV_POOL_MASTER_PORT" \
            --metrics_port "$KV_POOL_METRICS_PORT" \
            --eviction_high_watermark_ratio 0.85 \
            --eviction_ratio 0.05 \
            --default_kv_lease_ttl 30000 >/dev/null
        sleep 2
        echo "[start] kv_pool master=$KV_POOL_MASTER_NAME (${KV_POOL_MASTER_HOST}:${KV_POOL_MASTER_PORT}, seg=${KV_POOL_SEG_SIZE})"
      fi
    fi
    KV_POOL_AUTO_CFG="{\"kv_connector\":\"AscendStoreConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"backend\":\"mooncake\",\"lookup_rpc_port\":\"${KV_POOL_LOOKUP_RPC_PORT}\"}}"
  fi
fi

[ -n "${VLLM_KV_CACHE_LAYOUT:-}" ] && EXTRA_ENVS+=(-e "VLLM_KV_CACHE_LAYOUT=$VLLM_KV_CACHE_LAYOUT")
[ -n "${VLLM_MOONCAKE_CONNECTOR_TIMEOUT:-}" ] && EXTRA_ENVS+=(-e "VLLM_MOONCAKE_CONNECTOR_TIMEOUT=$VLLM_MOONCAKE_CONNECTOR_TIMEOUT")
[ -n "${PYTHONHASHSEED:-}" ] && EXTRA_ENVS+=(-e "PYTHONHASHSEED=$PYTHONHASHSEED")
[ "${HCCL_INTRA_ROCE_ENABLE:-0}" = "1" ] && EXTRA_ENVS+=(-e "HCCL_INTRA_ROCE_ENABLE=1" -e "HCCL_INTRA_PCIE_ENABLE=0")
if [ -n "${MOONCAKE_CONFIG_PATH:-}" ]; then
  EXTRA_MOUNTS+=(-v "$MOONCAKE_CONFIG_PATH:$MOONCAKE_CONFIG_PATH:ro")
  EXTRA_ENVS+=(-e "MOONCAKE_CONFIG_PATH=$MOONCAKE_CONFIG_PATH")
fi
if [ -n "$JEMALLOC_PATH" ]; then
  EXTRA_ENVS+=(-e "LD_PRELOAD=$JEMALLOC_PATH")
  echo "[start] ld_preload=$JEMALLOC_PATH"
fi

# additional-config：A2 默认关闭 shared_expert multistream overlap；TP>1 启用 shared_expert_dp
ADD_CFG="{\"enable_cpu_binding\":true,\"multistream_overlap_shared_expert\":${MULTISTREAM_SHARED_EXPERT:-false}"
if [ "$TP" -gt 1 ]; then
  ADD_CFG="${ADD_CFG},\"enable_shared_expert_dp\":true"
fi
if [ "${STATIC_KERNEL:-0}" = "1" ]; then
  ADD_CFG="${ADD_CFG},\"ascend_compilation_config\":{\"enable_npugraph_ex\":false,\"enable_static_kernel\":true,\"enable_super_kernel\":${ENABLE_SUPER_KERNEL:-false}}"
fi
ADD_CFG="${ADD_CFG}}"

VLLM_ARGS=(
  vllm serve "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --data-parallel-size 1
  --tensor-parallel-size "$TP"
  --max-model-len "$MAXLEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_UTIL"
  --enable-prefix-caching
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
  --trust-remote-code
  --additional-config "$ADD_CFG"
)

[ "$TP" -gt 1 ] && VLLM_ARGS+=(--enable-expert-parallel)
[ -n "${QUANTIZATION:-}" ] && VLLM_ARGS+=(--quantization "$QUANTIZATION")
[ -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ] && [ "${NUM_GPU_BLOCKS_OVERRIDE}" != "0" ] && VLLM_ARGS+=(--num-gpu-blocks-override "$NUM_GPU_BLOCKS_OVERRIDE")
[ "${LANGUAGE_MODEL_ONLY:-0}" = "1" ] && VLLM_ARGS+=(--language-model-only)

if [ "${ENFORCE_EAGER:-0}" = "1" ]; then
  VLLM_ARGS+=(--enforce-eager)
else
  if [ "${STATIC_KERNEL:-0}" = "1" ]; then
    VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\"}")
  else
    VLLM_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\"}")
  fi
fi

if [ "${SPEC_TOKENS:-0}" -gt 0 ]; then
  SPEC_CFG="{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_TOKENS}"
  [ "${INDEX_SHARE:-1}" = "1" ] && SPEC_CFG="${SPEC_CFG},\"index_share_for_mtp_iteration\":true"
  if [ "${LOCAL_ARGMAX:-1}" = "1" ] && [ "$TP" -eq 1 ]; then
    SPEC_CFG="${SPEC_CFG},\"use_local_argmax_reduction\":true"
  fi
  SPEC_CFG="${SPEC_CFG}}"
  VLLM_ARGS+=(--speculative-config "$SPEC_CFG")
fi

if [ "${PLE_CPU_OFFLOAD:-1}" = "1" ]; then
  VLLM_ARGS+=(--engram-config '{"cpu_offload":true,"dp_shared_memory":false}')
fi

if [ -n "$KV_POOL_AUTO_CFG" ]; then
  VLLM_ARGS+=(--kv-transfer-config "$KV_POOL_AUTO_CFG")
fi

if [ -n "${PROFILE_DIR:-}" ]; then
  mkdir -p "$PROFILE_DIR"
  EXTRA_MOUNTS+=(-v "$PROFILE_DIR:/workspace/profile")
  VLLM_ARGS+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/workspace/profile","torch_profiler_with_stack":false,"torch_profiler_use_gzip":true}')
  echo "[start] profiler=torch dir=$PROFILE_DIR"
fi

echo "[start] name=$NAME variant=$VARIANT image=$IMAGE devs=$NPU_DEVICES tp=$TP port=$PORT maxlen=$MAXLEN spec=$SPEC_TOKENS ple_offload=$PLE_CPU_OFFLOAD sk=$STATIC_KERNEL"

CMD=(
  docker run -d --name "$NAME"
  "${ASCEND_DEVICE_ARGS[@]}"
  "${EXTRA_MOUNTS[@]}"
  "${EXTRA_ENVS[@]}"
  -v "$MODEL:$MODEL:ro"
  -v "$CACHE_DIR:/root/.cache"
  -v "$STATIC_KERNEL_CACHE_DIR:/workspace/static_kernel_compile_outputs:rw"
  -v "$STATIC_KERNEL_INSTALL_CACHE_DIR:/workspace/static_kernel_install_cache:rw"
  -v "$LOG_DIR:/var/log/vllm"
  -e "VLLM_ASCEND_STATIC_KERNEL_JOBS=${VLLM_ASCEND_STATIC_KERNEL_JOBS:-96}"
  -e "VLLM_ASCEND_STATIC_KERNEL_OP_CACHE=${VLLM_ASCEND_STATIC_KERNEL_OP_CACHE:-1}"
  -e "VLLM_ASCEND_DRAFT_LM_W8A8=${VLLM_ASCEND_DRAFT_LM_W8A8:-1}"
  -e "VLLM_ASCEND_MOE_UNPERMUTE_NO_ABS=${VLLM_ASCEND_MOE_UNPERMUTE_NO_ABS:-1}"
  -e "ASCEND_RT_VISIBLE_DEVICES=$NPU_DEVICES"
  -e "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True"
  -e "HCCL_BUFFSIZE=1024"
  -e "HCCL_OP_EXPANSION_MODE=AIV"
  -e "OMP_PROC_BIND=false"
  -e "OMP_NUM_THREADS=1"
  -e "OPENBLAS_NUM_THREADS=1"
  -e "TASK_QUEUE_ENABLE=1"
  -e "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000"
  "$IMAGE"
  "${VLLM_ARGS[@]}" "$@"
)

if [ "$DRY_RUN" = "1" ]; then
  printf 'DRY_RUN:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
