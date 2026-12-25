#!/usr/bin/env bash
# =============================================================================
# start-pd.sh —— Qwen4 系列单机 xP+yD PD 分离一键编排脚本（复用 start-server.sh）
#
# 典型用法（8 卡 Ascend 910B3）：
#   # 5P3D（重 Prefill / 长上下文 Agent）
#   MODEL=/path/to/Qwen4-35B-A3B-w4a8 P_DEVS=0,1,2,3,4 D_DEVS=5,6,7 bash start-pd.sh up
#   # 2P6D（重 Decode / 深度思考高并发输出）
#   MODEL=/path/to/Qwen4-35B-A3B-w4a8 P_DEVS=0,1 D_DEVS=2,3,4,5,6,7 bash start-pd.sh up
#   # 2P2D（4 卡均衡）
#   MODEL=/path/to/Qwen4-35B-A3B-w4a8 P_DEVS=0,1 D_DEVS=2,3 bash start-pd.sh up
#   # 查看状态 / 停止集群
#   P_DEVS=0,1,2,3,4 D_DEVS=5,6,7 bash start-pd.sh status
#   P_DEVS=0,1,2,3,4 D_DEVS=5,6,7 bash start-pd.sh stop
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-up}"

export VARIANT="${VARIANT:-35b-a3b}"
PREFIX="${NAME_PREFIX:-qwen4-${VARIANT}}"
P_DEVS="${P_DEVS:-0,1}"
D_DEVS="${D_DEVS:-2,3}"
P_PORT_BASE="${P_PORT_BASE:-8101}"
D_PORT_BASE="${D_PORT_BASE:-8201}"
P_KV_PORT_BASE="${P_KV_PORT_BASE:-20101}"
D_KV_PORT_BASE="${D_KV_PORT_BASE:-20201}"
PROXY_PORT="${PROXY_PORT:-8020}"
PROXY_HOST="${PROXY_HOST:-0.0.0.0}"

# Prefill / Decode role-specific defaults (all TP=1, BLHNC for MooncakeConnectorV2)
P_MAX_BATCHED_TOKENS="${P_MAX_BATCHED_TOKENS:-8192}"
P_CUDAGRAPH_MODE="${P_CUDAGRAPH_MODE:-NONE}"
P_STATIC_KERNEL="${P_STATIC_KERNEL:-0}"
P_GPU_UTIL="${P_GPU_UTIL:-0.94}"
P_BLOCKS_OVERRIDE="${P_BLOCKS_OVERRIDE:-1109}"

D_MAX_BATCHED_TOKENS="${D_MAX_BATCHED_TOKENS:-4096}"
D_CUDAGRAPH_MODE="${D_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
D_STATIC_KERNEL="${D_STATIC_KERNEL:-1}"
D_GPU_UTIL="${D_GPU_UTIL:-0.94}"
D_BLOCKS_OVERRIDE="${D_BLOCKS_OVERRIDE:-1109}"

# PR #27287 Dual-side Prefix Affinity + Balanced LRU + Bounded-Load Overflow
PROXY_PREFILL_AFFINITY="${PROXY_PREFILL_AFFINITY:-1}"
PROXY_DECODE_AFFINITY="${PROXY_DECODE_AFFINITY:-1}"
PROXY_AFFINITY_STRATEGY="${PROXY_AFFINITY_STRATEGY:-balanced}"
PROXY_DECODE_MAX_SLACK="${PROXY_DECODE_MAX_SLACK:-4}"
READY_TIMEOUT="${READY_TIMEOUT:-600}"

IFS=',' read -r -a P_ARR <<< "$P_DEVS"
IFS=',' read -r -a D_ARR <<< "$D_DEVS"

if [ "${#P_ARR[@]}" -lt 1 ] || [ "${#D_ARR[@]}" -lt 1 ]; then
  echo "FATAL: P_DEVS 与 D_DEVS 均至少需要 1 张 NPU（如 P_DEVS=0,1 D_DEVS=2,3）" >&2
  exit 1
fi

stop_cluster() {
  echo "[pd] stopping containers with prefix ${PREFIX}-p* / ${PREFIX}-d* ..."
  local names=()
  for i in "${!P_ARR[@]}"; do names+=("${PREFIX}-p${i}"); done
  for i in "${!D_ARR[@]}"; do names+=("${PREFIX}-d${i}"); done
  docker rm -f "${names[@]}" >/dev/null 2>&1 || true
  echo "[pd] stopped ${#names[@]} containers."
}

status_cluster() {
  echo "=== PD Containers (${#P_ARR[@]}P${#D_ARR[@]}D) ==="
  docker ps -a --filter "name=^/${PREFIX}-[pd][0-9]+$" --format "table {{.Names}}\t{{.Status}}"
  echo "=== Health Checks ==="
  for i in "${!P_ARR[@]}"; do
    local p=$((P_PORT_BASE + i))
    local st="DOWN"
    curl -sf --max-time 2 "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && st="UP"
    echo "  P${i} (NPU ${P_ARR[$i]}, :${p}): $st"
  done
  for i in "${!D_ARR[@]}"; do
    local p=$((D_PORT_BASE + i))
    local st="DOWN"
    curl -sf --max-time 2 "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && st="UP"
    echo "  D${i} (NPU ${D_ARR[$i]}, :${p}): $st"
  done
  local pst="DOWN"
  curl -sf --max-time 2 "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1 && pst="UP"
  echo "  Proxy (:${PROXY_PORT}): $pst"
}

up_cluster() {
  : "${MODEL:?请设置 MODEL=/path/to/Qwen4-35B-A3B-w4a8}"
  echo "[pd] launching ${#P_ARR[@]}P${#D_ARR[@]}D (P_DEVS=${P_DEVS}, D_DEVS=${D_DEVS}, D_SK=${D_STATIC_KERNEL}, proxy=:${PROXY_PORT})"

  local p_ports=() p_hosts=() d_ports=() d_hosts=()

  for i in "${!P_ARR[@]}"; do
    local dev="${P_ARR[$i]// /}"
    local port=$((P_PORT_BASE + i))
    local kv_port=$((P_KV_PORT_BASE + i))
    local cname="${PREFIX}-p${i}"
    p_ports+=("$port")
    p_hosts+=("127.0.0.1")
    local kv_cfg="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_producer\",\"kv_port\":\"${kv_port}\",\"engine_id\":\"prefill-${i}\",\"kv_connector_extra_config\":{\"use_ascend_direct\":true,\"prefill\":{\"dp_size\":1,\"tp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1}}}"
    NAME="$cname" \
    PORT="$port" \
    NPU_DEVICES="$dev" \
    TP=1 \
    STATIC_KERNEL="$P_STATIC_KERNEL" \
    CUDAGRAPH_MODE="$P_CUDAGRAPH_MODE" \
    MAX_NUM_BATCHED_TOKENS="$P_MAX_BATCHED_TOKENS" \
    NUM_GPU_BLOCKS_OVERRIDE="$P_BLOCKS_OVERRIDE" \
    GPU_UTIL="$P_GPU_UTIL" \
    VLLM_KV_CACHE_LAYOUT=BLHNC \
    VLLM_MOONCAKE_CONNECTOR_TIMEOUT=1800 \
    bash "$SCRIPT_DIR/start-server.sh" \
      --kv-transfer-config "$kv_cfg"
  done

  for i in "${!D_ARR[@]}"; do
    local dev="${D_ARR[$i]// /}"
    local port=$((D_PORT_BASE + i))
    local kv_port=$((D_KV_PORT_BASE + i))
    local cname="${PREFIX}-d${i}"
    d_ports+=("$port")
    d_hosts+=("127.0.0.1")
    local kv_cfg="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_consumer\",\"kv_port\":\"${kv_port}\",\"engine_id\":\"decode-${i}\",\"kv_connector_extra_config\":{\"use_ascend_direct\":true,\"prefill\":{\"dp_size\":1,\"tp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1}}}"
    NAME="$cname" \
    PORT="$port" \
    NPU_DEVICES="$dev" \
    TP=1 \
    STATIC_KERNEL="$D_STATIC_KERNEL" \
    CUDAGRAPH_MODE="$D_CUDAGRAPH_MODE" \
    MAX_NUM_BATCHED_TOKENS="$D_MAX_BATCHED_TOKENS" \
    NUM_GPU_BLOCKS_OVERRIDE="$D_BLOCKS_OVERRIDE" \
    GPU_UTIL="$D_GPU_UTIL" \
    VLLM_KV_CACHE_LAYOUT=BLHNC \
    VLLM_MOONCAKE_CONNECTOR_TIMEOUT=1800 \
    bash "$SCRIPT_DIR/start-server.sh" \
      --kv-transfer-config "$kv_cfg"
  done

  echo "[pd] waiting for all $((${#P_ARR[@]} + ${#D_ARR[@]})) engines to become healthy (timeout=${READY_TIMEOUT}s)..."
  local deadline=$((SECONDS + READY_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    local all_ok=1
    for i in "${!P_ARR[@]}"; do
      local cname="${PREFIX}-p${i}"
      if [ "$(docker inspect -f '{{.State.Running}}' "$cname" 2>/dev/null || echo false)" != "true" ]; then
        echo "FATAL: $cname exited prematurely" >&2
        docker logs --tail 30 "$cname" 2>&1 || true
        exit 1
      fi
      curl -sf --max-time 2 "http://127.0.0.1:$((P_PORT_BASE + i))/health" >/dev/null 2>&1 || all_ok=0
    done
    for i in "${!D_ARR[@]}"; do
      local cname="${PREFIX}-d${i}"
      if [ "$(docker inspect -f '{{.State.Running}}' "$cname" 2>/dev/null || echo false)" != "true" ]; then
        echo "FATAL: $cname exited prematurely" >&2
        docker logs --tail 30 "$cname" 2>&1 || true
        exit 1
      fi
      curl -sf --max-time 2 "http://127.0.0.1:$((D_PORT_BASE + i))/health" >/dev/null 2>&1 || all_ok=0
    done
    if [ "$all_ok" = "1" ]; then
      echo "[pd] all engines healthy."
      break
    fi
    sleep 3
  done

  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "FATAL: timeout waiting for PD engines" >&2
    status_cluster
    exit 1
  fi

  local proxy_args=(
    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
    --host "$PROXY_HOST" --port "$PROXY_PORT"
    --prefiller-hosts "${p_hosts[@]}" --prefiller-ports "${p_ports[@]}"
    --decoder-hosts "${d_hosts[@]}" --decoder-ports "${d_ports[@]}"
    --affinity-strategy "$PROXY_AFFINITY_STRATEGY"
  )
  [ "$PROXY_PREFILL_AFFINITY" = "1" ] && proxy_args+=(--enable-prefill-affinity)
  [ "$PROXY_DECODE_AFFINITY" = "1" ] && proxy_args+=(--enable-decode-affinity)
  [ -n "$PROXY_DECODE_MAX_SLACK" ] && [ "$PROXY_DECODE_MAX_SLACK" != "none" ] && proxy_args+=(--decode-affinity-max-slack "$PROXY_DECODE_MAX_SLACK")

  local proxy_cmd
  printf -v proxy_cmd '%q ' "${proxy_args[@]}"
  docker exec "${PREFIX}-p0" bash -c 'pids=$(ps aux | grep "[l]oad_balance_proxy_server_example.py" | awk "{print \$2}" || true); [ -n "$pids" ] && kill $pids || true'
  docker exec -d "${PREFIX}-p0" bash -c "${proxy_cmd} >/var/log/vllm/pd_proxy.log 2>&1"

  for j in $(seq 1 20); do
    if curl -sf --max-time 2 "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1; then
      echo "[pd] proxy ready at http://127.0.0.1:${PROXY_PORT} (${j}s)"
      curl -sS --max-time 3 "http://127.0.0.1:${PROXY_PORT}/healthcheck"
      echo ""
      return 0
    fi
    sleep 1
  done
  echo "FATAL: proxy failed to start" >&2
  docker exec "${PREFIX}-p0" tail -n 30 /var/log/vllm/pd_proxy.log 2>&1 || true
  exit 1
}

case "$ACTION" in
  up)     up_cluster ;;
  stop)   stop_cluster ;;
  status) status_cluster ;;
  *)      echo "Usage: $0 {up|stop|status}" >&2; exit 2 ;;
esac
