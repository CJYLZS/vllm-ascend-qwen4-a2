#!/usr/bin/env bash
# =============================================================================
# docker_ascend.sh —— Ascend 910B3 (A2) 容器启动公共函数（支持单卡/多卡子集挂载）
# =============================================================================

ascend_device_args() {
  local devs="${1:-0,1,2,3,4,5,6,7}"
  ASCEND_DEVICE_ARGS=(--privileged --network host --shm-size 128g)
  local IFS=',' d
  for d in $devs; do
    d="${d// /}"
    [ -n "$d" ] && ASCEND_DEVICE_ARGS+=(--device "/dev/davinci${d}")
  done
  ASCEND_DEVICE_ARGS+=(
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
    -v /usr/local/dcmi:/usr/local/dcmi:ro
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro
    -v /etc/hccn.conf:/etc/hccn.conf:ro
    -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro
  )
}

ascend_check_devices_free() {
  local name="$1"
  local devs="${2:-0}"
  local allow_foreign="${3-deepseek-v4}"
  local conflict="" c d
  local IFS=','
  for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
    [ "$c" = "$name" ] && continue
    case " $allow_foreign " in *" $c "*) continue ;; esac
    local cdevs
    cdevs="$(docker inspect -f '{{json .HostConfig.Devices}}' "$c" 2>/dev/null || true)"
    for d in $devs; do
      d="${d// /}"
      if printf '%s' "$cdevs" | grep -q "\"/dev/davinci${d}\""; then
        conflict="$conflict ${c}(davinci${d})"
      fi
    done
  done
  if [ -n "$conflict" ]; then
    echo "FATAL: 目标 NPU 设备正被其他容器占用:$conflict" >&2
    return 2
  fi
  return 0
}

ascend_check_port_free() {
  local port="$1"
  if ss -ltn 2>/dev/null | grep -q ":${port} "; then
    echo "FATAL: 端口 ${port} 已被占用" >&2
    return 2
  fi
  return 0
}

ascend_resolve_pgo_so() {
  local pyver="$1"
  local common_dir="${2:-${COMMON_DIR:-}}"
  [ -n "$common_dir" ] || return 1
  local candidate=""
  case "$pyver" in
    3.12.13) candidate="$common_dir/pgo/optim/pgo/libpython3.12.so.1.0" ;;
    3.12.16) candidate="$common_dir/pgo/optim/pgo-3.12.16/libpython${pyver%.*}.so.1.0" ;;
    *)       candidate="$common_dir/pgo/optim/pgo-${pyver}/libpython${pyver%.*}.so.1.0" ;;
  esac
  if [ -f "$candidate" ]; then
    printf '%s' "$candidate"
    return 0
  fi
  return 1
}
