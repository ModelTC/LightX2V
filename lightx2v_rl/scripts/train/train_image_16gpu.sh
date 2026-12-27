#!/usr/bin/env bash
# Launch SDXL (default), Z-Image-Turbo or Qwen-Image-2512 on two eight-GPU nodes.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

if [[ "${1:-}" != 0 && "${1:-}" != 1 ]]; then
    printf 'Usage: %s {0|1} [--z-image-turbo|--qwen-image-2512] [--flash|--cfg5|--cfg5-full-grad|--algorithm NAME] [--geneval-data|--multi-reward [--pickscore-only]] [--swanlab] [--check-config] [key=value ...]\n' "$0" >&2
    exit 2
fi
NODE_RANK="$1"
shift
RECIPE=sdxl_diffusionart
CHECK_CONFIG=0
GENEVAL_DATA=0
MULTI_REWARD=0
PICKSCORE_ONLY=0
SWANLAB=0
Z_IMAGE_TURBO=0
QWEN_2512=0
CFG5_RECIPE=""
POLICY_ALGORITHM=""
while (( $# )); do
    case "$1" in
        --flash) RECIPE=sdxl_diffusionart_flash ;;
        --cfg5) CFG5_RECIPE=sdxl_diffusionart_flash_cfg5 ;;
        --cfg5-full-grad) CFG5_RECIPE=sdxl_diffusionart_flash_cfg5_full_grad ;;
        --algorithm)
            case "${2:-}" in
                flow_grpo|dancegrpo|dancegrpo_max_group_std|flow_grpo_fast|flow_dppo|longcat|longcat-geo) POLICY_ALGORITHM="${2//-/_}" ;;
                *) printf 'Choose flow_grpo, dancegrpo, dancegrpo_max_group_std, flow_grpo_fast, flow_dppo, longcat, or longcat-geo.\n' >&2; exit 2 ;;
            esac
            shift
            ;;
        --geneval-data) GENEVAL_DATA=1 ;;
        --multi-reward) MULTI_REWARD=1 ;;
        --pickscore-only) PICKSCORE_ONLY=1 ;;
        --z-image-turbo) Z_IMAGE_TURBO=1 ;;
        --qwen-image-2512) QWEN_2512=1 ;;
        --swanlab) SWANLAB=1 ;;
        --check-config) CHECK_CONFIG=1 ;;
        *) break ;;
    esac
    shift
done
RECIPE="${CFG5_RECIPE:-$RECIPE}"
if [[ -n "$POLICY_ALGORITHM" ]]; then
    if [[ "$RECIPE" != sdxl_diffusionart ]]; then
        printf '%s\n' '--algorithm cannot be combined with --flash, --cfg5, or --cfg5-full-grad.' >&2
        exit 2
    fi
    RECIPE="sdxl_$POLICY_ALGORITHM"
fi
DEFAULT_TRAIN_PYTHON="$PWD/lightx2v_rl/.venv-rl/bin/python"
if [[ ! -x "$DEFAULT_TRAIN_PYTHON" ]]; then
    DEFAULT_TRAIN_PYTHON=python3
fi
if (( QWEN_2512 )); then
    if (( Z_IMAGE_TURBO || ! MULTI_REWARD || ! PICKSCORE_ONLY )) || [[ "$RECIPE" != sdxl_longcat_geo ]]; then
        printf '%s\n' 'Qwen-Image-2512 uses --algorithm longcat-geo --multi-reward --pickscore-only.' >&2
        exit 2
    fi
    RECIPE=qwen_image_2512_longcat_geo
fi
if (( Z_IMAGE_TURBO )); then
    if (( ! MULTI_REWARD )) || [[ "$RECIPE" != sdxl_diffusionart && "$RECIPE" != sdxl_longcat_geo ]]; then
        printf '%s\n' 'Z-Image supports the Flash and LongCat-Geo recipes with --multi-reward.' >&2
        exit 2
    fi
    if [[ "$RECIPE" == sdxl_longcat_geo ]]; then
        RECIPE=z_image_turbo_longcat_geo
    else
        RECIPE=z_image_turbo_diffusionart_flash
    fi
fi
if (( SWANLAB )); then
    if (( Z_IMAGE_TURBO )); then
        export LIGHTX2V_Z_IMAGE_SWANLAB=1
    elif (( QWEN_2512 )); then
        export LIGHTX2V_QWEN_2512_SWANLAB=1
    else
        export LIGHTX2V_SDXL_SWANLAB=1
    fi
fi
TRAIN_PYTHON="${LIGHTX2V_RL_PYTHON:-$DEFAULT_TRAIN_PYTHON}"
if (( PICKSCORE_ONLY && ((! Z_IMAGE_TURBO && ! QWEN_2512) || ! MULTI_REWARD) )); then
    printf '%s\n' 'Use --pickscore-only with a supported GenEval training recipe.' >&2
    exit 2
fi
if (( MULTI_REWARD )); then
    SCORE_MODEL=diffusionart_multireward
    SCORE_METRIC=clipscore
    SCORE_ENDPOINT=multireward_endpoint
    DEFAULT_SCORE_PYTHON="$PWD/lightx2v_rl/.venv-reward/bin/python"
    if (( PICKSCORE_ONLY )); then
        SCORE_MODEL=diffusionart_pickscore
        SCORE_METRIC=pickscore
    else
        export GENEVAL_PYTHON="${GENEVAL_PYTHON:-$PWD/lightx2v_rl/.venv-geneval/bin/python}"
    fi
    READY_ATTEMPTS=600
else
    SCORE_MODEL=pickscore
    SCORE_METRIC=pickscore
    SCORE_ENDPOINT=pickscore_endpoint
    DEFAULT_SCORE_PYTHON="$TRAIN_PYTHON"
    READY_ATTEMPTS=120
fi
SCORE_PYTHON="${LIGHTX2V_REWARD_PYTHON:-$DEFAULT_SCORE_PYTHON}"
export PYTHONPATH="$PWD/lightx2v_rl${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

IFS=, read -r -a TRAIN_GPUS <<< "$CUDA_VISIBLE_DEVICES"
if (( ${#TRAIN_GPUS[@]} != 8 )); then
    printf 'This launcher requires 8 visible GPU IDs on each node.\n' >&2
    exit 2
fi
RANKS_PER_NODE=8
SCORE_GPUS=("${TRAIN_GPUS[@]}")
if (( QWEN_2512 )); then
    GPUS_PER_REPLICA="${QWEN_GPUS_PER_REPLICA:-2}"
    case "$GPUS_PER_REPLICA" in
        2|4|8) ;;
        *) printf '%s\n' 'QWEN_GPUS_PER_REPLICA must be 2, 4, or 8.' >&2; exit 2 ;;
    esac
    RANKS_PER_NODE=$((8 / GPUS_PER_REPLICA))
    SCORE_GPUS=()
    for ((index=GPUS_PER_REPLICA - 1; index<8; index+=GPUS_PER_REPLICA)); do
        SCORE_GPUS+=("${TRAIN_GPUS[index]}")
    done
fi
if (( ! CHECK_CONFIG )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node address on both nodes.}"
fi
MASTER_PORT="${MASTER_PORT:-$((29651 + Z_IMAGE_TURBO + 2 * QWEN_2512))}"
SCORE_BASE_PORT="${SDXL_PICKSCORE_PORT:-18791}"
if (( ! CHECK_CONFIG )); then
    # Each node picks its own local range before constructing its reward endpoints.
    SCORE_BASE_PORT="$("$SCORE_PYTHON" - "$SCORE_BASE_PORT" "${#SCORE_GPUS[@]}" "${SDXL_PICKSCORE_PORT:-}" <<'PY'
import errno
import socket
import sys
from contextlib import ExitStack

try:
    preferred = int(sys.argv[1])
except ValueError:
    raise SystemExit("SDXL_PICKSCORE_PORT must be an integer port.") from None
count = int(sys.argv[2])
pinned = bool(sys.argv[3])
if not 1 <= preferred <= 65536 - count:
    raise SystemExit(f"SDXL_PICKSCORE_PORT must be in [1, {65536 - count}].")
starts = (preferred,) if pinned else range(preferred, min(preferred + 32 * count, 65537 - count), count)
for start in starts:
    with ExitStack() as sockets:
        for port in range(start, start + count):
            sock = sockets.enter_context(socket.socket())
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as error:
                if pinned or error.errno != errno.EADDRINUSE:
                    raise SystemExit(
                        f"Cannot bind local reward port 127.0.0.1:{port}: {error.strerror}. "
                        "Set SDXL_PICKSCORE_PORT to a free range or unset it for automatic selection."
                    ) from None
                break
        else:
            if start != preferred:
                print(f"Default reward ports busy; using 127.0.0.1:{start}–{start + count - 1}.", file=sys.stderr)
            print(start)
            break
else:
    raise SystemExit("No free local reward port range found. Set SDXL_PICKSCORE_PORT to a free range.")
PY
)"
fi
SCORE_URLS=()
for index in "${!SCORE_GPUS[@]}"; do
    SCORE_URLS+=("http://127.0.0.1:$((SCORE_BASE_PORT + index))")
done
SCORE_POOL="$(IFS=,; printf '[%s]' "${SCORE_URLS[*]}")"
REWARD_CONFIG="$SCORE_MODEL"
if (( PICKSCORE_ONLY )); then
    REWARD_CONFIG=diffusionart_multireward
fi
ARGS=(--config "$RECIPE" --reward-config "$REWARD_CONFIG" "reward.$SCORE_ENDPOINT=$SCORE_POOL")
if (( PICKSCORE_ONLY )); then
    ARGS+=(reward.pickscore_only=true)
fi
if (( QWEN_2512 )); then
    ARGS+=("training.gpus_per_replica=$GPUS_PER_REPLICA")
    for override in "$@"; do
        if [[ "$override" == training.gpus_per_replica=* ]]; then
            printf '%s\n' 'Set QWEN_GPUS_PER_REPLICA to configure Qwen model placement.' >&2
            exit 2
        fi
    done
fi
if (( GENEVAL_DATA && ! MULTI_REWARD )); then
    # Keep the output directory used by existing --geneval-data runs.
    ARGS+=("training.output_dir=lightx2v_rl/outputs/${RECIPE}_pickscore_geneval")
fi
if (( CHECK_CONFIG )); then
    WORLD_SIZE=$((2 * RANKS_PER_NODE)) "$TRAIN_PYTHON" -m lightx2v_rl.train --check-config "${ARGS[@]}" "$@"
    exit
fi
WORLD_SIZE=$((2 * RANKS_PER_NODE)) "$TRAIN_PYTHON" -m lightx2v_rl.train --check-config "${ARGS[@]}" "$@"
for override in "$@"; do
    if [[ "$override" == "reward.$SCORE_ENDPOINT="* || "$override" == reward.placement=* ]]; then
        printf 'The launcher manages reward endpoints and stage synchronization.\n' >&2
        exit 2
    fi
done

mkdir -p lightx2v_rl/outputs
LOG_DIR="$(mktemp -d "$PWD/lightx2v_rl/outputs/${RECIPE}_node${NODE_RANK}_XXXXXXXX")"
SCORE_PIDS=()
TRAIN_PID=""
cleanup() {
    if [[ -n "$TRAIN_PID" ]]; then
        kill -TERM "$TRAIN_PID" 2>/dev/null || true
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    for pid in "${SCORE_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${SCORE_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for index in "${!SCORE_GPUS[@]}"; do
    port=$((SCORE_BASE_PORT + index))
    CUDA_VISIBLE_DEVICES="${SCORE_GPUS[index]}" "$SCORE_PYTHON" -m lightx2v_rl.rewards.server \
        --models "$SCORE_MODEL" --pickscore-device cuda:0 --hps-device cuda:0 \
        --port "$port" >"$LOG_DIR/$SCORE_MODEL-$index.log" 2>&1 &
    SCORE_PIDS+=("$!")
done
for index in "${!SCORE_GPUS[@]}"; do
    port=$((SCORE_BASE_PORT + index))
    ready=0
    for ((attempt=0; attempt<READY_ATTEMPTS; attempt++)); do
        kill -0 "${SCORE_PIDS[index]}" 2>/dev/null || break
        if health="$(curl --noproxy '*' -fsS --max-time 1 "http://127.0.0.1:$port/health" 2>/dev/null)" &&
            [[ "$health" == *\"$SCORE_METRIC\"* ]]; then
            ready=1
            break
        fi
        sleep 1
    done
    if (( ! ready )); then
        printf 'Reward service failed to start. See %s/%s-%s.log\n' "$LOG_DIR" "$SCORE_MODEL" "$index" >&2
        exit 1
    fi
done

printf 'Node %s, logs in %s\n' "$NODE_RANK" "$LOG_DIR"
"$TRAIN_PYTHON" -m torch.distributed.run --nnodes=2 --nproc-per-node="$RANKS_PER_NODE" \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m lightx2v_rl.train "${ARGS[@]}" "$@" > >(tee "$LOG_DIR/train.log") 2>&1 &
TRAIN_PID="$!"
wait "$TRAIN_PID"
TRAIN_PID=""
