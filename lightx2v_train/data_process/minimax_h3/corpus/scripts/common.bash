# Shared by the four stage entry points. The caller's active Python is the default.
set -euo pipefail

run_stage() {
    local stage=$1 log_name=$2
    shift 2
    local script_dir python root arg pending= nodes rank
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    python=${PYTHON:-python3}
    root=${CORPUS_ROOT:-}
    nodes=${CORPUS_NUM_NODES:-1}
    rank=${CORPUS_NODE_RANK:-}
    for arg in "$@"; do
        if [[ -n $pending ]]; then
            case "$pending" in
                root) root=$arg ;;
                num-nodes) nodes=$arg ;;
                node-rank) rank=$arg ;;
            esac
            pending=
            continue
        fi
        case "$arg" in
            --root|--num-nodes|--node-rank) pending=${arg#--} ;;
            --root=*) root=${arg#--root=} ;;
            --num-nodes=*) nodes=${arg#--num-nodes=} ;;
            --node-rank=*) rank=${arg#--node-rank=} ;;
            -h|--help) "$python" "$script_dir/../../prepare_video_corpus.py" --help; return ;;
        esac
    done
    if [[ -n $pending ]]; then echo "Missing value for --$pending" >&2; return 2; fi
    if [[ -z $root ]]; then
        echo 'Set CORPUS_ROOT or pass --root DIRECTORY to select the shared corpus.' >&2
        return 2
    fi
    local -a options=()
    local log_dir="$root/logs/stages"
    if [[ $stage == score && $nodes != 1 && -z $rank ]]; then
        local host
        host=$(hostname -s)
        if [[ $host == master-0 || $host == *-master-0 ]]; then
            rank=0
        elif [[ $host =~ (^|-)worker-(0|[1-9][0-9]*)$ ]]; then
            rank=$((BASH_REMATCH[2] + 1))
        else
            echo "Cannot infer score rank from '$host'. Pass --node-rank or set CORPUS_NODE_RANK." >&2
            return 2
        fi
    fi
    rank=${rank:-0}
    if [[ $stage != download && ( $nodes != 1 || $rank != 0 ) ]]; then
        if ! [[ $nodes =~ ^[1-9][0-9]*$ && $rank =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo 'Expected numeric node count and rank.' >&2
            return 2
        fi
        if (( rank >= nodes )); then
            echo "Node rank $rank must be smaller than the node count $nodes." >&2
            return 2
        fi
        options+=(--num-nodes "$nodes" --node-rank "$rank")
        log_dir="$log_dir/node-$rank"
    fi
    if [[ $stage != download && -n ${VLLM_PYTHON:-} ]]; then
        options+=(--vllm-python "$VLLM_PYTHON")
    fi
    if [[ $stage == download || $stage == preprocess || $stage == caption || $stage == score ]]; then
        if [[ -n ${OMNI_MODEL:-} ]]; then options+=(--omni-model "$OMNI_MODEL"); fi
    fi
    if [[ $stage == preprocess || $stage == caption || $stage == score ]]; then
        if [[ -n ${OMNI_BASE_URL:-} ]]; then options+=(--omni-base-url "$OMNI_BASE_URL"); fi
        if [[ -n ${OMNI_MOE_BACKEND:-} ]]; then options+=(--omni-moe-backend "$OMNI_MOE_BACKEND"); fi
        if [[ -n ${OMNI_CONCURRENCY:-} ]]; then options+=(--omni-concurrency "$OMNI_CONCURRENCY"); fi
    fi
    if [[ $stage == preprocess && -n ${MEDIA_WORKERS_PER_GPU:-} ]]; then
        options+=(--media-workers-per-gpu "$MEDIA_WORKERS_PER_GPU")
    fi
    if [[ $stage == download || $stage == rewrite ]]; then
        if [[ -n ${REWRITER_MODELS:-} ]]; then options+=(--rewriter-model-dir "$REWRITER_MODELS"); fi
    fi
    if [[ $stage == rewrite ]]; then
        if [[ -n ${REWRITER_QUANT:-} ]]; then options+=(--rewriter-quant "$REWRITER_QUANT"); fi
        if [[ -n ${REWRITER_CONCURRENCY:-} ]]; then options+=(--rewriter-concurrency "$REWRITER_CONCURRENCY"); fi
    fi
    mkdir -p -- "$log_dir"
    local log="$log_dir/$log_name.log"
    {
        printf '\n[%s] %s started  root=%s\n' "$(date '+%F %T')" "$log_name" "$root"
        "$python" -u "$script_dir/../../prepare_video_corpus.py" --root "$root" "${options[@]}" "$@" --stage "$stage" || {
            local status=$?
            printf '[%s] %s failed (exit %d)\n' "$(date '+%F %T')" "$log_name" "$status" >&2
            return "$status"
        }
        printf '[%s] %s completed\n' "$(date '+%F %T')" "$log_name"
    } 2>&1 | tee -a -- "$log"
}
