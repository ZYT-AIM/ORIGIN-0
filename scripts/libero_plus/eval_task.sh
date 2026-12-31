set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 || ! $1 =~ ^libero_(spatial|object|goal|10)$ || ! $2 =~ ^[0-9]+$ ]]; then
    printf 'Usage: bash %s <suite> <task_id> --output <directory>\n' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
task="$1:$2"
shift 2
for arg in "$@"; do
    case "$arg" in
        --task|--task=*|--merge|--merge=*) exit 2 ;;
    esac
done
exec bash "$here/eval.sh" --task "$task" "$@"
