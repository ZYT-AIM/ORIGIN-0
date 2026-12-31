set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${POLICY_PYTHON:-python3}" "$here/evaluate.py" "$@"
