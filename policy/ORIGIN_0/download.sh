#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
export ORIGIN_0_ASSETS="${ORIGIN_0_ASSETS:-$dir/assets}"
exec python -m origin_0.download "$@"
