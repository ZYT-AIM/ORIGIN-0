#!/usr/bin/env bash
# Shared by RoboDojo launchers and by the installed XPolicyLab adapter.
export ORIGIN_0_VARIANT="${ORIGIN_0_VARIANT:-robodojo}"
case "$ORIGIN_0_VARIANT" in
    robodojo|cotrain_pretrain_robodojo) ;;
    *) echo "Unknown ORIGIN_0_VARIANT" >&2; exit 2 ;;
esac
if [[ -n "${ORIGIN_0_CHECKPOINT:-}${ORIGIN_0_BUNDLE:-}${ORIGIN_0_RUN_LABEL:-}" ]]; then
    echo "Unset legacy overrides. Select a published checkpoint with ORIGIN_0_VARIANT." >&2
    exit 2
fi
