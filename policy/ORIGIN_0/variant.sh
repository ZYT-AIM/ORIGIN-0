#!/usr/bin/env bash
# Shared by both launchers and by the installed XPolicyLab adapter.
export ORIGIN_0_VARIANT="${ORIGIN_0_VARIANT:-robotwin_clean}"
case "$ORIGIN_0_VARIANT" in
    robotwin_clean|cotrain_pretrain_robotwin) ;;
    *) echo "Unknown ORIGIN_0_VARIANT" >&2; exit 2 ;;
esac
if [[ -n "${ORIGIN_0_CHECKPOINT:-}${ORIGIN_0_BUNDLE:-}${ORIGIN_0_RUN_LABEL:-}" || "${ORIGIN_0_TEXT_MODE:-online}" != online ]]; then
    echo "Unset legacy overrides. Select a published checkpoint with ORIGIN_0_VARIANT." >&2
    exit 2
fi
