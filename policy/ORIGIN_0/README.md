# ORIGIN-0 for XPolicyLab

Follow the [installation instructions](../../README.md#inference-assets) from the ORIGIN-0 repository. The installer copies this adapter to the pinned XPolicyLab checkout. Keep the simulator in a separate environment.

Set `ORIGIN_0_ASSETS` to the absolute installed assets directory. Select `robotwin_clean` or `cotrain_pretrain_robotwin` with `ORIGIN_0_VARIANT`. For direct XPolicyLab calls, pass that same value as the checkpoint name. The policy server logs the selected file and verifies its digest.

The adapter uses Aloha-AgileX end-effector control at 15 Hz. Reset once per episode, send each observation in order, and request a 15-action chunk every 15 steps.
