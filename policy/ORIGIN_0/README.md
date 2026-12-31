# ORIGIN-0 for XPolicyLab

Follow the [installation instructions](../../README.md#inference-assets) from the ORIGIN-0 repository. The installer copies this adapter to the pinned XPolicyLab checkout. Keep the simulator in a separate environment.

Set `ORIGIN_0_ASSETS` to the absolute installed assets directory.

## RoboTwin

Select `robotwin_clean` or `cotrain_pretrain_robotwin` with `ORIGIN_0_VARIANT`. For direct XPolicyLab calls, pass that same value as the checkpoint name. The policy server logs the selected file and verifies its digest.

The adapter uses Aloha-AgileX end-effector control at 15 Hz. Reset once per episode, send each observation in order, and request a 15-action chunk every 15 steps.

## RoboDojo

Use `deploy_robodojo.yml`. Select `robodojo` or `cotrain_pretrain_robodojo` with `ORIGIN_0_VARIANT`. For direct XPolicyLab calls, pass that same value as the checkpoint name. Post-training uses `assets/robodojo/inference/`, including `Robodojo_posttrain.pt`. Co-training uses `Cotrain_pretrain.pt` and `shared/pretrained/stats`. Text is cache-only.

The adapter uses ARX X5 end-effector control at 25 Hz. Reset once per episode, send observations at 25 Hz, and request a 25-action chunk. The client uploads a new observation only at replan boundaries.
