"""Published paths relative to ORIGIN_0_ASSETS."""

BENCHMARK = "robotwin"
ROBODOJO = "robodojo"
LIBERO_PLUS = "libero_plus"
COTRAIN = "cotrain_pretrain_robotwin"
COTRAIN_ROBODOJO = "cotrain_pretrain_robodojo"
DEFAULT = "robotwin_clean"
PRETRAINED = "shared/pretrained"
PRETRAIN_STATS = f"{PRETRAINED}/stats"
UMT5 = "shared/umt5"
BENCHMARKS = (BENCHMARK, ROBODOJO, LIBERO_PLUS)
PRETRAIN_VARIANTS = (COTRAIN, COTRAIN_ROBODOJO)


def inference_dir(benchmark=BENCHMARK):
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown inference release: {benchmark}")
    if benchmark == LIBERO_PLUS:
        return "Libero-plus/inference"
    return f"{benchmark}/inference"


WEIGHTS = {
    DEFAULT: f"{inference_dir()}/Robotwin_posttrain.pt",
    COTRAIN: f"{PRETRAINED}/Cotrain_pretrain.pt",
    COTRAIN_ROBODOJO: f"{PRETRAINED}/Cotrain_pretrain.pt",
    ROBODOJO: f"{inference_dir(ROBODOJO)}/Robodojo_posttrain.pt",
    LIBERO_PLUS: f"{inference_dir(LIBERO_PLUS)}/post-trained-ckpt/step_040000.pt",
}
