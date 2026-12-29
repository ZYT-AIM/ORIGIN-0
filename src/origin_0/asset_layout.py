"""Published paths relative to ORIGIN_0_ASSETS."""

BENCHMARK = "robotwin"
COTRAIN = "cotrain_pretrain_robotwin"
DEFAULT = "robotwin_clean"
PRETRAINED = "shared/pretrained"
UMT5 = "shared/umt5"


def inference_dir(benchmark=BENCHMARK):
    if benchmark != BENCHMARK:
        raise ValueError(f"Unknown inference release: {benchmark}")
    return f"{benchmark}/inference"


WEIGHTS = {
    DEFAULT: f"{inference_dir()}/Robotwin_posttrain.pt",
    COTRAIN: f"{PRETRAINED}/Cotrain_pretrain.pt",
}
