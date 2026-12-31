"""Local Wan UMT5 inference."""

from functools import lru_cache
import hashlib
import html
from pathlib import Path
import re

import torch

from .checkpoint import checked_file, validate_state
from .conditioning import compose_prompt, policy_text
from .umt5 import WanTextEncoder


TOKENIZER_SHA256 = "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b"
ENCODER_SHA256 = "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d"


def load_tokenizer(root):
    from tokenizers import Tokenizer

    data = (Path(root) / "google/umt5-xxl/tokenizer.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("UMT5 tokenizer SHA-256 mismatch")
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(length=128, pad_id=0, pad_token="<pad>")
    return tokenizer


def tokenize(tokenizer, prompts):
    # Match the reference environment's whitespace cleaner (without optional ftfy).
    clean = [re.sub(r"\s+", " ", html.unescape(html.unescape(s)).strip()) for s in prompts]
    rows = tokenizer.encode_batch(clean, add_special_tokens=True)
    ids = torch.tensor([r.ids for r in rows], dtype=torch.long)
    mask = torch.tensor([r.attention_mask for r in rows], dtype=torch.bool)
    return ids, mask


def load_encoder(root, device):
    path = Path(root) / "models_t5_umt5-xxl-enc-bf16.pth"
    weights = checked_file(path, ENCODER_SHA256)
    with torch.device("meta"):
        model = WanTextEncoder().to(dtype=torch.bfloat16)
    validate_state(model, weights, "UMT5")
    model.load_state_dict(weights, strict=True, assign=True)
    return model.requires_grad_(False).eval().to(device)


class OnlineText:
    """Encode unseen prompts once per service, retaining at most 32 CPU entries."""

    def __init__(self, root, device, *, batch_size=1):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = load_tokenizer(root)
        self.model = load_encoder(root, self.device)
        self._cached = lru_cache(maxsize=32)(self._encode_one)

    @torch.inference_mode()
    def encode_prompts(self, prompts):
        ids, mask = tokenize(self.tokenizer, prompts)
        context = self.model(ids.to(self.device), mask.to(self.device)).cpu()
        if context.dtype != torch.bfloat16 or context.shape != (len(prompts), 128, 4096):
            raise ValueError("Invalid UMT5 output")
        return context, mask

    def _encode_one(self, prompt):
        context, mask = self.encode_prompts([prompt] * self.batch_size)
        return policy_text(context[0], mask[0])

    def read(self, instruction):
        return self._cached(compose_prompt(instruction))


class AuditedText:
    """Report the selected tensors to the optional serial audit without re-encoding."""

    def __init__(self, provider, audit):
        self.provider = provider
        self.audit = audit

    def read(self, instruction):
        source, tensors = "online", self.provider.read(instruction)
        self.audit.record("conditioning", instruction, source, tensors)
        return tensors
