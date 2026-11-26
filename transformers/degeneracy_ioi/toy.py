"""A small random transformer with a word-level tokenizer, for offline smoke tests.

It has no IOI ability; it only exercises every code path (hooks, projections,
decomposition identities, synergy) without downloading weights.
"""

from __future__ import annotations

import os
import re
import tempfile

import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformer_lens import HookedTransformer, HookedTransformerConfig
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from .ioi_data import NAMES, OBJECTS, PLACES, TEMPLATES, TEMPLATES_HELDOUT


def make_toy_tokenizer():
    from .greater_than import NOUNS, TEMPLATE
    words = set(NAMES) | set(PLACES) | set(OBJECTS) | set(NOUNS) | {f"{y:02d}" for y in range(100)}
    words |= set(re.findall(r"[A-Za-z]+", TEMPLATE.replace("{noun}", "")))
    for t in TEMPLATES + TEMPLATES_HELDOUT:
        t = re.sub(r"\{[A-Z]+\}", " ", t)
        words |= set(re.findall(r"\w+|[^\w\s]+", t))
    specials = ["<pad>", "<bos>", "<unk>"]
    vocab = {w: i for i, w in enumerate(specials + sorted(words))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    # split digit runs into pairs, as GPT-2 splits years into century + two digits
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(),
        pre_tokenizers.Split(Regex(r"\d\d"), behavior="isolated")])
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<bos>",
                                   eos_token="<bos>", pad_token="<pad>",
                                   unk_token="<unk>")
    # TransformerLens re-loads the tokenizer by path, so give it a local one.
    path = os.path.join(tempfile.mkdtemp(prefix="toy_tok_"), "tok")
    fast.save_pretrained(path)
    return AutoTokenizer.from_pretrained(path)


def make_toy_model(seed: int = 0, n_layers: int = 3, n_heads: int = 4,
                   d_model: int = 64, device: str = "cpu") -> HookedTransformer:
    torch.manual_seed(seed)
    tok = make_toy_tokenizer()
    cfg = HookedTransformerConfig(
        n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_head=d_model // n_heads,
        d_mlp=4 * d_model, n_ctx=64, d_vocab=len(tok), act_fn="gelu",
        normalization_type="LN", seed=seed, device=device,
    )
    model = HookedTransformer(cfg, tokenizer=tok)
    with torch.no_grad():  # non-trivial final LayerNorm affine, to test that path
        model.ln_final.w.copy_(1 + 0.3 * torch.randn_like(model.ln_final.w))
        model.ln_final.b.copy_(0.3 * torch.randn_like(model.ln_final.b))
        model.b_U.copy_(0.1 * torch.randn_like(model.b_U))
    model.eval()
    return model
