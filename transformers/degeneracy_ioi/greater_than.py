"""Greater-than task (Hanna, Liu & Variengien, 2023) in the same dataset format as IOI.

    "The war lasted from the year 1732 to the year 17"  ->  any two-digit YY > 32

The metric is linear in the logits: mean logit of the endings greater than the start
year minus mean logit of the endings smaller than or equal to it.  It is stored as
weighted token sets: io_tok holds the (B, C) candidate tokens and s_tok the (B, C)
weights (+1/n_greater, -1/n_smaller), which selfrepair.answer_direction understands.

The paired corruption keeps noun and century and sets the start year to 01, so that
every ending is greater and the prompt carries no information about the threshold
(the "01" baseline of Hanna et al.).  Only start years whose prompt tokenizes as
[century token][two-digit token] are used; this is checked against the model's own
tokenizer, so tokenizers that split numbers differently simply yield fewer usable years
(an error is raised if too few remain).
"""

from __future__ import annotations

import random

import torch

from .ioi_data import IOIDataset

NOUNS = ["war", "expedition", "flight", "voyage", "contract", "drought", "famine", "siege",
         "reign", "strike", "journey", "project", "occupation", "tour", "trial",
         "pilgrimage", "campaign", "partnership", "dynasty", "rebellion"]
CENTURIES = ["15", "16", "17", "18"]
TEMPLATE = "The {noun} lasted from the year {c}{yy} to the year {c}"


def _single(model, text):
    t = model.to_tokens(text, prepend_bos=False)[0]
    return int(t[0]) if t.numel() == 1 else None


def make_greater_than_dataset(model, n_prompts: int = 200, seed: int = 0) -> IOIDataset:
    rng = random.Random(seed)
    two_digit = {f"{y:02d}": _single(model, f"{y:02d}") for y in range(100)}
    two_digit = {k: v for k, v in two_digit.items() if v is not None}
    valid = {}  # century -> usable start years
    for c in CENTURIES:
        ctok = _single(model, " " + c)
        if ctok is None:
            continue
        ys = []
        for y in range(2, 99):
            yy = f"{y:02d}"
            if yy not in two_digit:
                continue
            toks = model.to_tokens(f" {c}{yy}", prepend_bos=False)[0].tolist()
            if toks == [ctok, two_digit[yy]]:
                ys.append(yy)
        base = model.to_tokens(f" {c}01", prepend_bos=False)[0].tolist()
        if len(ys) >= 20 and "01" in two_digit and base == [ctok, two_digit["01"]]:
            valid[c] = ys
    if not valid:
        raise RuntimeError("greater-than: this tokenizer does not split years as "
                           "[century][two digits]; task unavailable for this model")

    cand_yy = sorted(two_digit)                      # every single-token ending 00..99
    cand_tok = torch.tensor([two_digit[k] for k in cand_yy])
    cand_val = torch.tensor([int(k) for k in cand_yy])

    clean, corrupt, prompts, cprompts, weights, end_pos = [], [], [], [], [], []
    cents = sorted(valid)
    for i in range(n_prompts):
        c = cents[i % len(cents)]
        yy = rng.choice(valid[c])
        noun = rng.choice(NOUNS)
        p = TEMPLATE.format(noun=noun, c=c, yy=yy)
        q = TEMPLATE.format(noun=noun, c=c, yy="01")
        ct = model.to_tokens(p, prepend_bos=True)[0].cpu()
        rt = model.to_tokens(q, prepend_bos=True)[0].cpu()
        if ct.numel() != rt.numel():
            raise RuntimeError(f"length mismatch:\n  {p}\n  {q}")
        greater = cand_val > int(yy)
        w = torch.where(greater, 1.0 / greater.sum(), -1.0 / (~greater).sum())
        clean.append(ct); corrupt.append(rt); prompts.append(p); cprompts.append(q)
        weights.append(w); end_pos.append(ct.numel() - 1)

    tok = model.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    P = max(t.numel() for t in clean)

    def pad_stack(seqs):
        out = torch.full((len(seqs), P), pad, dtype=torch.long)
        for j, t in enumerate(seqs):
            out[j, : t.numel()] = t
        return out

    B = len(clean)
    return IOIDataset(
        clean_tokens=pad_stack(clean), corrupt_tokens=pad_stack(corrupt),
        end_pos=torch.tensor(end_pos),
        io_tok=cand_tok[None, :].repeat(B, 1),
        s_tok=torch.stack(weights),
        prompts=prompts, corrupt_prompts=cprompts,
        template_id=[0] * B, order=["GT"] * B,
    )
