"""Indirect-object-identification (IOI) prompts with paired ABC corruptions.

Each clean prompt introduces two names (IO and S), repeats S, and asks the
model to complete with IO, e.g.

    "When Mary and John went to the store, John gave a drink to" -> " Mary"

Each corrupt prompt shares the clean prompt's template, place and object but
uses three fresh, distinct names (the "ABC" distribution of Wang et al., 2023).
Corrupt activations are the source for resample ablation: they carry the
template structure but no information about which name is the answer.

Names are restricted to single tokens, so a clean prompt and its corruption
have identical token lengths and the final position aligns. Prompts are
right-padded; with causal attention, padding after the final position cannot
affect activations at or before it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

NAMES = list(dict.fromkeys([
    "Mary", "John", "Tom", "James", "Dan", "Sid", "Martin", "Amy", "Kate", "Paul",
    "Anne", "Lisa", "Mark", "Jessica", "Sarah", "Michael", "David", "Robert",
    "Laura", "Emily", "Peter", "Rachel", "Steven", "Alice", "Bob", "Charlie",
    "Daniel", "Andrew", "Jennifer", "Thomas", "Richard", "Joseph", "Linda",
    "Susan", "Karen", "Nancy", "Betty", "Helen", "Sandra", "Donna", "Carol",
    "Ruth", "Sharon", "Michelle", "Kevin", "Brian", "George", "Edward", "Ronald",
    "Anthony", "Jason", "Matthew", "Gary", "Timothy", "Jose", "Larry", "Jeffrey",
    "Frank", "Scott", "Eric", "Stephen", "Jacob", "Raymond", "Patrick", "Jack",
    "Dennis", "Jerry", "Tyler", "Aaron", "Henry", "Adam", "Nathan", "Kyle",
    "Walter", "Harold", "Carl", "Arthur", "Ryan", "Roger", "Joe", "Juan",
    "Albert", "Bruce", "Ralph", "Roy", "Louis", "Russell", "Vincent", "Bobby",
]))

PLACES = ["store", "garden", "restaurant", "school", "hospital", "office",
          "house", "station", "park", "market"]

OBJECTS = ["drink", "book", "ring", "bone", "basketball", "computer",
           "necklace", "snack", "apple", "letter"]

# {A} and {B} are the two introduced names; {S} is the repeated subject.
TEMPLATES = [
    "When {A} and {B} went to the {PLACE}, {S} gave a {OBJ} to",
    "After {A} and {B} went to the {PLACE}, {S} gave a {OBJ} to",
    "While {A} and {B} were working at the {PLACE}, {S} gave a {OBJ} to",
    "Then, {A} and {B} had a long argument, and afterwards {S} said to",
    "Friends {A} and {B} found a {OBJ} at the {PLACE}. {S} gave it to",
    "When {A} and {B} got a {OBJ} at the {PLACE}, {S} decided to give it to",
]

# Held-out templates: different sentence frames, used only for replication.
# Every name follows a space: a sentence-initial name tokenizes differently.
TEMPLATES_HELDOUT = [
    "Afterwards, {A} and {B} went to the {PLACE}. {S} gave a {OBJ} to",
    "The {PLACE} {A} and {B} went to had a {OBJ}. {S} gave it to",
    "Later, {A} and {B} had a lot of fun at the {PLACE}. {S} gave a {OBJ} to",
    "Yesterday, {A} and {B} were thinking about going to the {PLACE}. {S} wanted to give a {OBJ} to",
    "The local big {PLACE} {A} and {B} went to had a {OBJ}. {S} gave it to",
    "Once {A} and {B} arrived at the {PLACE}, {S} handed a {OBJ} to",
]

TEMPLATE_SETS = {"main": TEMPLATES, "heldout": TEMPLATES_HELDOUT}


@dataclass
class IOIDataset:
    clean_tokens: torch.Tensor      # (N, P) long
    corrupt_tokens: torch.Tensor    # (N, P) long, same lengths as clean
    end_pos: torch.Tensor           # (N,) index of the last real token
    io_tok: torch.Tensor            # (N,) token id of " IO"
    s_tok: torch.Tensor             # (N,) token id of " S"
    prompts: list[str] = field(default_factory=list)
    corrupt_prompts: list[str] = field(default_factory=list)
    template_id: list[int] = field(default_factory=list)
    order: list[str] = field(default_factory=list)   # "ABBA" or "BABA"

    def __len__(self) -> int:
        return self.clean_tokens.shape[0]

    def to(self, device) -> "IOIDataset":
        for k in ("clean_tokens", "corrupt_tokens", "end_pos", "io_tok", "s_tok"):
            setattr(self, k, getattr(self, k).to(device))
        return self


def single_token_names(model, names=NAMES) -> list[str]:
    """Names that the model's tokenizer encodes as one token after a space."""
    keep = []
    for n in names:
        toks = model.to_tokens(" " + n, prepend_bos=False)[0]
        if toks.numel() == 1:
            keep.append(n)
    return keep


def make_ioi_dataset(model, n_prompts: int = 200, seed: int = 0,
                     templates=TEMPLATES, names=None, places=PLACES,
                     objects=OBJECTS) -> IOIDataset:
    rng = random.Random(seed)
    names = single_token_names(model, names or NAMES)
    if len(names) < 5:
        raise ValueError("fewer than 5 single-token names for this tokenizer")

    clean_seqs, corrupt_seqs = [], []
    prompts, corrupt_prompts, tids, orders = [], [], [], []
    io_ids, s_ids, end_pos = [], [], []

    for i in range(n_prompts):
        tid = i % len(templates)
        tpl = templates[tid]
        place, obj = rng.choice(places), rng.choice(objects)
        io, s = rng.sample(names, 2)
        order = "ABBA" if i % 2 == 0 else "BABA"
        a, b = (io, s) if order == "ABBA" else (s, io)
        clean = tpl.format(A=a, B=b, S=s, PLACE=place, OBJ=obj)

        pool = [x for x in names if x not in (io, s)]
        ct = model.to_tokens(clean, prepend_bos=True)[0].cpu()
        for _ in range(50):
            x, y, z = rng.sample(pool, 3)
            corrupt = tpl.format(A=x, B=y, S=z, PLACE=place, OBJ=obj)
            rt = model.to_tokens(corrupt, prepend_bos=True)[0].cpu()
            if rt.numel() == ct.numel():
                break
        else:
            raise RuntimeError(f"no length-matched corruption for:\n  {clean}")

        clean_seqs.append(ct)
        corrupt_seqs.append(rt)
        prompts.append(clean)
        corrupt_prompts.append(corrupt)
        tids.append(tid)
        orders.append(order)
        io_ids.append(model.to_single_token(" " + io))
        s_ids.append(model.to_single_token(" " + s))
        end_pos.append(ct.numel() - 1)

    tok = model.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    P = max(t.numel() for t in clean_seqs)

    def pad_stack(seqs):
        out = torch.full((len(seqs), P), pad, dtype=torch.long)
        for j, t in enumerate(seqs):
            out[j, : t.numel()] = t
        return out

    return IOIDataset(
        clean_tokens=pad_stack(clean_seqs),
        corrupt_tokens=pad_stack(corrupt_seqs),
        end_pos=torch.tensor(end_pos),
        io_tok=torch.tensor(io_ids),
        s_tok=torch.tensor(s_ids),
        prompts=prompts,
        corrupt_prompts=corrupt_prompts,
        template_id=tids,
        order=orders,
    )
