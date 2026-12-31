"""Train the tiny transformer writer. Run this on Kaggle (Settings: GPU on).

    python -m opachi.train_writer --data writer_data --out writer.npz

`--data` is the folder written by /export: writer_data.jsonl (question /
evidence / answer examples) and corpus.txt (everything the model has read).
Training happens in two mixed parts:

* language practice: predict the next character of text it has read, so it
  learns spelling and grammar;
* writing practice: given a question and evidence, write the answer. Only the
  answer characters are scored, so it learns to answer, not to copy prompts.

The result is saved as an .npz file that runs with numpy only (no PyTorch),
on Kaggle, a computer or a phone: /writer load writer.npz

Use --resume old_writer.npz to keep training a writer you already have
(gradual learning: export again after you've taught it more, then resume).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter

import numpy as np

from .copy_names import label_inputs, replace_words
from .transformer import END, PAD, BPETokenizer, CharTokenizer, TinyTransformer, ffn_size, model_name

SIZES = {  # name: (layers, heads, dimensions, tokens of context)
    "tiny": (2, 2, 64, 128),     # for a quick test on a CPU
    "small": (4, 4, 128, 256),
    "base": (6, 6, 192, 384),    # about 3M parameters: the Kaggle default
    "large": (8, 8, 256, 384),   # about 6M with the Llama design
    "xl": (9, 8, 256, 384),      # about 7M with the Llama design
    "10m": (9, 10, 320, 384),
}
KV_HEADS = {"tiny": 1, "small": 2, "base": 2, "large": 2, "xl": 2, "10m": 2}  # --arch llama: heads with their own keys and values


def load_data(folder: str) -> tuple[list[dict], list[str]]:
    with open(os.path.join(folder, "writer_data.jsonl"), encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    corpus_path = os.path.join(folder, "corpus.txt")
    corpus = []
    if os.path.exists(corpus_path):
        with open(corpus_path, encoding="utf-8") as f:
            corpus = [line.rstrip("\n") for line in f if line.strip()]
    return examples, corpus


def _question_key(row):
    return " ".join(row["question"].casefold().split()).rstrip(" ?.")


def supplement(train: list[dict], original: list[dict], extra: list[dict]) -> None:
    """Add at most one practice example per new question. Keep the original split fixed."""
    used = {_question_key(row) for row in original}
    for row in extra:
        key = _question_key(row)
        if key and key not in used and row["answer"].strip() and row["evidence"]:
            train.append(row)
            used.add(key)


def split_examples(examples: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Keep variants of a question together, even if the evidence order differs."""
    groups = {}
    for row in examples:
        question = _question_key(row)
        if not question or not row["answer"].strip():
            continue
        key = (tuple(sorted(row["evidence"])), row["answer"].strip())
        group = groups.setdefault(question, {})
        if key not in group or row.get("weight", 1) > group[key].get("weight", 1):
            group[key] = row
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    n = min(200, len(names) // 10)
    train = [row for name in names[n:] for row in groups[name].values()]
    # One reference per question keeps frequently repeated prompts from dominating.
    held = [max(groups[name].values(), key=lambda r: r.get("weight", 1)) for name in names[:n]]
    return train, held


def _torch_model(torch, n_vocab: int, block: int, d: int, n_layer: int, n_head: int, dropout: float,
                 arch: str = "gpt", n_kv_head: int | None = None, rope_theta: float = 10000.0):
    """A PyTorch model that matches TinyTransformer's numpy maths exactly, for either design."""
    if arch == "llama":
        return _torch_llama(torch, n_vocab, block, d, n_layer, n_head, n_kv_head or n_head, dropout, rope_theta)
    nn, F = torch.nn, torch.nn.functional

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.fc, self.fc_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            b, t, _ = x.shape
            q, k, v = self.attn(self.ln1(x)).split(d, dim=2)
            q, k, v = (z.view(b, t, n_head, d // n_head).transpose(1, 2) for z in (q, k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=dropout if self.training else 0.0)
            x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, d)))
            return x + self.drop(self.fc_proj(F.gelu(self.fc(self.ln2(x)), approximate="tanh")))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = nn.Embedding(n_vocab, d), nn.Embedding(block, d)
            self.blocks = nn.ModuleList(Block() for _ in range(n_layer))
            self.ln_f, self.drop = nn.LayerNorm(d), nn.Dropout(dropout)
            for p in self.parameters():
                if p.dim() > 1:
                    nn.init.normal_(p, std=0.02)

        def forward(self, idx):
            x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device)))
            for blk in self.blocks:
                x = blk(x)
            return self.ln_f(x) @ self.tok.weight.T  # the output layer shares the embeddings

    return GPT()


def _torch_llama(torch, n_vocab: int, block: int, d: int, n_layer: int, n_head: int, n_kv: int,
                 dropout: float, rope_theta: float):
    """Llama-style: rotary positions, RMSNorm, SwiGLU, no biases, grouped-query attention."""
    from .transformer import rope_tables
    nn, F = torch.nn, torch.nn.functional
    hd, f, group = d // n_head, ffn_size(d), n_head // n_kv

    def rms(x, g, eps=1e-5):
        x32 = x.float()  # in float32 even when training in float16, like Llama
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).type_as(x) * g

    def rotate(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
            self.wq, self.wk = nn.Linear(d, d, bias=False), nn.Linear(d, n_kv * hd, bias=False)
            self.wv, self.proj = nn.Linear(d, n_kv * hd, bias=False), nn.Linear(d, d, bias=False)
            self.gate, self.up = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
            self.down, self.drop = nn.Linear(f, d, bias=False), nn.Dropout(dropout)

        def forward(self, x, cos, sin):
            b, t, _ = x.shape
            h = rms(x, self.ln1)
            q = rotate(self.wq(h).view(b, t, n_head, hd).transpose(1, 2), cos, sin)
            k = rotate(self.wk(h).view(b, t, n_kv, hd).transpose(1, 2), cos, sin)
            v = self.wv(h).view(b, t, n_kv, hd).transpose(1, 2)
            if group > 1:  # each key/value head serves `group` query heads
                k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=dropout if self.training else 0.0)
            x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, d)))
            h = rms(x, self.ln2)
            return x + self.drop(self.down(F.silu(self.gate(h)) * self.up(h)))

    class Llama(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(n_vocab, d)
            self.blocks = nn.ModuleList(Block() for _ in range(n_layer))
            self.ln_f, self.drop = nn.Parameter(torch.ones(d)), nn.Dropout(dropout)
            cos, sin = rope_tables(hd, block, rope_theta)
            self.register_buffer("cos", torch.tensor(cos), persistent=False)
            self.register_buffer("sin", torch.tensor(sin), persistent=False)
            for p in self.parameters():
                if p.dim() > 1:
                    nn.init.normal_(p, std=0.02)

        def forward(self, idx):
            t = idx.shape[1]
            cos, sin = self.cos[:t], self.sin[:t]
            x = self.drop(self.tok(idx))
            for blk in self.blocks:
                x = blk(x, cos, sin)
            return rms(x, self.ln_f) @ self.tok.weight.T  # the output layer shares the embeddings

    return Llama()


def _weight_names(n_layer: int, arch: str = "gpt") -> list[tuple[str, str, bool]]:
    """(PyTorch name, TinyTransformer name, transposed?) for every weight. Linear layers are stored transposed."""
    if arch == "llama":
        names = [("tok.weight", "tok_emb", False), ("ln_f", "ln_f.g", False)]
        layer = [("ln1", "ln1.g", False), ("wq.weight", "attn.wq", True), ("wk.weight", "attn.wk", True),
                 ("wv.weight", "attn.wv", True), ("proj.weight", "attn.proj.w", True), ("ln2", "ln2.g", False),
                 ("gate.weight", "mlp.gate.w", True), ("up.weight", "mlp.up.w", True),
                 ("down.weight", "mlp.down.w", True)]
    else:
        names = [("tok.weight", "tok_emb", False), ("pos.weight", "pos_emb", False),
                 ("ln_f.weight", "ln_f.g", False), ("ln_f.bias", "ln_f.b", False)]
        layer = [("ln1.weight", "ln1.g", False), ("ln1.bias", "ln1.b", False), ("attn.weight", "attn.w", True),
                 ("attn.bias", "attn.b", False), ("proj.weight", "attn.proj.w", True),
                 ("proj.bias", "attn.proj.b", False), ("ln2.weight", "ln2.g", False), ("ln2.bias", "ln2.b", False),
                 ("fc.weight", "mlp.fc.w", True), ("fc.bias", "mlp.fc.b", False),
                 ("fc_proj.weight", "mlp.proj.w", True), ("fc_proj.bias", "mlp.proj.b", False)]
    for l in range(n_layer):
        names += [(f"blocks.{l}.{a}", f"h{l}.{b}", t) for a, b, t in layer]
    return names


def to_numpy(model, n_layer: int, arch: str = "gpt") -> dict:
    """PyTorch weights -> the names TinyTransformer uses (Linear weights transposed)."""
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    return {ours: sd[theirs].T if t else sd[theirs] for theirs, ours, t in _weight_names(n_layer, arch)}


def from_numpy(torch, model, weights: dict, n_layer: int, arch: str = "gpt") -> None:
    """Load a saved writer back into PyTorch (to keep training it)."""
    sd = {theirs: weights[ours].T if t else weights[ours] for theirs, ours, t in _weight_names(n_layer, arch)}
    model.load_state_dict({k: torch.tensor(np.ascontiguousarray(v)) for k, v in sd.items()})


_WORD = re.compile(r"[A-Za-z]{3,}")
_ONSETS = ["", "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z",
           "br", "cr", "dr", "fl", "gr", "pl", "pr", "st", "str", "tr", "ch", "sh", "th", "wh", "sp",
           "sk", "sl", "sn", "gl", "cl", "bl", "fr"]
_NUCLEI = ["a", "e", "i", "o", "u", "a", "e", "i", "o", "u", "oo", "ea", "ai", "ou", "ie", "au", "ee"]
_CODAS = ["", "", "", "n", "r", "s", "t", "l", "m", "k", "x", "nd", "st", "rt", "ng", "sh", "ck", "se"]


_SIMPLE = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z"]


def fake_word(rng: random.Random) -> str:
    """A pronounceable made-up word, 3-9 letters, of varied shape (moose-like, panda-like...)."""
    for _ in range(20):
        n = rng.choices([1, 2, 3], [3, 6, 2])[0]
        parts = []
        for i in range(n):
            onset = rng.choice(_ONSETS) if i == 0 else rng.choice(_SIMPLE)
            nucleus = rng.choice(_NUCLEI) if (i == 0 or rng.random() < 0.25) else rng.choice("aeiou")
            coda = rng.choice(_CODAS) if i == n - 1 else (rng.choice("nrs") if rng.random() < 0.2 else "")
            parts.append(onset + nucleus + coda)
        word = "".join(parts)
        if 3 <= len(word) <= 9:
            return word
    return rng.choice(_SIMPLE) + rng.choice("aeiou") + rng.choice(_SIMPLE) + rng.choice("aeiou")


def name_stats(texts: list[str]) -> tuple[set[str], list[str]]:
    """(ordinary words, rare words). Ordinary words occur in many different texts; the rest
    are names (moose, Canberra...) that the model must copy from the evidence."""
    spread = Counter(w for t in texts for w in {w.lower() for w in _WORD.findall(t)})
    floor = max(3, 0.02 * len(texts))
    common = {w for w, n in spread.items() if n >= floor}
    rare = sorted(w for w, n in spread.items() if n < floor and len(w) >= 4)
    return common, rare


def swap_names(question: str, evidence: list[str], answer: str, rng: random.Random,
               common: set[str], rare: list[str], most: int = 4, real: float = 0.4):
    """Replace the names the answer copies from the evidence, everywhere and consistently,
    by made-up words (or other real words from the data). Memorising a name then never helps:
    the only way to answer is to read the evidence."""
    text = " ".join(evidence)
    names = sorted({w for w in _WORD.findall(answer) if w.lower() not in common
                    and re.search(r"\b%s\b" % re.escape(w), text)})
    if not names:
        return question, evidence, answer
    rng.shuffle(names)
    used = {w.lower() for w in _WORD.findall(question + " " + text + " " + answer)}
    swap = {}
    for name in names[:most]:
        for _ in range(5):
            new = rng.choice(rare) if rare and rng.random() < real else fake_word(rng)
            if new.lower() not in used:
                break
        used.add(new.lower())
        swap[name.lower()], swap[name.capitalize()] = new.lower(), new.capitalize()
    pattern = re.compile(r"\b(%s)\b" % "|".join(map(re.escape, swap)))
    sub = lambda t: pattern.sub(lambda m: swap[m.group(1)], t)
    return sub(question), [sub(e) for e in evidence], sub(answer)


class Batches:
    """Mixes writing practice (answers only are scored) with language practice.

    Name swapping (see `swap_names`) is applied to most examples so the model learns to
    copy names from the evidence instead of reciting facts it memorised.
    """

    def __init__(self, tokenizer, examples, corpus, block, rng, swap: float = 0.85, copy_names: bool = False):
        self.copy_names = copy_names
        self.tok, self.examples, self.block, self.rng = tokenizer, examples, block, rng
        self.weights = [float(e.get("weight", 1.0)) for e in examples]
        self.corpus, self.swap = corpus, swap
        self.common, self.rare = name_stats(corpus + [e["answer"] for e in examples])
        stream = tokenizer.encode("\n".join(corpus)) if corpus else []
        self.stream = np.array(stream, dtype=np.int64)

    def _swap_names(self, question: str, evidence: list[str], answer: str):
        return swap_names(question, evidence, answer, self.rng, self.common, self.rare)

    def _qa(self):
        ex = self.rng.choices(self.examples, weights=self.weights)[0]
        evidence = list(ex["evidence"])
        if len(evidence) > 1 and self.rng.random() < 0.5:
            self.rng.shuffle(evidence)  # order shouldn't matter
        if self.corpus and self.rng.random() < 0.3:  # an unrelated sentence: learn to ignore it
            evidence.insert(self.rng.randrange(len(evidence) + 1), self.rng.choice(self.corpus))
        question, answer = ex["question"], ex["answer"]
        if evidence and self.rng.random() < self.swap:
            question, evidence, answer = self._swap_names(question, evidence, answer)
        if self.copy_names:
            question, evidence, mapping = label_inputs(question, evidence)
            answer = replace_words(answer, mapping)
        ids, start = self.tok.example(question, evidence, answer, self.block)
        mask = [0] * (start - 1) + [1] * (len(ids) - start)
        return ids, mask

    def _text(self):
        if len(self.stream) <= self.block + 1:
            ids = self.stream.tolist()
        else:
            i = self.rng.randrange(len(self.stream) - self.block - 1)
            ids = self.stream[i:i + self.block + 1].tolist()
        return ids, [1] * (len(ids) - 1)

    def get(self, n: int, lm_mix: float):
        xs, ys, ms = [], [], []
        for _ in range(n):
            use_text = len(self.stream) > 16 and (not self.examples or self.rng.random() < lm_mix)
            ids, mask = self._text() if use_text else self._qa()
            ids = ids[: self.block + 1]
            x, y, m = ids[:-1], ids[1:], mask[: len(ids) - 1]
            pad = self.block - len(x)
            xs.append(x + [PAD] * pad)
            ys.append(y + [PAD] * pad)
            ms.append(m + [0] * pad)
        # Causal attention cannot see trailing padding. Crop it before the expensive layers.
        width = max(i + 1 for mask in ms for i, active in enumerate(mask) if active)
        return (np.array(xs)[:, :width], np.array(ys)[:, :width],
                np.array(ms, dtype=np.float32)[:, :width])


def evaluate(net: TinyTransformer, held_out: list[dict], limit: int = 50,
             common: set[str] | None = None, rare: list[str] | None = None, limit_words: bool = True) -> dict:
    """On questions it never trained on: how often its answers pass the full safety check
    (see `writer.check_draft`) and how often they say exactly what the reference says. Done twice: as written, and with
    every name replaced by one it has never seen, which is the honest test of reading."""
    from .writer import check_draft
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    results = {}
    for label, rng in (("seen", None), ("new", random.Random(7))):
        passed = same = 0
        samples = []
        for ex in held_out[:limit]:
            q, ev, ans = ex["question"], ex["evidence"], ex["answer"]
            if rng is not None:
                q, ev, ans = swap_names(q, ev, ans, rng, common or set(), rare or [], real=0.3)
            draft = net.write(q, ev, max_new=200, limit_words=limit_words)
            ok, _ = check_draft(draft, ev, q, reference=ans)
            passed += ok
            same += norm(draft) == norm(ans)
            samples.append((q, draft, ok))
        n = min(limit, len(held_out))
        results[label] = {"grounded": passed / n if n else None, "same": same / n if n else None,
                          "checked": n, "samples": samples[:4]}
    return results


def pick_device(torch, wanted: str) -> str:
    """'auto' is a CUDA GPU if there is one, else the CPU. 'mps' is the Apple-silicon GPU."""
    cuda = torch.cuda.is_available()
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if wanted == "auto":
        return "cuda" if cuda else "cpu"
    if wanted == "cuda" and not cuda:
        raise SystemExit("No CUDA GPU found here. Use --device cpu (slow), or train on Kaggle's GPU.")
    if wanted == "mps" and not mps:
        raise SystemExit("The Apple GPU (MPS) isn't available: it needs a Mac with Apple silicon and a "
                         "recent PyTorch. Use --device cpu (slow), or train on Kaggle's GPU.")
    return wanted


def main(argv: list[str] | None = None) -> TinyTransformer:
    ap = argparse.ArgumentParser(description="Train the tiny transformer writer.")
    ap.add_argument("--data", required=True, help="folder written by /export")
    ap.add_argument("--out", default="writer.npz")
    ap.add_argument("--size", choices=SIZES, default="base")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="small models learn to copy from the evidence much sooner at 1e-3")
    ap.add_argument("--lm-mix", type=float, default=0.3, help="share of language practice")
    ap.add_argument("--copy-names", action="store_true", help="learn to copy unfamiliar names using temporary labels")
    ap.add_argument("--augment", help="supplemental training JSONL, excluding held-out questions")
    ap.add_argument("--resume", help="a writer .npz to keep training")
    ap.add_argument("--arch", choices=("gpt", "llama"),
                    help="gpt (default): the original design. llama: the design of today's small open models "
                         "(rotary positions, RMSNorm, SwiGLU, grouped-query attention). A resumed writer keeps its own")
    ap.add_argument("--tokens", choices=("bpe", "char"), default="bpe",
                    help="bpe: word pieces like GPT (default); char: one character per token")
    ap.add_argument("--vocab", type=int, default=2048, help="BPE vocabulary size")
    ap.add_argument("--swap", type=float, default=0.85,
                    help="share of examples whose names are swapped for made-up words")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                    help="auto = a CUDA GPU if there is one, else the CPU. On an Apple-silicon Mac, "
                         "'mps' uses the Apple GPU (much faster than the CPU)")
    args = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # an operation the Apple GPU lacks runs on the CPU
    try:
        import torch
    except ImportError:
        raise SystemExit("Training needs PyTorch (Kaggle has it; on a Mac: pip install torch). "
                         "Running the writer only needs numpy.")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(torch, args.device)
    examples, corpus = load_data(args.data)
    train, held_out = split_examples(examples, args.seed)
    if args.augment:
        with open(args.augment, encoding="utf-8") as f:
            extra = [json.loads(line) for line in f if line.strip()]
        supplement(train, examples, extra)
    if not train and not corpus:
        raise SystemExit("No training data found. Run /export first.")

    old = TinyTransformer.load(args.resume) if args.resume else None
    if old:
        tokenizer, cfg = old.tokenizer, dict(old.cfg)
        n_layer, n_head, d, block = cfg["n_layer"], cfg["n_head"], cfg["d_model"], cfg["block_size"]
        if args.arch and args.arch != old.arch:
            raise SystemExit(f"{args.resume} is a {old.arch} writer, so it can't continue as {args.arch}. "
                             "Train a new one (leave out --resume) to change the design.")
    else:
        n_layer, n_head, d, block = SIZES[args.size]
        texts = corpus + [t for e in train for t in [e["question"], e["answer"], *e["evidence"]]]
        tokenizer = (BPETokenizer.build(texts, vocab_size=args.vocab) if args.tokens == "bpe"
                     else CharTokenizer.build(texts))
        cfg = {"n_layer": n_layer, "n_head": n_head, "d_model": d, "block_size": block,
               "vocab_size": len(tokenizer)}
        if args.arch == "llama":
            cfg.update(arch="llama", n_kv_head=KV_HEADS[args.size], ffn=ffn_size(d), rope_theta=10000.0)
    if args.copy_names:
        cfg["copy_names"] = True
    arch = cfg.get("arch", "gpt")

    print(f"Training on {device}: {len(train)} examples (+{len(held_out)} held out), "
          f"{len(corpus)} lines of text, {len(tokenizer)} {tokenizer.kind} tokens.")

    model = _torch_model(torch, len(tokenizer), block, d, n_layer, n_head, dropout=0.1, arch=arch,
                         n_kv_head=cfg.get("n_kv_head"), rope_theta=cfg.get("rope_theta", 10000.0)).to(device)
    if old:
        from_numpy(torch, model, old.w, n_layer, arch)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {model_name(arch, n_params)} ({arch}): {n_layer} layers x {d} dims ({n_params:,} parameters)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batches = Batches(tokenizer, train, corpus, block, rng, swap=args.swap, copy_names=cfg.get("copy_names", False))
    warmup, start, avg = min(200, args.steps // 10), time.time(), None
    report_every, window = max(1, args.steps // 20), []

    model.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / max(1, warmup))
        lr *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y, m = (torch.tensor(a).to(device) for a in batches.get(args.batch, args.lm_mix))
        with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.float().view(-1, logits.shape[-1]), y.view(-1), reduction="none")
            loss = (loss * m.view(-1)).sum() / m.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        window.append(loss.item())
        if step % report_every == 0 or step == args.steps:
            avg, window = sum(window) / len(window), []
            print(f"step {step}/{args.steps}  loss {avg:.3f}  ({time.time() - start:.0f}s)", flush=True)

    model.eval()
    weights = to_numpy(model, n_layer, arch)
    meta = dict(old.meta) if old else {}
    meta.update({"trained_steps": meta.get("trained_steps", 0) + args.steps,
                 "examples": len(train), "final_loss": round(avg or 0.0, 4),
                 "trained_on": time.strftime("%Y-%m-%d")})
    net = TinyTransformer(cfg, weights, tokenizer, meta)

    # The numpy copy must think exactly like the PyTorch model it came from.
    probe = (tokenizer.prompt("check", ["The numpy copy matches."], block // 2) + [END])[:block]
    with torch.no_grad():
        ref = model.float()(torch.tensor([probe]).to(device))[0].cpu().numpy()
    diff = float(np.abs(ref - net.forward(probe)).max())
    print(f"numpy/PyTorch agreement: max difference {diff:.2e}")
    if diff > 1e-2:
        raise SystemExit("The numpy copy doesn't match the trained model; not saving it.")

    if held_out:
        common, rare = name_stats(corpus + [e["answer"] for e in train])
        report = evaluate(net, held_out, common=common, rare=rare)
        seen, new = report["seen"], report["new"]
        net.meta.update({"grounded_rate": seen["grounded"], "same_rate": seen["same"],
                         "new_names_grounded": new["grounded"], "new_names_same": new["same"]})
        print(f"Held-out questions ({seen['checked']}): {seen['grounded']:.0%} passed draft checks, "
              f"{seen['same']:.0%} matched the reference answer.")
        print(f"With name substitution enabled: {new['grounded']:.0%} passed draft checks, "
              f"{new['same']:.0%} matched the reference.")
        for q, draft, ok in new["samples"]:
            print(f"  Q: {q}\n  A: {draft}  [{'grounded' if ok else 'NOT grounded'}]")
    net.save(args.out)
    print(f"Saved {net.name} to {args.out}. Load it with: /writer load {os.path.basename(args.out)}")
    return net


if __name__ == "__main__":
    main()
