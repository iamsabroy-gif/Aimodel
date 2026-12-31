"""A tiny GPT-style transformer that runs with numpy only.

It is trained on Kaggle with PyTorch (see `train_writer.py`); the weights are
saved to an .npz file, and this module runs them on any device that has numpy
(a phone included). Nothing is sent anywhere.

How it works (a decoder-only transformer, like GPT and Llama, just very small):

1. Each character becomes a vector (token embedding) plus a vector for its
   position in the text (position embedding).
2. Each layer lets every character *attend* to the characters before it
   (multi-head causal self-attention), then passes the result through a small
   feed-forward network. Layer norms and residual connections keep it stable.
3. The last layer's output is turned into a score for every possible next
   character; the model writes by repeatedly picking the most likely one.

There are two designs ("arch" in the saved config):

* gpt    (the original, and what older writer.npz files use): learned position vectors, LayerNorm, a GELU
         feed-forward network, and every attention head with its own keys and values.
* llama  (what today's small open models such as SmolLM2 and Qwen3 use): rotary positions (RoPE) instead of a
         position table, RMSNorm, a gated SwiGLU feed-forward network, no biases, and grouped-query attention,
         where several heads share one set of keys and values so the cache kept while writing is smaller.

The text it sees is:  <q> question <e> evidence <a> answer <end>
so it learns to write an answer from the evidence it is given. Text is split
into tokens with byte-pair encoding (BPE), like GPT, or character by character.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter

import numpy as np

from .copy_names import label_inputs, replace_words

SPECIALS = ["<pad>", "<q>", "<e>", "<a>", "<end>", "<unk>"]
# Every printable ASCII character (and newline) is always known, seen in training or not.
BASE_CHARS = [chr(c) for c in range(32, 127)] + ["\n"]
PAD, Q, E, A, END, UNK = range(len(SPECIALS))


def _base_chars(texts, max_chars: int) -> list[str]:
    """Printable ASCII plus the most common other characters in the texts (é, ₹, ...)."""
    counts = Counter(c for t in texts for c in t if c not in BASE_CHARS)
    extra = [c for c, _ in counts.most_common(max(0, max_chars - len(BASE_CHARS)))]
    return sorted(set(BASE_CHARS) | set(extra))


class _Tokenizer:
    """Shared prompt layout for both tokenizers."""

    kind = "?"

    def prompt(self, question: str, evidence: list[str], budget: int) -> list[int]:
        """<q> question <e> evidence <a>, cut to fit in `budget` tokens."""
        q = self.encode(question)[: max(0, min(200, budget // 2))]
        room = max(0, budget - len(q) - 3)
        ev = self.encode("\n".join(evidence))[:room]
        return [Q] + q + [E] + ev + [A]

    def example(self, question: str, evidence: list[str], answer: str,
                block: int) -> tuple[list[int], int]:
        """A training sequence and the index where the answer starts."""
        ans = self.encode(answer)[:block // 2] + [END]
        ids = self.prompt(question, evidence, block + 1 - len(ans))
        return ids + ans, len(ids)


class CharTokenizer(_Tokenizer):
    """Turns text into numbers one character at a time."""

    kind = "char"

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i + len(SPECIALS) for i, c in enumerate(self.chars)}

    @classmethod
    def build(cls, texts, max_chars: int = 300) -> "CharTokenizer":
        return cls(_base_chars(texts, max_chars))

    def __len__(self) -> int:
        return len(SPECIALS) + len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, UNK) for c in text]

    def decode(self, ids) -> str:
        n = len(SPECIALS)
        return "".join(self.chars[i - n] for i in ids if i >= n)

    def to_json(self) -> dict:
        return {"kind": self.kind, "chars": self.chars}


_CHUNK = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")


class BPETokenizer(_Tokenizer):
    """Byte-pair encoding, like GPT: frequent chunks ("the", " mammal") become one token.

    It starts from single characters and repeatedly merges the most common
    neighbouring pair into a new token. Text gets about 4x shorter, so the
    model trains and writes faster and copies whole words more easily.
    """

    kind = "bpe"

    def __init__(self, chars: list[str], merges: list[tuple[str, str]]):
        self.chars = list(chars)
        self.merges = [tuple(m) for m in merges]
        self.tokens = self.chars + [a + b for a, b in self.merges]
        self.stoi = {t: i + len(SPECIALS) for i, t in enumerate(self.tokens)}
        self.ranks = {m: r for r, m in enumerate(self.merges)}
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def build(cls, texts, vocab_size: int = 1024, max_chars: int = 300) -> "BPETokenizer":
        chars = _base_chars(texts, max_chars)
        words = Counter(w for t in texts for w in _CHUNK.findall(t))
        splits = {w: [c for c in w] for w in words}
        merges = []
        while len(SPECIALS) + len(chars) + len(merges) < vocab_size:
            pairs = Counter()
            for w, parts in splits.items():
                for a, b in zip(parts, parts[1:]):
                    pairs[a, b] += words[w]
            if not pairs:
                break
            (a, b), n = pairs.most_common(1)[0]
            if n < 2:
                break
            merges.append((a, b))
            for w, parts in splits.items():
                i, out = 0, []
                while i < len(parts):
                    if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(parts[i])
                        i += 1
                splits[w] = out
        return cls(chars, merges)

    def __len__(self) -> int:
        return len(SPECIALS) + len(self.tokens)

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk not in self._cache:
            parts = list(chunk)
            while len(parts) > 1:
                pair = min(zip(parts, parts[1:]), key=lambda p: self.ranks.get(p, 1 << 30))
                if pair not in self.ranks:
                    break
                i, out = 0, []
                while i < len(parts):
                    if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
                        out.append(parts[i] + parts[i + 1])
                        i += 2
                    else:
                        out.append(parts[i])
                        i += 1
                parts = out
            if len(self._cache) > 50000:
                self._cache.clear()
            self._cache[chunk] = [self.stoi.get(p, UNK) for p in parts]
        return self._cache[chunk]

    def encode(self, text: str) -> list[int]:
        return [i for chunk in _CHUNK.findall(text) for i in self._encode_chunk(chunk)]

    def decode(self, ids) -> str:
        n = len(SPECIALS)
        return "".join(self.tokens[i - n] for i in ids if i >= n)

    def to_json(self) -> dict:
        return {"kind": self.kind, "chars": self.chars, "merges": self.merges}


def tokenizer_from_json(data) -> _Tokenizer:
    if isinstance(data, list):  # writers saved before BPE: a plain character list
        return CharTokenizer(data)
    if data.get("kind") == "bpe":
        return BPETokenizer(data["chars"], data["merges"])
    return CharTokenizer(data["chars"])


def _layer_norm(x, g, b, eps: float = 1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def _rms_norm(x, g, eps: float = 1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g


def _silu(x):
    return x * 0.5 * (1.0 + np.tanh(0.5 * x))  # x * sigmoid(x), without overflow for large |x|


def ffn_size(d: int) -> int:
    """SwiGLU hidden size: 8/3 of the width (as many weights as GPT's 4x layer), rounded up to a multiple of 32."""
    return -(-(8 * d // 3) // 32) * 32


def rope_tables(head_dim: int, length: int, theta: float = 10000.0):
    """cos and sin for rotary positions, shape (length, head_dim), in the "rotate half" layout Llama uses."""
    inv = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    angles = np.arange(length, dtype=np.float64)[:, None] * inv[None, :]
    angles = np.concatenate([angles, angles], axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _rotate(x, cos, sin):
    """Turn each pair of numbers in a query or key by an angle that depends on its position."""
    half = x.shape[-1] // 2
    return x * cos + np.concatenate([-x[..., half:], x[..., :half]], axis=-1) * sin


NAME = "Opachi"
GENERATIONS = {"gpt": 1, "llama": 2}  # a new design is a new generation


def size_label(n_params: int) -> str:
    """How model sizes are usually written: 229,696 -> 0.2M, 2,755,008 -> 3M, 135 million -> 135M, 1.2 billion -> 1.2B."""
    if n_params >= 999_500_000:
        v = n_params / 1e9
        return (f"{v:.1f}".rstrip("0").rstrip(".") if v < 10 else f"{v:.0f}") + "B"
    v = n_params / 1e6
    return (f"{v:.1f}" if v < 0.95 else f"{v:.0f}") + "M"


def model_name(arch: str, n_params: int) -> str:
    """Name-generation-size, the way models are named (like SmolLM2-135M): Opachi-2-3M."""
    return f"{NAME}-{GENERATIONS.get(arch, 0)}-{size_label(n_params)}"


def _softmax(x, axis: int = -1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class TinyTransformer:
    """Runs a trained writer. `weights` uses the names written by train_writer.py."""

    def __init__(self, config: dict, weights: dict, tokenizer: _Tokenizer, meta: dict | None = None):
        self.cfg = config
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.tokenizer = tokenizer
        self.meta = meta or {}
        self.arch = config.get("arch", "gpt")
        if self.arch not in ("gpt", "llama"):
            raise ValueError(f"unknown writer design {self.arch!r}: this copy of Opachi may be too old for it")
        self.n_layer, self.n_head = config["n_layer"], config["n_head"]
        self.d = config["d_model"]
        self.block = config["block_size"]
        self.hd = self.d // self.n_head
        # np.sqrt(int) yields float64, which would promote all following layers.
        self.attention_scale = np.float32(self.hd ** -0.5)
        self.n_kv = config.get("n_kv_head", self.n_head)  # heads that have their own keys and values
        if self.n_head % self.n_kv:
            raise ValueError("n_head must be a multiple of n_kv_head")
        if self.arch == "llama":
            self.cos, self.sin = rope_tables(self.hd, self.block, config.get("rope_theta", 10000.0))

    @property
    def n_params(self) -> int:
        return int(sum(v.size for k, v in self.w.items()))

    @property
    def name(self) -> str:
        """Worked out from what it is, so it changes as the writer grows: Opachi-1-3M, Opachi-2-3M..."""
        return model_name(self.arch, self.n_params)

    # ------------------------------------------------------------- one layer
    def _norm(self, x: np.ndarray, name: str) -> np.ndarray:
        if self.arch == "llama":
            return _rms_norm(x, self.w[name + ".g"])
        return _layer_norm(x, self.w[name + ".g"], self.w[name + ".b"])

    def _qkv(self, l: int, h: np.ndarray, pos: np.ndarray | int):
        """Queries (..., n_head, hd), keys and values (..., n_kv, hd), with rotary positions for llama."""
        lead = h.shape[:-1]
        if self.arch == "gpt":
            qkv = h @ self.w[f"h{l}.attn.w"] + self.w[f"h{l}.attn.b"]
            q, k, v = (z.reshape(lead + (self.n_head, self.hd)) for z in np.split(qkv, 3, axis=-1))
            return q, k, v
        q = (h @ self.w[f"h{l}.attn.wq"]).reshape(lead + (self.n_head, self.hd))
        k = (h @ self.w[f"h{l}.attn.wk"]).reshape(lead + (self.n_kv, self.hd))
        v = (h @ self.w[f"h{l}.attn.wv"]).reshape(lead + (self.n_kv, self.hd))
        cos, sin = self.cos[pos], self.sin[pos]
        if np.ndim(pos):  # (T, hd) -> (T, 1, hd), one row per position
            cos, sin = cos[:, None, :], sin[:, None, :]
        return _rotate(q, cos, sin), _rotate(k, cos, sin), v

    def _proj(self, l: int, y: np.ndarray) -> np.ndarray:
        out = y @ self.w[f"h{l}.attn.proj.w"]
        return out if self.arch == "llama" else out + self.w[f"h{l}.attn.proj.b"]

    def _mlp(self, l: int, x: np.ndarray) -> np.ndarray:
        h = self._norm(x, f"h{l}.ln2")
        if self.arch == "llama":
            h = _silu(h @ self.w[f"h{l}.mlp.gate.w"]) * (h @ self.w[f"h{l}.mlp.up.w"])
            return x + h @ self.w[f"h{l}.mlp.down.w"]
        h = _gelu(h @ self.w[f"h{l}.mlp.fc.w"] + self.w[f"h{l}.mlp.fc.b"])
        return x + h @ self.w[f"h{l}.mlp.proj.w"] + self.w[f"h{l}.mlp.proj.b"]

    def _embed(self, ids, positions) -> np.ndarray:
        x = self.w["tok_emb"][ids]
        return x if self.arch == "llama" else x + self.w["pos_emb"][positions]

    def _logits(self, x: np.ndarray) -> np.ndarray:
        return self._norm(x, "ln_f") @ self.w["tok_emb"].T

    # --------------------------------------------------- whole text at once
    def forward(self, ids: list[int], cache: list | None = None, *, last_only: bool = False) -> np.ndarray:
        """Next-token scores at every position (T, vocab). Fills `cache` if given."""
        ids = list(ids)[: self.block]
        t = len(ids)
        pos = np.arange(t)
        x = self._embed(ids, pos)
        mask = np.triu(np.full((t, t), -np.inf, dtype=np.float32), k=1)
        group = self.n_head // self.n_kv
        for l in range(self.n_layer):
            h = self._norm(x, f"h{l}.ln1")
            q, k, v = (z.transpose(1, 0, 2) for z in self._qkv(l, h, pos))  # (heads, T, hd)
            kk, vv = (np.repeat(z, group, axis=0) for z in (k, v)) if group > 1 else (k, v)
            att = q @ kk.transpose(0, 2, 1) * self.attention_scale + mask
            y = (_softmax(att) @ vv).transpose(1, 0, 2).reshape(t, self.d)
            x = x + self._proj(l, y)
            x = self._mlp(l, x)
            if cache is not None:  # keys/values kept for writing the next tokens
                kc = np.zeros((self.n_kv, self.block, self.hd), np.float32)
                vc = np.zeros_like(kc)
                kc[:, :t], vc[:, :t] = k, v
                cache.append([kc, vc])
        return self._logits(x[-1:] if last_only else x)

    # ------------------------------------------------ one new token
    def _step(self, token: int, pos: int, cache: list) -> np.ndarray:
        """Scores for the next token, reusing the keys/values already computed."""
        x = self._embed(token, pos)
        group = self.n_head // self.n_kv
        for l in range(self.n_layer):
            h = self._norm(x, f"h{l}.ln1")
            q, k, v = self._qkv(l, h, pos)                  # q (n_head, hd); k, v (n_kv, hd)
            kc, vc = cache[l]
            kc[:, pos], vc[:, pos] = k, v
            q = q.reshape(self.n_kv, group, self.hd)          # the heads that share each key/value head
            att = _softmax(np.einsum("kgd,ktd->kgt", q, kc[:, : pos + 1]) * self.attention_scale)
            y = np.einsum("kgt,ktd->kgd", att, vc[:, : pos + 1]).reshape(self.d)
            x = x + self._proj(l, y)
            x = self._mlp(l, x)
        return self._logits(x)

    def generate(self, prompt: list[int], max_new: int = 300, temperature: float = 0.0,
                 rng: np.random.Generator | None = None, guard=None) -> list[int]:
        """Write tokens after `prompt` until <end> (greedy unless temperature > 0).

        With a `guard` (see writer.WordGuard) only tokens it allows are written: the most likely allowed one
        (or, with a temperature, one drawn from the likely allowed ones). If nothing is allowed, writing stops.
        """
        prompt = list(prompt)[: self.block - 1]
        max_new = min(max_new, self.block - len(prompt))
        cache: list = []
        logits = self.forward(prompt, cache, last_only=True)[-1]
        out: list[int] = []
        text = ""
        for _ in range(max_new):
            logits = logits.copy()
            # UNK decodes to nothing and can otherwise loop until the token budget runs out.
            logits[[PAD, Q, E, A, UNK]] = -np.inf
            token = self._choose(logits, temperature, rng, guard, text)
            if token is None or token == END:
                break
            out.append(token)
            if guard is not None:
                text += self._pieces()[token]
            pos = len(prompt) + len(out) - 1
            if len(out) == max_new or pos >= self.block:
                break
            logits = self._step(token, pos, cache)
        return out

    def _pieces(self) -> list[str]:
        """The text of every token, for the guard (worked out once)."""
        if getattr(self, "_piece_text", None) is None:
            self._piece_text = [self.tokenizer.decode([i]) for i in range(len(self.tokenizer))]
        return self._piece_text

    def _choose(self, logits, temperature, rng, guard, text: str, look: int = 64) -> int | None:
        if guard is None:
            if temperature > 0:
                p = _softmax(logits / temperature)
                return int((rng or np.random.default_rng()).choice(len(p), p=p))
            return int(np.argmax(logits))
        pieces = self._pieces()

        def fine(t: int) -> bool:
            if not np.isfinite(logits[t]):
                return False
            return guard.ok(text, "", ending=True) if t == END else guard.ok(text, pieces[t])
        if temperature <= 0:
            top = int(np.argmax(logits))
            if fine(top):
                return top
            return next((int(t) for t in np.argsort(-logits) if fine(int(t))), None)
        order = np.argsort(-logits)
        good = [int(t) for t in order[:look] if fine(int(t))] or \
            [next((int(t) for t in order[look:] if fine(int(t))), None)]
        if good[0] is None:
            return None
        p = _softmax(logits[good] / temperature)
        return good[int((rng or np.random.default_rng()).choice(len(good), p=p))]

    def write(self, question: str, evidence: list[str], max_new: int = 300, limit_words: bool = True) -> str:
        """An answer to `question` from `evidence`. With `limit_words` (the default) it only uses words the
        draft check allows (see writer.WordGuard); it can still be wrong in other ways, so drafts are checked."""
        max_new = min(max_new, self.block // 2)
        mapping = {}
        if self.cfg.get("copy_names"):
            question, evidence, mapping = label_inputs(question, evidence)
        ids = self.tokenizer.prompt(question, evidence, self.block - max_new)
        guard = None
        if limit_words:
            from .writer import WordGuard
            guard = WordGuard(question, evidence)
        text = self.tokenizer.decode(self.generate(ids, max_new, guard=guard))
        cut = re.search(r"[A-Za-z0-9']+$", text)
        if guard is not None and cut and not guard.ok(text[:cut.start()], cut.group(0), ending=True):
            text = text[:cut.start()]  # it ran out of room in the middle of a word ("ver" of "very")
        return replace_words(text.strip(), {label: word for word, label in mapping.items()})

    # --------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        extra = {"config": json.dumps(self.cfg), "tokenizer": json.dumps(self.tokenizer.to_json()),
                 "meta": json.dumps(self.meta)}
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **self.w, **{f"__{k}__": np.array(v) for k, v in extra.items()})
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "TinyTransformer":
        with np.load(os.path.expanduser(path)) as data:
            config = json.loads(str(data["__config__"]))
            tok = json.loads(str(data["__tokenizer__"] if "__tokenizer__" in data else data["__chars__"]))
            meta = json.loads(str(data["__meta__"])) if "__meta__" in data else {}
            weights = {k: data[k] for k in data.files if not k.startswith("__")}
        return cls(config, weights, tokenizer_from_json(tok), meta)

    @classmethod
    def random(cls, tokenizer: _Tokenizer, n_layer: int = 2, n_head: int = 2,
               d_model: int = 32, block_size: int = 128, seed: int = 0, arch: str = "gpt",
               n_kv_head: int | None = None) -> "TinyTransformer":
        """An untrained model (for tests): same shapes as a trained one."""
        rng = np.random.default_rng(seed)
        d, v = d_model, len(tokenizer)
        r = lambda *s: rng.normal(0, 0.02, s).astype(np.float32)
        ones = lambda n: np.ones(n, np.float32)
        cfg = {"n_layer": n_layer, "n_head": n_head, "d_model": d, "block_size": block_size,
               "vocab_size": v}
        if arch == "llama":
            kv = n_kv_head or n_head
            hd, f = d // n_head, ffn_size(d)
            cfg.update(arch="llama", n_kv_head=kv, ffn=f, rope_theta=10000.0)
            w = {"tok_emb": r(v, d), "ln_f.g": ones(d)}
            for l in range(n_layer):
                w.update({f"h{l}.ln1.g": ones(d), f"h{l}.attn.wq": r(d, d), f"h{l}.attn.wk": r(d, kv * hd),
                          f"h{l}.attn.wv": r(d, kv * hd), f"h{l}.attn.proj.w": r(d, d), f"h{l}.ln2.g": ones(d),
                          f"h{l}.mlp.gate.w": r(d, f), f"h{l}.mlp.up.w": r(d, f), f"h{l}.mlp.down.w": r(f, d)})
            return cls(cfg, w, tokenizer)
        w = {"tok_emb": r(v, d), "pos_emb": r(block_size, d),
             "ln_f.g": ones(d), "ln_f.b": np.zeros(d, np.float32)}
        for l in range(n_layer):
            w.update({f"h{l}.ln1.g": ones(d), f"h{l}.ln1.b": np.zeros(d, np.float32),
                      f"h{l}.attn.w": r(d, 3 * d), f"h{l}.attn.b": r(3 * d),
                      f"h{l}.attn.proj.w": r(d, d), f"h{l}.attn.proj.b": r(d),
                      f"h{l}.ln2.g": ones(d), f"h{l}.ln2.b": np.zeros(d, np.float32),
                      f"h{l}.mlp.fc.w": r(d, 4 * d), f"h{l}.mlp.fc.b": r(4 * d),
                      f"h{l}.mlp.proj.w": r(4 * d, d), f"h{l}.mlp.proj.b": r(d)})
        return cls(cfg, w, tokenizer)
