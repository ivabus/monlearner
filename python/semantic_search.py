"""Zero-shot search in the SigLIP 2 Large image embedding space.

The optional local bundle contains tokenizer.json and model.safetensors from
google/siglip2-large-patch16-384. A text-only subset of the same safetensors
file is sufficient. Importing this module never accesses the network.
"""

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F


REPOSITORY = "google/siglip2-large-patch16-384"
REVISION = "1b426889ea62b5a72bf9839009a1b184bfc9c178"
TEXT_DIR = Path(__file__).resolve().parents[1] / ".monlearner" / "siglip2-large-384-text"
TEXT_DIM = 1024
CONTEXT = 64
DEFAULT_TASTE_CONCEPTS = (
    ("warm golden lighting", "cold blue lighting"),
    ("minimalist clean composition", "intricate dense detail"),
    ("soft painterly watercolor", "sharp digital cel shading"),
    ("muted pastel colors", "bold saturated colors"),
    ("dramatic high contrast", "soft even lighting"),
    ("close-up portrait", "wide panoramic scene"),
    ("symmetrical composition", "dynamic diagonal composition"),
    ("quiet still scene", "energetic motion"),
    ("natural landscape", "urban architecture"),
    ("realistic photograph", "stylized illustration"),
)


class SemanticSearchUnavailable(RuntimeError):
    """The matching SigLIP 2 text tower or tokenizer could not be loaded."""


def _bpe_tokenizer(model, added_tokens=()):
    """Gemma BPE from the published SigLIP 2 tokenizer.json, including byte fallback."""
    if model["type"] != "BPE":
        raise ValueError("Expected the SigLIP 2 BPE vocabulary.")
    vocab = model["vocab"]
    ranks = {tuple(pair.split(" ") if isinstance(pair, str) else pair): rank
             for rank, pair in enumerate(model["merges"])}
    added = {token["content"]: token["id"] for token in added_tokens if token["content"]}
    # Match the longest literal first, before space replacement or BPE merges.
    literals = sorted(added, key=len, reverse=True)
    pattern = re.compile("(" + "|".join(map(re.escape, literals)) + ")") if added else None
    max_chars = CONTEXT * max(max(map(len, vocab)), len(literals[0]) if literals else 0)

    def bpe(text):
        pieces = []
        for char in text.replace(" ", "▁"):
            if char in vocab:
                pieces.append(char)
            else:
                pieces.extend(f"<0x{byte:02X}>" for byte in char.encode("utf-8"))
        while len(pieces) > 1:
            rank, index = min((ranks.get(pair, math.inf), i)
                              for i, pair in enumerate(zip(pieces, pieces[1:])))
            if rank == math.inf:
                break
            pieces[index:index + 2] = [pieces[index] + pieces[index + 1]]
        return [vocab[token] for token in pieces[:CONTEXT - 1]]

    def tokenize(text):
        text = text[:max_chars]
        ids = []
        for part in pattern.split(text) if pattern else (text,):
            if part in added:
                ids.append(added[part])
            elif part:
                ids.extend(bpe(part))
            if len(ids) >= CONTEXT - 1:
                break
        ids = ids[:CONTEXT - 1] + [vocab["<eos>"]]
        return ids + [vocab["<pad>"]] * (CONTEXT - len(ids))

    return lambda texts: torch.tensor([tokenize(text) for text in texts], dtype=torch.long)


def _tokenizer(path):
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        config = json.loads(path.read_text(encoding="utf-8"))
        return _bpe_tokenizer(config["model"], config.get("added_tokens", ()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path), pad_token="<pad>", eos_token="<eos>")
    return lambda texts: tokenizer(texts, padding="max_length", max_length=CONTEXT, truncation=True,
                                   return_tensors="pt")["input_ids"]


def _text_forward(ids, weights, *, layers=24, heads=16):
    """SigLIP Large pre-norm transformer. All 64 positions attend bidirectionally."""
    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def norm(x, key):
        return F.layer_norm(x, (x.shape[-1],), weights[key + ".weight"], weights[key + ".bias"], 1e-6)

    x = F.embedding(ids, weights["embeddings.token_embedding.weight"]) + weights["embeddings.position_embedding.weight"]
    batch, length, width = x.shape
    for i in range(layers):
        prefix = f"encoder.layers.{i}."
        h = norm(x, prefix + "layer_norm1")
        q, k, v = (linear(h, prefix + "self_attn." + name + "_proj")
                   .view(batch, length, heads, width // heads).transpose(1, 2) for name in "qkv")
        attention = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + linear(attention, prefix + "self_attn.out_proj")
        h = linear(norm(x, prefix + "layer_norm2"), prefix + "mlp.fc1")
        x = x + linear(F.gelu(h, approximate="tanh"), prefix + "mlp.fc2")
    # SigLIP pools the final padded position, even for short prompts.
    return linear(norm(x[:, -1], "final_layer_norm"), "head")


@lru_cache(maxsize=1)
def _load_encoder(local_files_only):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    def resolve(name):
        path = TEXT_DIR / name
        if path.is_file():
            return path
        return Path(hf_hub_download(REPOSITORY, name, revision=REVISION, token=False,
                                    local_files_only=local_files_only))

    tokenizer_path = resolve("tokenizer.json")
    weights_path = resolve("model.safetensors")
    # Map only the text tower. Loading the vision tower would duplicate the image encoder.
    with safe_open(weights_path, framework="pt", device="cpu") as archive:
        weights = {key.removeprefix("text_model."): archive.get_tensor(key) for key in archive.keys()
                   if key.startswith(("text_model.", "embeddings.", "encoder.", "final_layer_norm.", "head."))}
    if weights["embeddings.position_embedding.weight"].shape != (CONTEXT, TEXT_DIM):
        raise ValueError("Expected SigLIP 2 Large text weights.")
    return _tokenizer(tokenizer_path), weights


@torch.inference_mode()
def encode_texts(texts: list[str], *, local_files_only: bool = False):
    """Return CPU float32 unit vectors, one per prompt in input order."""
    if not texts:
        return torch.empty(0, TEXT_DIM)
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected non-empty text prompts.")
        text.encode("utf-8")  # JSON can contain unpaired surrogates.
    encoder = None
    try:
        encoder = _load_encoder(local_files_only)
        tokenize, weights = encoder
        batches = []
        for start in range(0, len(texts), 16):
            ids = tokenize([text.strip().lower() for text in texts[start:start + 16]])
            vectors = _text_forward(ids, weights).float()
            lengths = vectors.norm(dim=1)
            if vectors.shape != (len(ids), TEXT_DIM) or not (torch.isfinite(lengths) & (lengths > 0)).all():
                raise ValueError("Invalid SigLIP 2 text embeddings.")
            batches.append(vectors / lengths[:, None])
    except Exception as error:
        # A partial archive can pass the shape check and fail only during forward.
        if encoder is not None:
            _load_encoder.cache_clear()
        # Hub, safetensors and optional tokenizer backends use different exception hierarchies.
        raise SemanticSearchUnavailable(
            f"SigLIP 2 text encoder unavailable. Cache tokenizer.json and model.safetensors from "
            f"{REPOSITORY} in {TEXT_DIR} or the Hugging Face cache. {error}"
        ) from error
    return torch.cat(batches)


def _rows(md5s, matrix):
    keys = list(md5s)
    rows = torch.as_tensor(matrix, dtype=torch.float32, device="cpu")
    if rows.ndim != 2 or len(rows) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("Expected one matrix row per unique MD5.")
    norms = rows.norm(dim=1)
    valid = torch.isfinite(norms) & (norms > 0)
    if not valid.all():
        keys = [keys[i] for i in valid.nonzero().flatten().tolist()]
        rows, norms = rows[valid], norms[valid]
    return keys, rows / norms[:, None]


def _vector(vector, width):
    vector = torch.as_tensor(vector, dtype=torch.float32, device="cpu")
    if vector.shape != (width,):
        raise ValueError("Query and image dimensions must agree.")
    length = vector.norm()
    if not torch.isfinite(length) or length == 0:
        raise ValueError("Expected a finite non-zero query direction.")
    return vector


def _ranks(values):
    """Zero-based ascending midranks, with a common rank for tied values."""
    ordered, order = values.sort()
    counts = torch.unique_consecutive(ordered, return_counts=True)[1]
    ranks = counts.cumsum(0) - (counts.double() + 1) / 2
    return torch.empty_like(values, dtype=torch.float64).scatter_(0, order, ranks.repeat_interleave(counts))


@torch.inference_mode()
def rank_vectors(query_vec, md5s, matrix, *, top_k=100, negative_vec=None, negative_weight=0.5):
    """Return all valid cosine scores and top hits with full-population percentiles in [0, 1]."""
    keys, rows = _rows(md5s, matrix)
    width = rows.shape[1]
    query = _vector(query_vec, width)
    if not math.isfinite(negative_weight) or negative_weight < 0:
        raise ValueError("negative_weight must be finite and non-negative.")
    if negative_vec is not None and negative_weight:
        query = _vector(query - negative_weight * _vector(negative_vec, width), width)
    query = query / query.norm()
    values = (rows @ query).clamp(-1, 1)
    scores = dict(zip(keys, values.tolist(), strict=True))
    percentiles = _ranks(values) / (len(keys) - 1) if len(keys) > 1 else torch.ones_like(values)
    order = values.argsort(descending=True, stable=True)[:max(0, top_k)]
    ranked = [{"md5": keys[i], "score": scores[keys[i]], "percentile": float(percentiles[i])}
              for i in order.tolist()]
    return {"scores": scores, "ranked": ranked, "coverage": len(keys)}


@torch.inference_mode()
def probe_taste_vocabulary(concept_vectors, md5s, matrix, targets_by_md5):
    """Correlate paired prompt directions with finite personal scores on matching images.

    concept_vectors maps (positive, negative) labels to (positive, negative) vectors.
    """
    keys, rows = _rows(md5s, matrix)
    indices = [i for i, key in enumerate(keys) if targets_by_md5.get(key) is not None
               and math.isfinite(targets_by_md5[key])]
    keys = [keys[i] for i in indices]
    rows = rows[indices]
    target = _ranks(torch.tensor([targets_by_md5[key] for key in keys], dtype=torch.float64))
    target -= target.mean()
    concepts = []
    for (positive, negative), (pos, neg) in concept_vectors.items():
        pos, neg = (_vector(vector, rows.shape[1]) for vector in (pos, neg))
        direction = pos / pos.norm() - neg / neg.norm()
        values = rows @ direction
        ranks = _ranks(values)
        ranks -= ranks.mean()
        scale = ranks.norm() * target.norm()
        rho = float(ranks.dot(target) / scale) if scale else None
        order = values.argsort(descending=True, stable=True).tolist()
        concepts.append({
            "positive": positive, "negative": negative, "spearman": rho, "coverage": len(keys),
            "top_md5s": [keys[i] for i in order[:5]],
            "bottom_md5s": [keys[i] for i in order[::-1][:5]],
        })
    return concepts
