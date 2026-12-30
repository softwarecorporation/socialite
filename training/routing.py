"""Test whether the reply retrieves useful values from earlier turns in the examples prompt."""

import hashlib
import json

import numpy as np

from socialite.assets import CACHE
from socialite.context import REVISIONS, probabilities, render
from training.data import groups, load
from training.readings import SPLITS

OUT = CACHE / "matched" / "routing"
CONDITIONS = ("direct", "rotated", "routed")
GRID = "contrast/call_grid_dev"


def positions(tokenizer, text, previous):
    prompt = render(text, previous, "examples")
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens.ids) > 512:
        raise ValueError("The examples prompt exceeds 512 tokens")
    turns = previous.split(" | ")
    if not turns or len(turns) % 2 or any(not t.startswith("AB"[i % 2] + ": ") for i, t in enumerate(turns)):
        raise ValueError("Expected complete A and B turns")

    def span(start, width):
        result = [i for i, (a, b) in enumerate(tokens.offsets) if a < start + width and start < b]
        if not result:
            raise ValueError("No tokens for spoken text")
        return result

    dialogue = "\n".join([*turns, "A: " + text])
    opening = prompt.index("\n\n" + dialogue + "\n\n") + 2
    question = opening + len(dialogue) + 2
    if not prompt.startswith(f"Compare “{text}”", question):
        raise ValueError("The closing question changed")
    target = span(question + len("Compare “"), len(text))
    history = []
    for turn in turns:
        history.append(span(opening + 3, len(turn) - 3))
        opening += len(turn) + 1
    return tokens.ids, target, history


def pool(queries, keys, values, lengths, *, intervene=False):
    """Return centered turn summaries. Each key head supplies four consecutive query heads."""
    n, heads, width = keys.shape
    if n != sum(lengths) or values.shape != keys.shape or queries.shape[1:] != (heads * 4, width):
        raise ValueError("Mismatched dialogue projections")
    lengths = np.asarray(lengths, dtype=np.float64)
    starts = np.cumsum(lengths.astype(int)) - lengths.astype(int)
    q = queries.reshape(len(queries), heads, 4, width)
    logits = np.einsum("qhkd,thd->qhkt", q, keys, dtype=np.float64) / np.sqrt(width)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    turns = np.add.reduceat(weights, starts, axis=-1) / lengths
    centered = (turns / turns.sum(axis=-1, keepdims=True)).mean(axis=0) - 1 / len(lengths)
    events = np.add.reduceat(values, starts, axis=0, dtype=np.float64) / lengths[:, None, None]

    def summary(v):
        return np.einsum("hkt,thd->hkd", centered, v).ravel().astype(np.float32)

    result = {"routed": summary(events), "rotated": summary(np.roll(events, 2, axis=0))}
    if intervene:
        if len(events) != 12:
            raise ValueError("The position test uses twelve-turn calls")
        for name, i in (("changed", 6), ("unchanged", 8)):
            other = events.copy()
            other[i:i + 4] = np.roll(events[i:i + 4], 2, axis=0)
            result[name] = summary(other)
    return result


def projections(encoder, ids, target, history):
    import mlx.core as mx

    x = encoder.text.embed_tokens(mx.array([ids]))
    for block in encoder.text.layers[:23]:
        x = block(x, mask=None if block.is_linear else "causal")
    layer = encoder.text.layers[23]
    a = layer.self_attn
    if (a.num_attention_heads, a.num_key_value_heads, a.head_dim) != (16, 4, 256):
        raise ValueError("Expected the 9B decoder's attention layout at block 24")
    x = layer.input_layernorm(x)
    # Qwen interleaves the query and gate *within each head*. Rotate before selecting positions.
    q = a.q_proj(x).reshape(1, len(ids), 16, 512)[..., :256]
    q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    k = a.k_proj(x).reshape(1, len(ids), 4, 256)
    k = a.rope(a.k_norm(k).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    v = a.v_proj(x).reshape(1, len(ids), 4, 256)
    words = mx.array([i for indices in history for i in indices])
    selected = [m[0, idx].astype(mx.float32) for m, idx in ((q, mx.array(target)), (k, words), (v, words))]
    mx.eval(*selected)
    return tuple(map(np.asarray, selected))


def check_grid(rows):
    grid = groups(rows)
    if len(grid) != 40:
        raise ValueError("Expected forty development scenarios")
    for unit in grid:
        a, b, c, d = (rows[i] for i in unit)
        first, second = (row.previous.split(" | ") for row in (a, b))
        changes = [i for i, (s, t) in enumerate(zip(first, second, strict=True)) if s != t]
        if changes != list(range(8)) or a.previous != c.previous or b.previous != d.previous:
            raise ValueError("Only the first eight turns should differ")


def states(encoder=None):
    OUT.mkdir(parents=True, exist_ok=True)
    result = {k: [] for k in ("routed", "rotated", "changed", "unchanged")}
    for split in SPLITS:
        rows = load(split)
        if split == GRID:
            check_grid(rows)
        fields = tuple(result) if split == GRID else ("routed", "rotated")
        for start in range(0, len(rows), 64):
            part = rows[start:start + 64]
            prompts = [render(r.text, r.previous, "examples") for r in part]
            key = json.dumps([REVISIONS["9B"], "routed-24", split, start, prompts], ensure_ascii=False)
            signature = hashlib.sha256(key.encode()).hexdigest()
            path = OUT / f"{split.replace('/', '-')}-{start}.npz"
            if encoder and not path.exists():
                batch = []
                for row in part:
                    ids, target, history = positions(encoder.tokenizer, row.text, row.previous)
                    q, k, v = projections(encoder, ids, target, history)
                    batch.append(pool(q, k, v, list(map(len, history)), intervene=split == GRID))
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, signature=signature, **{field: np.stack([b[field] for b in batch]) for field in fields})
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["signature"]) != signature:
                    raise ValueError(f"Stale states: {path}")
                for field in fields:
                    values = saved[field]
                    if values.shape != (len(part), 4096) or values.dtype != np.float32 or not np.isfinite(values).all():
                        raise ValueError(f"Invalid projections: {path}")
                    result[field].append(values)
            if encoder:
                print(split, start + len(part), "of", len(rows), flush=True)
    return {key: np.concatenate(blocks) for key, blocks in result.items()}


def contrast(scores, rows):
    if scores.shape != (len(rows), 2) or not (scores > 0).all():
        raise ValueError("Expected two positive probabilities for each intervention")
    sign = np.array([-1 if r.intent == "literal" else 1 for r in rows])
    odds = np.log(scores[:, 1]) - np.log(scores[:, 0])
    return (odds * sign).reshape(-1, 4).sum(1) / 2


def intervene(predictions, seed, params, states, dev, validation):
    rows = load(GRID)
    if validation[-len(rows):] != rows:
        raise ValueError("Interventions must match the development swaps")
    for kind in ("changed", "unchanged"):
        features = np.column_stack((dev[-len(rows):].numpy(), states[kind]))
        predictions[f"routed-{seed}-{kind}"] = probabilities(features, params, "call")


def interventions(predictions, trials, checks):
    _, rotated, actual = trials
    rows = load(GRID)
    fits, effects = [], []
    for run in actual["fits"]:
        key = f"routed-{run['seed']}-"
        original = contrast(predictions[key + "dev"][-len(rows):], rows)
        changed = contrast(predictions[key + "changed"], rows)
        unchanged = contrast(predictions[key + "unchanged"], rows)
        fits.append(dict(seed=run["seed"], original=float(original.mean()), changed=float(changed.mean()),
                         unchanged=float(unchanged.mean())))
        # The original margin cancels when we compare the two reductions.
        effects.append(unchanged - changed)
    groups = int((np.mean(effects, axis=0) > 0).sum())
    seeds = int((np.mean(effects, axis=1) > 0).sum())

    def solved(condition):
        return sum(f["pairs"] + f["swaps"] for f in condition["fits"])

    checks.update(rotated_score=actual["mean"] > rotated["mean"], rotated_history=solved(actual) >= solved(rotated),
                  turn_groups=groups > 20, turn_seeds=seeds >= 2)
    return dict(fits=fits, groups=groups, seeds=seeds)
