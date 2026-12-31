"""Test one fixed arithmetic mean of independently trained low-rank products."""

import argparse
from copy import copy
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, REVISIONS
from training import attribution, directness, projection, tune_signals as tune
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, score

PRIMARY = (42, 43, 44)
ROOT = tune.OUTPUT / 'mean-update' / str(PRIMARY[0])
PROJECTIONS = {'q_proj': 8192, 'v_proj': 1024}
SCALE = 8.0


def read(path):
    return json.loads(path.read_bytes())


def previous():
    results = {}
    for seed in PRIMARY:
        folder = directness.ROOT / 'directness' / str(seed)
        record = read(folder / 'dev.json')
        if (record['adapter_sha256'] != verify_log(read(folder / 'training.json'), seed)
                or record['split_sha256'] != digest(projection.DEV)
                or record['evidence_sha256'] != read(folder.parent / 'fit.json')['reader_sha256']
                or record['results'] != score(cases(projection.DEV), record['answers'])):
            raise ValueError('Cannot reproduce the individual development runs')
        results[str(seed)] = record['results']
    return results


def verify_log(record, seed):
    if (record['seed'] != seed or record['recipe'] != 'retain' or record['trainable'] != 139264
            or record['revision'] != REVISIONS['9B'] or record['train_sha256'] != digest(tune.DATA / 'train.tsv')
            or [x['epoch'] for x in record['epochs']] != [1, 2, 3, 4]):
        raise ValueError('Incompatible training checkpoint')
    return record['epochs'][-1]['sha256']


def validate(weights, rank):
    import mlx.core as mx
    shapes = {name + '.lora_a': (4096, rank) for name in PROJECTIONS}
    shapes.update({name + '.lora_b': (rank, size) for name, size in PROJECTIONS.items()})
    if (weights.keys() != shapes.keys() or any(w.dtype != mx.float32 or w.shape != shapes[k]
            or not mx.isfinite(w).all().item() for k, w in weights.items())):
        raise ValueError('Invalid low-rank factors')


def assemble(output):
    import mlx.core as mx
    inputs, parts = [], []
    for seed in PRIMARY:
        folder = tune.OUTPUT / f'retain-{seed}'
        log = read(folder / 'training.json')
        path = verify(folder / '4.safetensors', verify_log(log, seed))
        if log != read(directness.ROOT / f'directness/{seed}/training.json'):
            raise ValueError('Changed initial runs')
        weights = mx.load(str(path))
        validate(weights, 8)
        inputs.append(dict(seed=seed, sha256=digest(path), bytes=path.stat().st_size))
        parts.append(weights)
    if len({item['sha256'] for item in inputs}) != 3:
        raise ValueError('Duplicate checkpoint')
    merged = {}
    for name in PROJECTIONS:
        a, b = name + '.lora_a', name + '.lora_b'
        merged[a] = mx.concatenate([w[a] for w in parts], axis=1)
        merged[b] = mx.concatenate([w[b] for w in parts], axis=0) / len(parts)
    validate(merged, 24)
    output.mkdir(exist_ok=True, parents=True)
    dest = output / 'mean.safetensors'
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / dest.name
        mx.save_safetensors(str(stage), merged)
        reloaded = mx.load(str(stage))
        validate(reloaded, 24)
        for name, factor in merged.items():
            if not mx.array_equal(factor, reloaded[name]).item():
                raise ValueError('The factors did not survive serialization')
        if dest.exists() and digest(dest) != digest(stage):
            raise ValueError('A previous merge had different weights')
        stage.replace(dest)
    report = dict(recipe='retain', epoch=4, rank=24, scale=SCALE, inputs=inputs,
                  parameters=sum(w.size for w in merged.values()), sha256=digest(dest), bytes=dest.stat().st_size,
                  train_sha256=digest(tune.DATA / 'train.tsv'), revision=REVISIONS['9B'])
    return report, reloaded, parts


def delta(x, layer):
    import mlx.core as mx
    # Accumulate only the two low-rank products in double precision, not the frozen decoder.
    with mx.stream(mx.cpu):
        mid = x.astype(mx.float64) @ layer.lora_a.astype(mx.float64)
        return (layer.scale * (mid @ layer.lora_b.astype(mx.float64))).astype(mx.float32)


def verify_products(adapter, parts, scale):
    import mlx.core as mx
    # Dense asymmetric rows and two coordinate vectors exercise distinct parts of both products.
    x = np.random.default_rng(713).normal(size=(7, 4096)).astype(np.float32)
    x[:2] = 0
    x[0, 213], x[1, 3907] = 1, -3
    for name in PROJECTIONS:
        layer = getattr(adapter, name)
        if layer.scale != scale or scale != 8.0:
            raise ValueError('Unexpected adapter scale')
        actual = delta(mx.array(x), layer)
        assert actual.dtype == mx.float32
        expected = np.mean([
            8.0 * np.einsum('ij,jk->ik', np.einsum('ij,jk->ik', x, np.asarray(w[name + '.lora_a']), dtype=np.float64),
                            np.asarray(w[name + '.lora_b']), dtype=np.float64) for w in parts
        ], axis=0)
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=2e-5, atol=2e-6)
        assert np.any(np.abs(expected) > 1e-4)
        print(name, 'independent product maximum absolute error', float(np.max(np.abs(np.asarray(actual) - expected))))


def install_mean(base, report, merged, parts):
    from mlx.utils import tree_flatten
    from mlx import nn
    from socialite.signal_adapter import adapt
    from mlx import core as mx

    class Projection(nn.Module):
        def __call__(self, x):
            return self.linear(x) + delta(x, self).astype(x.dtype)

    if (report['rank'] != 24 or report['scale'] != 8.0 or report['parameters'] != 417792
            or report['epoch'] != 4 or report['recipe'] != 'retain'):
        raise ValueError('Unexpected combined model')
    validate(merged, 24)
    reader = copy(base)
    reader.encoder, adapter = adapt(base.encoder)
    attention = reader.encoder.text.layers[-1].self_attn
    original = base.encoder.text.layers[-1].self_attn
    for name in PROJECTIONS:
        linear = getattr(original, name)
        if getattr(adapter, name).linear is not linear or getattr(adapter, name).scale != report['scale']:
            raise ValueError('Unexpected projection or scale')
        layer = Projection()
        layer.linear = linear
        layer.scale = report['scale']
        layer.lora_a = merged[name + '.lora_a']
        layer.lora_b = merged[name + '.lora_b']
        setattr(attention, name, layer)
        setattr(adapter, name, layer)
    current = dict(tree_flatten(adapter.trainable_parameters()))
    validate(current, 24)
    for key, w in current.items():
        if not mx.array_equal(merged[key], w).item():
            raise ValueError('Installed weights differ from the saved weights')
    for name in PROJECTIONS:
        assert getattr(attention, name) is getattr(adapter, name)
        assert getattr(attention, name).linear is getattr(original, name)
    verify_products(adapter, parts, report['scale'])
    return reader


def summarize(dev, control):
    prior = previous()
    rows = cases(projection.DEV)
    row = score(rows, dev['answers'])
    check = score(cases(attribution.ORIGINAL), control['answers'])
    if row != dev['results'] or check != control['results']:
        raise ValueError('Mismatched scores')
    baseline = read(directness.ROOT / 'attribution/dev/original.json')['results']
    needs = directness.stated_needs(rows, dev['answers'])
    criteria = dict(improves=attribution.improves(baseline, row), controls=attribution.retains_controls(check),
                    complete=row['correct'] >= 78, pairs=row['both_correct'] >= 17,
                    implied=row['items']['implied']['matched'] >= 14, stated_needs=needs >= 17,
                    unmatched=unmatched(row) <= 10,
                    typical_passages=row['correct'] >= median(r['correct'] for r in prior.values()) - 1,
                    typical_pairs=row['both_correct'] >= median(r['both_correct'] for r in prior.values()))
    changes = {s: dict(fixes=sorted(set(r['misses']) - set(row['misses'])),
                       losses=sorted(set(row['misses']) - set(r['misses']))) for s, r in prior.items()}
    return dict(seeds=list(PRIMARY), stated_needs=needs, unmatched=unmatched(row), criteria=criteria,
                changes=changes, qualifies=all(criteria.values()))


def invariants(reader):
    samples = [('I have an early train.', 'Are you staying for another round?'),
               ('The west steps.', 'Which entrance is your favorite?')]
    return [(reader.read(t, h), reader.call(t, h), reader.emotions(t), reader.signals(t, h)) for t, h in samples]


def run(directory):
    from mlx.utils import tree_flatten
    if os.environ.get('MLX_ENABLE_TF32') != '0':
        raise ValueError('Start Python with MLX_ENABLE_TF32=0')
    base = ContextReader(directory)

    def identity():
        return {k: id(v) for k, v in tree_flatten(base.encoder.text.parameters())}

    before, params = invariants(base), identity()
    report, merged, parts = assemble(ROOT)
    reader = directness.DirectReader(install_mean(base, report, merged, parts), report['sha256'])
    if (reader.guard != read(directness.DIRECT / 'selection.json')['guard']
            or read(directness.DIRECT / 'fit.json') != read(directness.ROOT / 'directness/fit.json')):
        raise ValueError('The original evidence checks changed')
    write(ROOT / 'model.json', report)
    records = {}
    for split, path in (('dev', projection.DEV), ('control', attribution.ORIGINAL)):
        record = attribution.read_dev(reader, path, reader.adapter)
        record.update(seeds=list(PRIMARY), evidence_sha256=reader.digest, guard=reader.guard)
        write(ROOT / f'{split}.json', record)
        records[split] = record
        print(split, record['results'], flush=True)
    if identity() != params or invariants(base) != before:
        raise ValueError('The shared decoder changed')
    write(ROOT / 'selection.json', summarize(**records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=CACHE / 'context')
    run(parser.parse_args().directory)
