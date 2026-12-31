"""Validation-only comparison with the same false-alarm allowance on fitting rows."""

import json

import numpy as np

from socialite.assets import verify
from training.choice_fusion import OUTPUT, VIEWS, inputs, measure, optimize
from training.replay import write

FROZEN = '114ce15b6634761c9fb8002ddf249452a2473781437a228af017d83e70bcca3f'


def binary(features, positive):
    """The two-class version of the frozen softmax fit, expressed as a difference."""
    n = len(positive)
    frequency = np.bincount(positive, minlength=2)
    scale = np.sqrt(np.mean(features**2, axis=0)) / 2
    if not frequency.all() or not np.all(scale > 0):
        raise ValueError('Expected both targets and informative views')
    design = np.column_stack((features / scale, np.ones(n)))
    weights = 0.5 / frequency[positive]
    # The smallest-norm softmax intercepts with difference b are +b/2 and -b/2.
    penalty = np.array([1.0, 1.0, 0.5]) / n

    def loss(b):
        z = np.dot(design, b)
        cost = np.dot(weights, np.logaddexp(0, z) - positive * z)
        return cost + 0.5 * np.dot(penalty, b*b), np.exp(-np.logaddexp(0, -z))

    b = np.zeros(3)
    for _ in range(50):
        value, p = loss(b)
        gradient = np.dot(design.T, weights * (p - positive)) + penalty * b
        if np.max(np.abs(gradient)) < 1e-9:
            return dict(slopes=(b[:2] / scale).tolist(), bias=float(b[-1]))
        hessian = np.dot(design.T, design * (weights * p * (1-p))[:, None]) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        for _ in range(32):
            if loss(b-step)[0] <= value - 1e-4 * np.dot(gradient, step):
                b -= step
                break
            step *= .5
        else:
            raise ArithmeticError('Could not decrease binary loss')
    raise ArithmeticError('No convergence')


def cutoff(values, allowed):
    if not (np.isfinite(values).all() and 0 <= allowed < len(values)):
        raise ValueError('No finite, nontrivial neutral cutoff')
    return float(np.sort(values)[-1-allowed])


def study():
    source = json.loads(verify(OUTPUT / 'selection.json', FROZEN).read_bytes())
    views, original, gold, keys, _, manifest = inputs('dev')
    if manifest != source['sha256'] or source['labels'][0] != 'neutral' or len(gold) != 2312:
        raise ValueError('Incompatible validation rows')
    folds = np.array([int.from_bytes(k[:4], 'big') % 5 for k in keys])
    values = np.stack([views[key] for key in VIEWS], axis=2)
    features = values[:, 1:].max(axis=1) - values[:, 0]
    picked = {k: original[k] for k in VIEWS}
    predicted = ('combined', 'margin', 'separate', 'perfect_gate_bound')
    for name in predicted:
        picked[name] = np.full(len(gold), -1)
    settings = []
    for i in (*range(5), None):
        held = folds == i if i is not None else np.zeros(len(gold), bool)
        train = ~held
        def fitted(key, x):
            # Match the full fit’s original reduction order, including array layout.
            fit = optimize(x, gold, True) if i is None else optimize(x[train], gold[train], True)
            expected = source['fits'][key]
            if fit != (expected['full'] if i is None else expected['folds'][i]):
                raise ValueError('Could not reproduce the original fit')
            return x @ np.array(fit['slopes']) + fit['bias']
        logits = fitted('combined', values)
        winner = 1 + logits[:, 1:].argmax(1)
        allowed = int(np.count_nonzero(original['socialite'][train & (gold == 0)]))
        model = binary(features[train], (gold[train] != 0).astype(int))
        limits = {}
        for name, z in [('margin', logits[:, 1:].max(1) - logits[:, 0]),
                        ('separate', np.dot(features, model['slopes']) + model['bias'])]:
            t = cutoff(z[train & (gold == 0)], allowed)
            limits[name] = t
            picked[name][held] = np.where(z[held] > t, winner[held], 0)
        settings.append(dict(held_out=i, neutral_allowance=allowed, fit=model, cutoffs=limits))
        picked['combined'][held] = logits[held].argmax(1)
        picked['perfect_gate_bound'][held] = np.where(gold[held] == 0, 0, winner[held])
        for key in VIEWS:
            name = 'balanced-' + key
            adjusted = fitted(name, views[key][:, :, None])
            picked.setdefault(name, np.full(len(gold), -1))[held] = adjusted[held].argmax(1)
    results = {}
    for name, pred in picked.items():
        if np.any(pred < 0):
            raise ValueError('Missing held-out choices')
        row = measure(gold, pred)
        if name in source['results'] and row != source['results'][name]:
            raise ValueError('Unmatched original decisions')
        matrix = np.array(row['confusion'])
        errors = dict(false_emotion=int(matrix[0, 1:].sum()), missed=int(matrix[1:, 0].sum()),
                      wrong_type=int(matrix[1:, 1:].sum() - matrix[1:, 1:].trace()))
        if sum(errors.values()) + row['correct'] != len(gold):
            raise ValueError('Missing or double-counted errors')
        results[name] = row | errors
    new, margin, raw = [results[k] for k in ('separate', 'margin', 'socialite')]
    changes = [new[k] - margin[k] for k in ('accuracy', 'balanced')]
    criteria = dict(control=min(changes) >= 0 and max(changes) >= .005,
                    neutral=new['recall'][0] >= raw['recall'][0] - .01,
                    overall=new['correct'] >= raw['correct'], recall=new['balanced'] >= raw['balanced'] + .005)
    return dict(selection=FROZEN, rows=len(gold), labels=source['labels'], settings=settings, results=results,
                criteria=criteria, qualifies=all(criteria.values()))


if __name__ == '__main__':
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        result = study()
    write(OUTPUT / 'neutral.json', result)
    for key, row in result['results'].items():
        print(key, row['correct'], round(row['balanced']*100, 2), row['false_emotion'], row['missed'], row['wrong_type'])
    print(result['criteria'], result['qualifies'])
