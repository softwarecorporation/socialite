"""Use the two published specialists' label weighting and threshold grid on fixed local features."""

import numpy as np

from training.masked_score import LABELS

METHODS = ("binary", "weighted")


def thresholds(logits, gold):
    # Descending so ties pick the higher cutoff. Fallback belongs to the final set, not this label.
    grid = np.arange(18, 1, -1) / 20
    predicted = 1 / (1 + np.exp(-logits[None])) >= grid[:, None, None]
    reference = np.equal.outer(gold, np.arange(logits.shape[1]))
    hits = (predicted & reference).sum(1)
    f1 = 2 * hits / (predicted.sum(1) + reference.sum(0))
    return grid[f1.argmax(axis=0)].tolist()


def fit(x, labels, widths, penalty, method):
    import torch
    from torch.nn import functional as F

    mean = x.mean(0)
    scale = np.maximum(x.std(0, ddof=1), 1e-7) * np.sqrt(np.repeat(widths, widths) * len(widths))
    z = torch.from_numpy((x - mean) / scale)
    y = F.one_hot(torch.from_numpy(labels), len(LABELS)).double()
    positives = y.sum(0)
    if method == "weighted":
        factor = ((len(x) - positives) / positives).sqrt().clamp(1, 10)
    elif method == "binary":
        factor = torch.ones_like(positives)
    else:
        raise ValueError(method)
    weight = torch.zeros(z.shape[1], y.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(y.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=1000, tolerance_grad=1e-7, tolerance_change=1e-13,
                                  line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        answer = F.binary_cross_entropy_with_logits(z @ weight + bias, y, pos_weight=factor, reduction="sum")
        loss = answer + penalty * (weight.square().sum() + bias.square().sum()) / 2
        loss.backward()
        return loss

    optimizer.step(objective)
    loss = objective().item()
    residual = max(weight.grad.abs().max().item(), bias.grad.abs().max().item())
    if not np.isfinite([loss, residual]).all() or residual > 1e-4:
        raise ValueError(f"Binary fit did not converge: {loss}, {residual}")
    coef = weight.detach().numpy() / scale[:, None]
    intercept = bias.detach().numpy() - np.einsum("i,ij->j", mean, coef)
    np.testing.assert_allclose(np.einsum("ij,jk->ik", x, coef) + intercept, (z @ weight + bias).detach().numpy(),
                               rtol=0, atol=1e-9)
    return coef, intercept, dict(loss=loss, residual=residual, positive_weight=factor.tolist())
