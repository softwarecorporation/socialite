"""Read intermediate evidence and next-token scores at the same prompt position."""

import numpy as np

from socialite.evidence import LAYER


def tokens(tokenizer, prompt, answers, *, max_tokens=512):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    prefix = ids(prompt)
    if not 0 < len(prefix) <= max_tokens:
        raise ValueError(f"The question including the message must fit in {max_tokens} tokens")
    choices = [ids(prompt + answer) for answer in answers]
    if (any(option[:-1] != prefix for option in choices)
            or len({option[-1] for option in choices}) != len(answers)):
        raise ValueError("Expected distinct one-token continuations of a valid question")
    return prefix, [option[-1] for option in choices]


def features(encoder, prompt, answers, *, check=False, max_tokens=512):
    import mlx.core as mx

    prefix, columns = tokens(encoder.tokenizer, prompt, answers, max_tokens=max_tokens)
    ids = mx.array([prefix])
    x = encoder.text.embed_tokens(ids)
    for n, layer in enumerate(encoder.text.layers, 1):
        x = layer(x, mask=None if layer.is_linear else "causal")
        if n == LAYER:
            h = x[:, -1, :].astype(mx.float32)
            hidden = h / mx.linalg.norm(h, axis=-1, keepdims=True)
    last = encoder.text.norm(x[:, -1:, :])
    logits = encoder.language.lm_head(last)[0, 0, columns].astype(mx.float32)
    mx.eval(hidden, logits)
    state, scores = np.asarray(hidden), np.asarray(logits)
    if state.shape != (1, 4096) or not np.isfinite(state).all() or not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite question features")
    if check:
        np.testing.assert_array_equal(state, encoder.encode([prompt], [LAYER], max_tokens=max_tokens))
        baseline = encoder.language.lm_head(encoder.text(ids)[:, -1:, :])
        np.testing.assert_array_equal(scores, np.asarray(baseline[0, 0, columns].astype(mx.float32)))
    return state[0], scores
