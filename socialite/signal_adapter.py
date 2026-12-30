"""A separate view of the last text block for attributed readings only."""

from copy import copy

from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear


def adapt(encoder, wide=False):
    """Share the decoder and copy only the paths to the projections we change."""
    view = copy(encoder)
    view.text = copy(encoder.text)
    block = copy(encoder.text.layers[-1])
    view.text.layers = [*encoder.text.layers[:-1], block]
    block.self_attn = copy(block.self_attn)
    targets = [(block.self_attn, "q_proj"), (block.self_attn, "v_proj")]
    if wide:
        block.mlp = copy(block.mlp)
        targets.extend([(block.self_attn, "o_proj"), (block.mlp, "down_proj")])
    # Only this small collection is passed to the optimizer, never the shared text layers.
    adapter = nn.Module()
    for module, name in targets:
        projection = LoRALinear.from_base(getattr(module, name), r=8, scale=8.0)
        setattr(module, name, projection)
        setattr(adapter, name, projection)
    return view, adapter


def install(adapter, weights):
    from mlx import core as mx

    expected = dict(tree_flatten(adapter.trainable_parameters()))
    if weights.keys() != expected.keys() or any(
            weights[k].shape != p.shape or weights[k].dtype != mx.float32 for k, p in expected.items()):
        raise ValueError("Incompatible signal adapter")
    adapter.load_weights(list(weights.items()), strict=False)
