"""Train a parallel intent path without changing the original reader's outputs."""

from pathlib import Path

import onnx
import torch
from torch import nn
from torch.nn import functional as F

from socialite import BOUNDARY, INTENTS
from socialite.assets import hidden

WIDTH = 384


class Block(nn.Module):
    """A trainable copy of one MiniLM block, initialized directly from the rc2 ONNX file."""

    def __init__(self, graph, index):
        super().__init__()
        tensors = {t.name: t for t in graph.initializer}
        inputs = {node.name: node.input for node in graph.node}

        def value(name):
            return torch.tensor(onnx.numpy_helper.to_array(tensors[name]))

        def linear(*names):
            # The optimized graph transposes matrices and gives them generated names.
            matrices, biases = [], []
            for name in names:
                op = f"/enc/encoder/layer.{index}/{name.replace('.', '/')}/MatMul"
                matrices.append(value(inputs[op][1]).T)
                biases.append(value(f"enc.encoder.layer.{index}.{name}.bias"))
            layer = nn.Linear(matrices[0].shape[1], sum(b.numel() for b in biases))
            layer.load_state_dict({"weight": torch.cat(matrices), "bias": torch.cat(biases)})
            return layer

        def norm(prefix):
            layer = nn.LayerNorm(WIDTH, eps=1e-12)
            key = f"enc.encoder.layer.{index}.{prefix}output.LayerNorm"
            layer.load_state_dict({k: value(f"{key}.{k}") for k in ("weight", "bias")})
            return layer

        self.qkv = linear("attention.self.query", "attention.self.key", "attention.self.value")
        self.out = linear("attention.output.dense")
        self.attention_norm = norm("attention.")
        self.expand = linear("intermediate.dense")
        self.project = linear("output.dense")
        self.output_norm = norm("")
        self.drop = nn.Dropout(0.1)

    def forward(self, x, valid):
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, 12, 32).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (32 ** -0.5)
        weights = scores.masked_fill(~valid[:, None, None, :], -1e4).softmax(dim=-1)
        context = (self.drop(weights) @ v).transpose(1, 2).reshape(batch, length, WIDTH)
        x = self.attention_norm(x + self.drop(self.out(context)))
        return self.output_norm(x + self.drop(self.project(F.gelu(self.expand(x)))))


def turn_masks(ids, valid):
    # Match all four tokens, not the first quote or the first occurrence of "before".
    marker = ((ids[:, :-3] == BOUNDARY[0]) & (ids[:, 1:-2] == BOUNDARY[1])
              & (ids[:, 2:-1] == BOUNDARY[2]) & (ids[:, 3:] == BOUNDARY[3]))
    end = valid.long().sum(1, keepdim=True) - 2  # final quote and [SEP]
    split = torch.where(marker.any(1, keepdim=True), marker.long().argmax(1, keepdim=True), end)
    positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
    reply = (positions >= 2) & (positions < split)
    previous = (positions >= split + len(BOUNDARY)) & (positions < end)
    return reply, previous


class Intent(nn.Module):
    def __init__(self, graph, depth: int, pooling: str):
        super().__init__()
        self.source = hidden(5 - depth)
        self.blocks = nn.ModuleList(Block(graph, i) for i in range(6 - depth, 6))
        self.pooling = pooling
        if pooling != "mean":
            self.query = nn.Linear(WIDTH, 4 if pooling == "joint" else 1, bias=False)
        features = WIDTH * (1 if pooling == "mean" else 4)
        self.classifier = nn.Sequential(
            nn.LayerNorm(features), nn.Dropout(0.15), nn.Linear(features, 256),
            nn.GELU(), nn.Dropout(0.15), nn.Linear(256, len(INTENTS)),
        )
        self.temperature = 1.0

    def forward(self, states, input_ids, attention_mask):
        logits = self.logits(states, input_ids, attention_mask)
        return (logits / self.temperature).softmax(dim=-1)

    def logits(self, states, input_ids, attention_mask):
        valid = attention_mask != 0
        for block in self.blocks:
            states = block(states, valid)
        if self.pooling == "mean":
            features = (states * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        elif self.pooling == "joint":
            # Two role-specific queries and two free to learn cross-turn cues.
            reply, previous = turn_masks(input_ids, valid)
            both = reply | previous
            mask = torch.stack((reply, previous, both, both), dim=1)
            scores = self.query(states).transpose(1, 2)
            weights = scores.masked_fill(~mask, -1e4).softmax(-1) * mask
            features = (weights @ states).flatten(1)
        else:
            scores = self.query(states).squeeze(-1)

            def pool(mask):
                # For a standalone note the previous turn must pool to zero, not the reply.
                weights = scores.masked_fill(~mask, -1e4).softmax(1) * mask
                return (states * weights.unsqueeze(-1)).sum(1)

            reply, previous = turn_masks(input_ids, valid)
            r, p = pool(reply), pool(previous)
            features = torch.cat((r, p, r * p, (r - p).abs()), dim=-1)
        return self.classifier(features)

    def export(self, example, path: Path):
        inputs = [self.source, "input_ids", "attention_mask"]
        dynamic = {key: {0: "batch", 1: "seq"} for key in inputs}
        dynamic["intent_probabilities"] = {0: "batch"}
        torch.onnx.export(
            self.cpu().eval(), example, path, input_names=inputs, output_names=["intent_probabilities"],
            dynamic_axes=dynamic, opset_version=17, dynamo=False,
        )
        branch = onnx.compose.add_prefix(onnx.load(path), "intent/", rename_inputs=False, rename_outputs=False)
        onnx.checker.check_model(branch)
        onnx.save(branch, path)
