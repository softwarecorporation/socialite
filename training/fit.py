"""Train the intent branch, select on development data and verify the exported graph."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from socialite import INTENTS, decisions, encode, session
from socialite.assets import CACHE, assemble, digest, fetch
from training.contrasts import references
from training.data import TRAINING, contrasts, load, switches
from training.evaluate import predict, summarize, utility
from training.model import WIDTH, Intent
from training.teacher import load_scores


def features(encoder, source, tokenizer, turns, *, validation=False):
    # Compute the frozen prefix just once. Right padding contributes to neither pool.
    feed = encode(tokenizer, turns)
    ids, mask = map(torch.from_numpy, feed.values())
    states = torch.empty((*ids.shape, WIDTH))
    options = ort.RunOptions()
    options.only_execute_path_to_fetches = True
    outputs = [source, "sarcasm"] if validation else [source]
    sarcasm = np.empty((len(turns), 2), dtype=np.float32) if validation else None
    for start in range(0, len(turns), 48):
        chunk = slice(start, start + 48)
        x = {name: values[chunk] for name, values in feed.items()}
        result = encoder.run(outputs, x, options)
        states[chunk] = torch.from_numpy(result[0])
        if validation:
            sarcasm[chunk] = result[1]
    return (states, ids, mask), sarcasm


def targets(rows, ambiguous, mask_weight, balance):
    labels = torch.tensor([r.label for r in rows])
    one_hot = F.one_hot(labels, len(INTENTS)).float()
    counts = labels.bincount().float()
    weights = (counts.mean() / counts[labels]) ** balance
    hard = one_hot * 0.97 + 0.03 / len(INTENTS)
    # A stripped reply was written to permit both readings. Neither deserves certainty.
    missing = 0.6 * one_hot[ambiguous].mean(1) + 0.4 / len(INTENTS)
    return labels, torch.cat((hard, missing)), torch.cat((weights, torch.full((len(missing),), mask_weight)))


def loss(logits, labels, targets, weights, paired):
    ce = F.cross_entropy(logits, targets, reduction="none")
    objective = (weights * ce).sum() / weights.sum()
    if not paired:
        return objective

    scores = logits[:len(labels)]
    own = scores.gather(1, labels[:, None])
    if paired == "rank":
        # Each label must prefer its own exchange to the other member of the pair.
        other = scores.view(-1, 2, len(INTENTS)).flip(1).reshape(-1, len(INTENTS))
        rival = other.gather(1, labels[:, None])
        return objective + 0.4 * F.softplus(1.2 - (own - rival)).mean()

    # Compare both labels on each exchange. Pool the two shortfalls so the
    # harder reading contributes more, even if its partner is already correct.
    rival = scores.gather(1, labels.view(-1, 2).flip(1).reshape(-1, 1))
    gaps = (1.2 - (own - rival)).view(-1, 2)
    jointly = torch.logsumexp(torch.cat((torch.zeros_like(gaps[:, :1]), gaps), dim=1), dim=1)
    return objective + 0.4 * jointly.mean()


@torch.no_grad()
def validate(model, dev, inputs, sarcasm):
    model.eval()
    logits = torch.cat([model.logits(*(v[i:i + 64] for v in inputs)) for i in range(0, len(sarcasm), 64)]).cpu()
    gold = torch.tensor([r.label for r in dev])
    nll, temperature = min((float(F.cross_entropy(logits[:len(dev)] / (k / 20), gold)), k / 20)
                           for k in range(10, 41))
    probs = (logits / temperature).softmax(-1).numpy()
    choices = decisions(probs, sarcasm)
    metrics = summarize(dev, choices[:len(dev)], choices[len(dev):])
    return dict(metrics, score=utility(metrics), temperature=temperature, nll=nll), probs


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fetch(CACHE)
    base = onnx.load(CACHE / "model.opt.onnx")
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    model = Intent(base.graph, args.depth, args.pooling)
    base.graph.output.append(onnx.helper.make_tensor_value_info(
        model.source, onnx.TensorProto.FLOAT, ["batch", "seq", WIDTH]))
    encoder = session(base.SerializeToString())
    # Keep the batch order independent of the order of flags on the command line.
    splits = [name for name in TRAINING if name == "train" or getattr(args, name)]
    data_sha256 = {split: digest(Path(f"data/{split}.tsv")) for split in [*splits, "dev"]}
    train_rows = [row for split in splits for row in load(split)]
    dev = load("dev")
    pairs = contrasts(train_rows)
    ambiguous = switches(train_rows) if args.mask_weight else np.empty((0, 2), dtype=int)
    turns = [(r.text, r.previous) for r in train_rows] + [(train_rows[i].text, "") for i, _ in ambiguous]
    labels, distributions, weights = targets(train_rows, ambiguous, args.mask_weight, args.balance)
    if args.qwen:
        # The teacher is overconfident on forced choices. Soften its distribution
        # and retain the original annotations as the primary training signal.
        qwen = torch.from_numpy(np.concatenate([load_scores(split) for split in splits])).pow(1 / 8)
        distributions[:len(labels)].lerp_(qwen / qwen.sum(1, keepdim=True), 0.12)
    extra = np.arange(len(train_rows), len(turns))
    # Other corpora only support a comparison on one dimension. Don't infer
    # that a non-sarcastic reply or an explanatory paraphrase must be literal.
    columns = []
    for _, intent, comparisons in references(tokenizer, args.contrasts):
        for pair in comparisons:
            columns.append(INTENTS.index(intent))
            turns.extend(pair)
    reference = np.arange(len(distributions), len(turns)).reshape(-1, 2)
    columns = torch.tensor(columns)
    features_train, _ = features(encoder, model.source, tokenizer, turns)
    dev_turns = [(r.text, r.previous) for r in dev] + [(dev[i].text, "") for i, _ in switches(dev)]
    features_dev, sarcasm = features(encoder, model.source, tokenizer, dev_turns, validation=True)
    del base, encoder

    model.to(args.device)
    features_dev = tuple(v.to(args.device) for v in features_dev)
    steps = math.ceil(len(train_rows) / 64)
    singles = np.setdiff1d(np.arange(len(train_rows)), pairs.ravel())
    reference_rng = np.random.default_rng(args.seed)
    optimizer = torch.optim.AdamW([
        {"params": model.blocks.parameters(), "lr": 4e-5},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("blocks.")], "lr": 8e-4},
    ], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min((i + 1) / steps, 1, (args.epochs * steps - i) / ((args.epochs - 1) * steps)))
    best = None
    history = []
    lengths = features_train[2].sum(1).numpy()
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = [np.array_split(rng.permutation(part), steps) for part in (pairs, singles, extra)]
        # Visit all auxiliary contrasts once per five epochs. These binary tasks
        # should not crowd out training on the eleven-way annotations.
        cycle = (epoch - 1) % 5
        if cycle == 0:
            reference_order = reference_rng.permutation(len(reference))
        reference_batches = np.array_split(reference_order[cycle::5], steps)
        for twins, others, masked, ref in zip(*batches, reference_batches):
            batch = np.concatenate((twins.ravel(), others, masked))
            indices = np.concatenate((batch, reference[ref].ravel()))
            width = int(lengths[indices].max())
            logits = model.logits(*(v[indices, :width].to(args.device) for v in features_train))
            supervision = (labels[twins.ravel()], distributions[batch], weights[batch])
            objective = loss(logits[:len(batch)], *(v.to(args.device) for v in supervision), args.paired)
            if len(ref):
                scores = logits[len(batch):].log_softmax(-1).reshape(-1, 2, len(INTENTS))
                channel = columns[ref, None, None].to(args.device).expand(-1, 2, 1)
                positive, negative = scores.gather(2, channel).unbind(1)
                objective = objective + 0.15 * F.softplus(1.2 - (positive - negative)).mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        metrics, probs = validate(model, dev, features_dev, sarcasm)
        metrics["epoch"] = epoch
        metrics["distinct_reference_pairs"] = sum(len(reference_order[i::5]) for i in range(min(epoch, 5)))
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if best is None or metrics["score"] > best["score"]:
            best = metrics
            best_probs = probs
            state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(state)
    model.temperature = best["temperature"]
    args.out.mkdir(parents=True, exist_ok=True)
    branch, graph = args.out / "intent.onnx", args.out / "reader.onnx"
    model.export(tuple(v[:2].cpu() for v in features_dev), branch)
    assemble(CACHE, branch, graph)
    choices, exported, _ = predict(session(graph), tokenizer, dev_turns)
    np.testing.assert_allclose(exported, best_probs, atol=2e-5, rtol=1e-5)
    np.testing.assert_array_equal(choices, decisions(best_probs, sarcasm))
    report = {
        "device": args.device, "data_sha256": data_sha256,
        "seed": args.seed, "depth": args.depth, "pooling": args.pooling, "paired": args.paired,
        "epochs": args.epochs, "balance": args.balance, "mask_weight": args.mask_weight, "qwen": args.qwen,
        "contrasts": args.contrasts, "reference_pairs": len(reference),
        "train_rows": len(train_rows), "masked_rows": len(ambiguous),
        "branch_sha256": digest(branch), "reader_sha256": digest(graph), "best": best, "history": history,
    }
    (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected epoch {best['epoch']}: {report['reader_sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, choices=[0, 2, 4], default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--pooling", choices=["mean", "turns", "joint"], default="turns")
    parser.add_argument("--paired", choices=["rank", "joint"], nargs="?", const="rank",
                        help="Rank matched exchanges or penalize the harder side of each pair")
    parser.add_argument("--balance", type=float, default=0.25,
                        help="Inverse class frequency exponent (0: unweighted, 1: equal class weights)")
    parser.add_argument("--masked", dest="mask_weight", type=float, default=0.0, nargs="?", const=0.7,
                        help="Loss weight for stripped, ambiguous replies (default off)")
    parser.add_argument("--supplement", action="store_true", help="Include additional notes and context pairs")
    parser.add_argument("--crossed", action="store_true", help="Include two-by-two contrasts and stable controls")
    parser.add_argument("--alternatives", action="store_true", help="Teach two valid replies to each setup")
    parser.add_argument("--standalone", action="store_true", help="Contrast two self-contained notes on the same topic")
    parser.add_argument("--dry", action="store_true", help="Include understated replies and playful commitments")
    parser.add_argument("--play", action="store_true", help="Pair jokes and wordplay with ordinary readings")
    parser.add_argument("--qwen", action="store_true", help="Mix in training scores from training.teacher")
    parser.add_argument("--contrasts", choices=["tone", "figures"], nargs="+", default=[],
                        help="Add external ranking examples from Tone or Fig-QA")
    args = parser.parse_args()
    if args.epochs < 2 or not 0 <= args.mask_weight <= 1 or not 0 <= args.balance <= 1:
        parser.error("Use at least two epochs, a mask weight and a balance exponent between 0 and 1")
    train(args)


if __name__ == "__main__":
    main()
