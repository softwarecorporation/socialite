"""Prepare one offline graph from the pinned Tone rc2 reader and the intent branch."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

REVISION = "903e845254ec6705a94e94e6c4df1755cccd2894"
BASE = f"https://huggingface.co/pipecat-ai/tone-models/resolve/{REVISION}"
VOCAB_SHA256 = "1b19820b21bee2ab9a5d3f2ac461f9517c4589536c7d751d60d38877993c5e8b"
FILES = {
    "tokenizer.json": VOCAB_SHA256,
    "model.opt.onnx": "d96f05db2e1cc7b4559dec0d723fd68ec51e468f04da1d6b3a9ebecce4e0d8a9",
}
CACHE = Path(".cache")
ADAPTER = Path(__file__).with_name("intent.onnx")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path: Path, expected: str) -> Path:
    if digest(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the file before using it.")
    return path


def download(url: str, path: Path, expected: str) -> Path:
    if path.is_file():
        return verify(path, expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / path.name
        with urllib.request.urlopen(url, timeout=90) as src, staging.open("wb") as f:
            shutil.copyfileobj(src, f)
        verify(staging, expected).replace(path)
    return path


def fetch(directory: Path) -> None:
    for name, expected in FILES.items():
        download(f"{BASE}/reader/{name}", directory / name, expected)


def hidden(layer: int) -> str:
    return f"/enc/encoder/layer.{layer}/output/LayerNorm/LayerNormalization_output_0"


def assemble(directory: Path, adapter: Path, destination: Path) -> None:
    import onnx

    model = onnx.load(directory / "model.opt.onnx")
    branch = onnx.load(adapter, load_external_data=False).graph
    # Branch inputs are existing tensor names. Nothing changes on the five original paths.
    model.graph.initializer.extend(branch.initializer)
    model.graph.node.extend(branch.node)
    model.graph.output.extend(branch.output)
    onnx.checker.check_model(model)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / destination.name
        onnx.save(model, staging)
        staging.replace(destination)
