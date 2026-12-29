import argparse
import json
from pathlib import Path

from . import Reader
from .assets import ADAPTER, CACHE, assemble, digest, fetch


def main():
    parser = argparse.ArgumentParser(prog="python -m socialite")
    parser.add_argument("--directory", type=Path, default=CACHE, help="Local model folder (default: .cache)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download verified public assets and assemble the offline reader")
    read = commands.add_parser("read", help="Interpret a single turn offline")
    read.add_argument("text")
    read.add_argument("--previous", default="", help="The immediately preceding turn, if available")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            fetch(args.directory)
            path = args.directory / "reader.onnx"
            assemble(args.directory, ADAPTER, path)
            print(f"{path}  sha256:{digest(path)}")
        else:
            if not (args.directory / "reader.onnx").is_file():
                parser.error("No reader here. Run the prepare command first.")
            result = Reader(args.directory).read(args.text, args.previous)
            print(json.dumps(result, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
