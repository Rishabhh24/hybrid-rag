"""Download the two models the live demo uses into models/ (57 MB, no login needed).

    python scripts/download_models.py

Files are pinned to an exact revision and checked against a SHA-256 hash, so a deploy always
gets the models the demo was tested with. Files already present are not downloaded again.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
TOKENIZER = ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66")
FILES = {
    # ONNX export of BAAI/bge-small-en-v1.5 (MIT)
    "bge-small-en-v1.5": (
        "Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3",
        [("onnx/model_quantized.onnx",
          "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"), TOKENIZER]),
    # ONNX export of cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0)
    "ms-marco-MiniLM-L-6-v2": (
        "Xenova/ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec",
        [("onnx/model_quantized.onnx",
          "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe"), TOKENIZER]),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    for folder, (repo, revision, files) in FILES.items():
        for name, expected in files:
            target = MODELS / folder / Path(name).name
            if target.is_file() and sha256(target) == expected:
                print(f"ok          {target.relative_to(MODELS.parent)}")
                continue
            print(f"downloading {target.relative_to(MODELS.parent)}", flush=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".part")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                part.write_bytes(response.read())
            if sha256(part) != expected:
                part.unlink()
                print(f"error: {url} does not match its expected checksum", file=sys.stderr)
                return 1
            part.replace(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
