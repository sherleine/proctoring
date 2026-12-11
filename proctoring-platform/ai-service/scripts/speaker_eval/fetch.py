"""Download the ONNX candidates into models/speaker (gitignored) and verify their SHA-256 checksums.

    python -m scripts.speaker_eval.fetch [model-id ...]
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

from scripts.speaker_eval.registry import CANDIDATES

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "speaker"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(candidate) -> Path:
    target = MODELS_DIR / candidate.file
    if target.is_file() and sha256(target) == candidate.sha256:
        return target
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    urllib.request.urlretrieve(candidate.url, partial)
    if sha256(partial) != candidate.sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{candidate.file}: checksum mismatch (file removed)")
    partial.replace(target)
    return target


def main(ids: list[str]) -> int:
    failed = 0
    for c in CANDIDATES:
        if c.runtime != "sherpa" or (ids and c.id not in ids):
            continue
        try:
            print(f"ok   {c.id:24} {fetch(c).name}", flush=True)
        except Exception as exc:  # report every model, then fail
            print(f"FAIL {c.id:24} {exc}", flush=True)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
