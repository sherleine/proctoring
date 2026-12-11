"""One interface over every candidate: load(), then embed(16 kHz mono float32) -> L2-normalised vector.

Short audio raises ValueError (as the service's SpeakerEmbeddingModel does), so every model is judged the same way.
"""
from __future__ import annotations

import ctypes
import hashlib
import sys
from ctypes import wintypes
from pathlib import Path

import numpy as np

from app.core.speaker_embedding import SpeakerEmbeddingModel
from scripts.speaker_eval.registry import REDIMNET2_COMMIT, Candidate

SERVICE_ROOT = Path(__file__).resolve().parents[2]
EVAL_DATA = SERVICE_ROOT / "eval-data"
MIN_SECONDS = 0.5  # below this no model is asked for an embedding (sherpa models need about this much as well)


class SherpaEmbedder:
    """The ONNX models, through the service's own sherpa-onnx wrapper (same feature extraction as production)."""

    def __init__(self, candidate: Candidate, threads: int):
        self.model = SpeakerEmbeddingModel(SERVICE_ROOT / "models" / "speaker" / candidate.file, num_threads=threads)

    def load(self) -> None:
        self.model.load()

    def embed(self, samples: np.ndarray) -> np.ndarray:
        return self.model.embed(samples)


class ReDimNet2Embedder:
    """ReDimNet2 from the pinned source; weights are fetched once and loaded with weights_only=True (no pickled code)."""

    def __init__(self, candidate: Candidate, threads: int):
        self.options, self.threads, self.model = candidate.options, threads, None
        self.weights_sha256 = None

    def load(self) -> None:
        import torch

        torch.set_num_threads(self.threads)
        src = next((EVAL_DATA / "redimnet2-src").glob(f"redimnet2-{REDIMNET2_COMMIT}"))
        sys.path.insert(0, str(src))
        from redimnet2 import URL_TEMPLATE
        from redimnet2.redimnet2 import ReDimNet2Wrap

        o = self.options
        name = f"{o['model_name']}-{o['dataset']}-{o['train_type']}.pt"
        path = EVAL_DATA / "redimnet2-weights" / name
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(URL_TEMPLATE.format(weight_name=name), str(path), progress=False)
        self.weights_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = ReDimNet2Wrap(**state["model_config"])
        result = model.load_state_dict(state["state_dict"])
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"{name}: state dict does not match the model")
        self.model = model.eval()

    def embed(self, samples: np.ndarray) -> np.ndarray:
        import torch

        if len(samples) < MIN_SECONDS * 16_000:
            raise ValueError("audio too short for an embedding")
        with torch.inference_mode():
            vec = self.model(torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))[None])[0].numpy()
        return _unit(vec)


class SpeechBrainEmbedder:
    """ECAPA-TDNN through SpeechBrain (installed only in eval-data/pydeps, never in the service venv)."""

    def __init__(self, candidate: Candidate, threads: int):
        self.source, self.threads, self.model = candidate.options["source"], threads, None

    def load(self) -> None:
        import torch

        torch.set_num_threads(self.threads)
        sys.path.insert(0, str(EVAL_DATA / "pydeps"))
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.model = EncoderClassifier.from_hparams(
            source=self.source, savedir=str(EVAL_DATA / "speechbrain" / self.source.split("/")[-1]),
            run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        import torch

        if len(samples) < MIN_SECONDS * 16_000:
            raise ValueError("audio too short for an embedding")
        with torch.inference_mode():
            vec = self.model.encode_batch(torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))[None])
        return _unit(vec.reshape(-1).numpy())


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("degenerate embedding")
    return (vec / norm).astype(np.float32)


def make(candidate: Candidate, threads: int = 2):
    kinds = {"sherpa": SherpaEmbedder, "redimnet2": ReDimNet2Embedder, "speechbrain": SpeechBrainEmbedder}
    return kinds[candidate.runtime](candidate, threads)


def peak_memory_mb() -> float:
    """Peak working set of this process (Windows), the memory a model run needed at most."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters(cb=ctypes.sizeof(Counters))
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    info = ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    info.restype = wintypes.BOOL
    if not info(current(), ctypes.byref(counters), counters.cb):
        return float("nan")
    return round(counters.PeakWorkingSetSize / 2**20, 1)
