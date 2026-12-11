"""Where PyTorch models run (AI_DEVICE): "auto" uses the GPU when CUDA is available, "cuda" asks for it, "cpu" never
uses it. A missing GPU never stops the service: it falls back to the CPU with a warning."""
import logging

log = logging.getLogger(__name__)
DEVICES = ("auto", "cuda", "cpu")


def resolve_device(requested: str) -> str:
    if requested not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, not {requested!r}")
    if requested == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    reason = ("this PyTorch build has no CUDA support (install requirements-gpu.txt)" if torch.version.cuda is None
              else "no CUDA GPU is visible")
    (log.warning if requested == "cuda" else log.info)(
        "GPU not used: running on the CPU", extra={"requestedDevice": requested, "reason": reason})
    return "cpu"
