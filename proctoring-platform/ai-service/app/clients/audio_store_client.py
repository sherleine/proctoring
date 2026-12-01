"""Read-only access to the shared audio store (the backend's AUDIO_STORE_PATH): key, size and SHA-256 checked."""
import hashlib
import re
from pathlib import Path

from app.core.errors import PermanentEventError

KEY_PATTERN = re.compile(r"^ses_[A-Za-z0-9]{20,36}/[a-f0-9]{32}\.wav$")
MAX_BYTES = 50_000_000


class AudioStore:
    def __init__(self, root: Path):
        self._root = root.resolve()

    def is_available(self) -> bool:
        return self._root.is_dir()

    def resolve(self, key: str) -> Path:
        if not KEY_PATTERN.fullmatch(key or ""):
            raise PermanentEventError("INVALID_AUDIO_REFERENCE", "audioRef.key does not match the storage key format")
        path = (self._root / key).resolve()
        if not path.is_relative_to(self._root):
            raise PermanentEventError("INVALID_AUDIO_REFERENCE", "audioRef.key points outside the audio store")
        return path

    def read(self, key: str, size_bytes: int, sha256: str) -> bytes:
        path = self.resolve(key)
        if not path.is_file():
            raise PermanentEventError("AUDIO_NOT_FOUND", f"Audio '{key}' was not found in the audio store")
        try:
            size = path.stat().st_size
            if size != size_bytes or size > MAX_BYTES:
                raise PermanentEventError("AUDIO_SIZE_MISMATCH", f"Audio '{key}' has {size} bytes, the message says {size_bytes}")
            data = path.read_bytes()
        except OSError as exc:
            raise PermanentEventError("AUDIO_NOT_READABLE", f"Audio '{key}' could not be read ({type(exc).__name__})") from exc
        if hashlib.sha256(data).hexdigest() != sha256:
            raise PermanentEventError("AUDIO_CHECKSUM_MISMATCH", f"Audio '{key}' does not match its SHA-256")
        return data
