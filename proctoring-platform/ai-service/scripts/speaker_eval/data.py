"""Evaluation data: LibriSpeech test-clean trials, real exam-recording noise, and degradations.

Leakage rules:
- every speaker's enrollment and test utterances are disjoint, and come from different chapters (recording
  sessions) whenever the speaker has more than one;
- speakers are split into a calibration half and a test half: thresholds are tuned on one, reported on the other;
- each test crop is cut from its own utterance; no audio appears in two trials of different splits.
"""
from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from app.utils.audio_utils import SAMPLE_RATE

SERVICE_ROOT = Path(__file__).resolve().parents[2]
LIBRI = SERVICE_ROOT / "eval-data" / "librispeech" / "LibriSpeech"
EXAM_AUDIO = SERVICE_ROOT.parent / "backend" / "src" / "Proctoring.Api" / "data" / "audio"
EXAM_DB = SERVICE_ROOT.parent / "backend" / "src" / "Proctoring.Api" / "data" / "db" / "proctoring.db"

DURATIONS = (1.5, 2.0, 3.0, 5.0, 8.0)
CONDITIONS = ("clean", "noise_snr10", "noise_snr5", "narrowband")
ENROLL_SECONDS = 20.0
ENROLL_CONDITION = "noise_snr20"  # a realistic enrollment: quiet room, laptop microphone


@dataclass(frozen=True)
class Utterance:
    speaker: str
    chapter: str
    path: Path
    seconds: float


@dataclass(frozen=True)
class Protocol:
    speakers: dict[str, str]                 # speaker -> gender
    split: dict[str, str]                    # speaker -> "calibration" | "test"
    enrollment: dict[str, list[Utterance]]   # speaker -> utterances concatenated for enrollment
    tests: dict[str, list[Utterance]]        # speaker -> test utterances
    cross_chapter: dict[str, bool]           # speaker -> enrollment and tests come from different chapters


def read_flac(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1:
        raise ValueError(f"{path.name}: expected 16 kHz mono")
    return audio


def build_protocol(tests_per_speaker: int = 10, seed: int = 7) -> Protocol:
    rng = random.Random(seed)
    genders = {}
    for line in (LIBRI / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            genders[parts[0]] = parts[1]
    by_speaker: dict[str, dict[str, list[Utterance]]] = {}
    for path in sorted((LIBRI / "test-clean").glob("*/*/*.flac")):
        speaker, chapter = path.parts[-3], path.parts[-2]
        info = sf.info(path)
        by_speaker.setdefault(speaker, {}).setdefault(chapter, []).append(
            Utterance(speaker, chapter, path, info.frames / info.samplerate))

    speakers = sorted(by_speaker)
    # balanced split: alternate within each gender so both halves have men and women
    split = {}
    for gender in ("M", "F"):
        group = [s for s in speakers if genders.get(s) == gender]
        rng.shuffle(group)
        for i, s in enumerate(group):
            split[s] = "calibration" if i % 2 == 0 else "test"

    enrollment, tests, cross = {}, {}, {}
    for s in speakers:
        chapters = by_speaker[s]
        enroll_ch = max(chapters, key=lambda c: sum(u.seconds for u in chapters[c]))
        pool = sorted(chapters[enroll_ch], key=lambda u: u.path.name)
        chosen, total = [], 0.0
        for u in pool:
            if total >= ENROLL_SECONDS:
                break
            chosen.append(u)
            total += u.seconds
        enrollment[s] = chosen
        others = [u for c, us in chapters.items() if c != enroll_ch for u in us]
        cross[s] = bool(others)
        candidates = others or [u for u in pool if u not in chosen]
        candidates = [u for u in candidates if u.seconds >= max(DURATIONS) + 0.5] or candidates
        rng.shuffle(candidates)
        tests[s] = sorted(candidates[:tests_per_speaker], key=lambda u: u.path.name)
    return Protocol(genders, split, enrollment, tests, cross)


def crop(audio: np.ndarray, seconds: float, rng: random.Random) -> np.ndarray | None:
    n = int(seconds * SAMPLE_RATE)
    if len(audio) < n:
        return None
    start = rng.randrange(0, len(audio) - n + 1)
    return audio[start:start + n]


# ------------------------------------------------------------------ real noise from the exam recordings

def exam_noise(max_seconds: float = 120.0) -> np.ndarray:
    """Non-speech stretches of the real exam clips (laptop microphones, rooms), found with the service's Silero VAD.

    Frames are kept only far from any detected speech (0.3 s margin) so that no voice leaks into the noise."""
    from app.core.vad import VadModel
    from app.utils.audio_utils import decode_wav

    vad = VadModel(0.5)
    vad.load()
    db = sqlite3.connect(f"file:{EXAM_DB.as_posix()}?mode=ro", uri=True)
    keys = [k for (k,) in db.execute("select storage_key from audio_events where storage_key is not null "
                                     "order by received_at")]
    pieces, total = [], 0.0
    for key in keys:
        path = EXAM_AUDIO / key
        if not path.is_file():
            continue
        samples = decode_wav(path.read_bytes()).samples
        speech = np.zeros(len(samples), dtype=bool)
        for s, e in vad.detect(samples).segments:
            speech[max(0, int((s - 0.3) * SAMPLE_RATE)):int((e + 0.3) * SAMPLE_RATE)] = True
        quiet = samples[~speech]
        if len(quiet) >= SAMPLE_RATE // 2:
            pieces.append(quiet)
            total += len(quiet) / SAMPLE_RATE
        if total >= max_seconds:
            break
    if not pieces:
        raise RuntimeError("no non-speech audio found in the exam recordings")
    return np.concatenate(pieces).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-12


def add_noise(clean: np.ndarray, noise: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    start = rng.randrange(0, max(1, len(noise) - len(clean)))
    n = np.resize(noise[start:start + len(clean)], len(clean))
    gain = _rms(clean) / (_rms(n) * 10 ** (snr_db / 20))
    return (clean + gain * n).astype(np.float32)


def narrowband(clean: np.ndarray) -> np.ndarray:
    """A cheap microphone / VoIP path: band-limited to 300-3400 Hz (FFT mask), as heard through a headset or call."""
    spec = np.fft.rfft(clean)
    freqs = np.fft.rfftfreq(len(clean), 1 / SAMPLE_RATE)
    spec[(freqs < 300) | (freqs > 3400)] = 0
    return np.fft.irfft(spec, n=len(clean)).astype(np.float32)


def degrade(clean: np.ndarray, condition: str, noise: np.ndarray, rng: random.Random) -> np.ndarray:
    if condition == "clean":
        return clean
    if condition.startswith("noise_snr"):
        return add_noise(clean, noise, float(condition.removeprefix("noise_snr")), rng)
    if condition == "narrowband":
        return add_noise(narrowband(clean), noise, 20.0, rng)
    raise ValueError(condition)


def mix(target: np.ndarray, other: np.ndarray, sir_db: float) -> np.ndarray:
    """Target speech with a second voice at sir_db below it (0 dB: equally loud), over the whole clip."""
    other = np.resize(other, len(target))
    gain = _rms(target) / (_rms(other) * 10 ** (sir_db / 20))
    return (target + gain * other).astype(np.float32)
