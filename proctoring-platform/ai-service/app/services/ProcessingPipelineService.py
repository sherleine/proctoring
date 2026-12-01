"""The full analysis of one clip: Silero VAD -> pyannote diarization -> CAM++ voices -> Tier 1 observations. Audio only.

There is no speech-to-text and no LLM review. The analysis-result contract still requires "transcription" (and
allows "aiReview"), so both are published with fixed "not run" values; the backend and frontend need no change."""
import logging
import time

from app.clients.audio_store_client import AudioStore
from app.core.diarization import DiarizationModel, DiarizationResult
from app.core.speaker_embedding import SpeakerEmbeddingModel
from app.core.vad import VadModel
from app.schemas.AnalysisResultSchema import (AiReview, AnalysisResult, AudioInfo, DiarizationStage, SpeechStage, Span,
                                              TranscriptionStage)
from app.schemas.AudioEventSchema import AudioEventMessage
from app.services import DetectionRulesService, FindingsService
from app.utils import audio_utils
from app.utils.audio_utils import SAMPLE_RATE, slice_spans

log = logging.getLogger(__name__)

TRANSCRIPTION_NOT_RUN = "Not part of this service: audio-only analysis (no speech-to-text)"
AI_REVIEW_NOT_RUN = "Not part of this service: audio-only analysis (no LLM review)"


class ProcessingPipeline:
    def __init__(self, store: AudioStore, vad: VadModel, speaker: SpeakerEmbeddingModel | None = None,
                 diarizer: DiarizationModel | None = None, diarization_min_speech_seconds: float = 1.0,
                 rules: DetectionRulesService.RulesConfig | None = None,
                 scale: DetectionRulesService.ScoreScale | None = None):
        self.store = store
        self.vad = vad
        self.speaker = speaker
        self.diarizer = diarizer
        self.diarization_min_speech_seconds = diarization_min_speech_seconds
        self.rules = rules or DetectionRulesService.RulesConfig()
        self.scale = scale or DetectionRulesService.ScoreScale()

    def process(self, message: AudioEventMessage) -> AnalysisResult:
        """Redis worker path: reads the clip from the audio store, then analyses it."""
        ref = message.audioRef
        wav_bytes = self.store.read(ref.key or "", ref.sizeBytes, ref.sha256)
        return self.analyse(wav_bytes, message.sessionId, message.eventId, message.candidateId)

    def analyse(self, wav_bytes: bytes, session_id: str, event_id: str, candidate_id: str) -> AnalysisResult:
        """Analyses in-memory WAV bytes."""
        started = time.perf_counter()
        audio = audio_utils.decode_wav(wav_bytes)
        samples = audio.samples
        rms, peak = audio_utils.rms_dbfs(samples), audio_utils.peak_dbfs(samples)
        clipped = audio_utils.clipped_ratio(samples)
        model_input, gain_db = audio_utils.normalize_quiet(samples)

        vad = self.vad.detect(model_input)
        diarization_stage, diarization = self._diarize(model_input, vad)
        observations = [DetectionRulesService.speech_observation(session_id, event_id, vad, audio.duration_seconds,
                                                                 "Silero VAD", self.vad.model_id)]
        if diarization is not None and diarization.speakers:
            observations += self._analyse_speakers(session_id, event_id, model_input, diarization, diarization_stage)
        findings = FindingsService.analyse(vad, rms, peak, clipped, gain_db)

        result = AnalysisResult(
            eventId=event_id, sessionId=session_id, candidateId=candidate_id,
            status="completed",
            processingMs=round((time.perf_counter() - started) * 1000, 1),
            models={"vad": self.vad.model_id,
                    "diarization": self.diarizer.model_id if diarization is not None else None},
            audio=AudioInfo(durationSeconds=round(audio.duration_seconds, 3), sampleRate=audio.sample_rate,
                            rmsDbfs=rms, peakDbfs=peak),
            speech=SpeechStage(available=True, verified=vad.verified, speechSeconds=vad.speech_seconds,
                               speechRatio=vad.speech_ratio, segments=[Span(start=s, end=e) for s, e in vad.segments]),
            transcription=TranscriptionStage(available=False, reason=TRANSCRIPTION_NOT_RUN),
            diarization=diarization_stage,
            findings=findings,
            observations=observations,
            aiReview=AiReview(attempted=False, reason=AI_REVIEW_NOT_RUN),
        )
        log.info("Event analysed", extra={"eventId": event_id, "sessionId": session_id,
                                           "speechVerified": vad.verified, "speechSeconds": vad.speech_seconds,
                                           "speakers": diarization.speaker_count if diarization else None,
                                           "overlapSeconds": diarization.overlap_seconds if diarization else None,
                                           "observations": [o["observationType"] for o in observations],
                                           "processingMs": result.processingMs})
        return result

    def _diarize(self, samples, vad) -> tuple[DiarizationStage, DiarizationResult | None]:
        if self.diarizer is None:
            return DiarizationStage(reason="Speaker diarization is disabled (DIARIZATION_ENABLED=false)"), None
        if not vad.verified or vad.speech_seconds < self.diarization_min_speech_seconds:
            return DiarizationStage(reason=f"Less than {self.diarization_min_speech_seconds:.1f} s of verified speech: "
                                           "not diarized"), None
        d = self.diarizer.diarize(samples)
        return DiarizationStage(
            available=True, reason=None, speakerCount=d.speaker_count,
            turns=[{"start": s, "end": e, "speaker": spk} for s, e, spk in d.turns],
            overlaps=[Span(start=s, end=e) for s, e in d.overlaps],
            speakers=[sp.to_dict() for sp in d.speakers]), d

    def _analyse_speakers(self, session_id: str, event_id: str, samples, diarization: DiarizationResult,
                          stage: DiarizationStage) -> list[dict]:
        """Diarized speakers -> one CAM++ embedding each (non-overlapping speech only) -> compared with each other ->
        roles -> clip-level observation rules. Speakers stay anonymous."""
        views, embeddings = [], {}
        for sp in diarization.speakers:
            audio = slice_spans(samples, sp.exclusive)
            if self.speaker is not None and len(audio) / SAMPLE_RATE >= self.rules.min_voice_seconds:
                try:
                    embeddings[sp.label] = self.speaker.embed(audio)
                except ValueError:
                    pass  # too short for an embedding: this speaker's voice is not compared
            views.append(DetectionRulesService.SpeakerView(
                label=sp.label, speech_seconds=sp.speech_seconds, exclusive_seconds=sp.exclusive_seconds,
                rms_dbfs=sp.rms_dbfs, turns=[(s, e) for s, e, who in diarization.turns if who == sp.label]))

        labels = sorted(embeddings)
        pair_similarity = {(a, b): float(embeddings[a] @ embeddings[b]) for i, a in enumerate(labels) for b in labels[i + 1:]}
        overlap_dbfs = audio_utils.rms_dbfs(slice_spans(samples, diarization.overlaps)) if diarization.overlaps else None
        main = DetectionRulesService.assign_roles(views, pair_similarity, self.scale, self.rules, overlap_dbfs)

        by_label = {v.label: v for v in views}
        stage.speakers = [{**s, "role": by_label[s["speaker"]].role, "main": by_label[s["speaker"]].main}
                          for s in stage.speakers]
        stage.distinctVoices = DetectionRulesService.distinct_voices(views, pair_similarity, self.scale, main)
        return DetectionRulesService.clip_observations(
            session_id, event_id, views, main, diarization.overlaps, pair_similarity, self.scale, self.rules,
            model_name="pyannote segmentation + CAM++",
            model_version=f"{self.diarizer.model_id}; {self.speaker.model_id if self.speaker else 'no voice model'}")
