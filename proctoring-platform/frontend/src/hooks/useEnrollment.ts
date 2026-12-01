// Voice enrollment, once per candidate email, before the exam: the candidate reads one sentence aloud.
// The recording uses the same speech detector as the exam (microphone only, audio only): it records from the
// first speech until the candidate stops talking, then the 16 kHz WAV clip is sent to POST /voice/verify. For an
// email with no enrolled voice it is registered only if exactly one voice spoke long enough; for an email that already
// has one, it is compared with it (the enrolled voice is never replaced). The AI service keeps one voice per email.
import { useCallback, useEffect, useRef, useState } from "react";
import { VoiceApiError, VoiceClient } from "../api/voiceClient";
import { AudioPipeline, type PipelineEvent } from "../audio/audioPipeline";
import { config } from "../config";

export type EnrollmentStatus = "idle" | "not-enrolled" | "recording" | "submitting" | "enrolled" | "error";

export interface EnrollmentState {
  email: string;
  status: EnrollmentStatus;
  /** Why the last check or recording did not succeed, or a confirmation. */
  message: string | null;
  speaking: boolean;
  levelDbfs: number;
}

const EMAIL_KEY = "proctoring.email";
const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const MAX_RECORDING_MS = 30_000;
const SILENCE_ENDS_RECORDING_MS = 2_000;

export const voiceClient = new VoiceClient(config.aiBaseUrl);
export const isValidEmail = (email: string) => EMAIL_PATTERN.test(email.trim());

function savedEmail(): string {
  try {
    return localStorage.getItem(EMAIL_KEY) ?? "";
  } catch {
    return "";
  }
}

function describe(err: unknown): string {
  if (err instanceof VoiceApiError && err.status === 0) return "The voice verification service is not reachable. Check that the AI service is running.";
  return (err as Error).message;
}

export function useEnrollment() {
  const [state, setState] = useState<EnrollmentState>(() => ({ email: savedEmail(), status: "idle", message: null, speaking: false, levelDbfs: -100 }));
  const patch = useCallback((p: Partial<EnrollmentState>) => setState((s) => ({ ...s, ...p })), []);
  const rec = useRef({ pipeline: null as AudioPipeline | null, media: null as MediaStream | null, timer: 0, done: false });

  const stopCapture = useCallback(async () => {
    const r = rec.current;
    window.clearTimeout(r.timer);
    const pipeline = r.pipeline;
    r.pipeline = null;
    await pipeline?.stop().catch(() => undefined);
    r.media?.getTracks().forEach((t) => t.stop());
    r.media = null;
  }, []);

  const check = useCallback((email: string) => {
    const trimmed = email.trim();
    if (!isValidEmail(trimmed)) return patch({ status: "idle", message: "Enter a valid email address." });
    try {
      localStorage.setItem(EMAIL_KEY, trimmed);
    } catch {
      /* ignore */
    }
    patch({ email: trimmed, status: "not-enrolled", message: null });
  }, [patch]);

  const setEmail = useCallback((email: string) => patch({ email, status: "idle", message: null }), [patch]);

  const submit = useCallback(async (wav: ArrayBuffer) => {
    patch({ status: "submitting", speaking: false, message: null });
    try {
      const result = await voiceClient.verify(state.email.trim(), config.examId, new Blob([wav], { type: "audio/wav" }), "enrollment.wav");
      if (!result.enrolled) patch({ status: "not-enrolled", message: result.reason });
      else if (result.status === "registered") patch({ status: "enrolled", message: result.description });
      else patch({ status: "enrolled", message: `A voice is already enrolled for this email. ${result.description}` });
    } catch (err) {
      patch({ status: "error", message: describe(err) });
    }
  }, [patch, state.email]);

  /** Starts recording; ends by itself when the candidate stops talking (or after 30 s, or via stopRecording). */
  const record = useCallback(async (micId: string) => {
    const r = rec.current;
    r.done = false;
    patch({ status: "recording", message: null, speaking: false });
    const audio: MediaTrackConstraints = {
      channelCount: 1, echoCancellation: config.micAudioProcessing, noiseSuppression: config.micAudioProcessing,
      autoGainControl: config.micAudioProcessing, ...(micId ? { deviceId: { exact: micId } } : {}),
    };
    const onMessage = (msg: PipelineEvent) => {
      if (msg.type === "level") patch({ speaking: msg.speaking, levelDbfs: msg.rmsDbfs });
      else if (msg.type === "event" && !r.done) {
        r.done = true; // the first clip is the enrollment sentence
        void stopCapture().then(() => submit(msg.wav));
      } else if (msg.type === "error") {
        r.done = true;
        void stopCapture().then(() => patch({ status: "not-enrolled", message: `Recording failed: ${msg.message}` }));
      }
    };
    try {
      r.media = await navigator.mediaDevices.getUserMedia({ audio, video: false });
      const pipeline = new AudioPipeline({
        modelUrl: config.vad.modelUrl,
        detector: {
          sampleRate: 16000, startThreshold: config.vad.startThreshold, endThreshold: config.vad.endThreshold,
          minSpeechMs: config.vad.minSpeechMs, candidateGapMs: 300, silenceMs: SILENCE_ENDS_RECORDING_MS,
          tailPadMs: Math.min(config.vad.tailPadMs, SILENCE_ENDS_RECORDING_MS), preRollMs: 300,
          maxEventMs: MAX_RECORDING_MS, overlapMs: 1000, bufferMs: 5000,
        },
        onMessage,
      });
      r.pipeline = pipeline;
      await pipeline.start(r.media);
      r.timer = window.setTimeout(() => void stopRecording(), MAX_RECORDING_MS);
    } catch (err) {
      await stopCapture();
      const name = (err as DOMException).name;
      patch({ status: "not-enrolled", message: name === "NotAllowedError"
        ? "Microphone access was denied. Allow it in the browser's site settings and try again."
        : `The microphone could not be started: ${(err as Error).message}` });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patch, stopCapture, submit]);

  /** Finishes early: whatever speech was recorded is submitted; none at all -> ask to record again. */
  const stopRecording = useCallback(async () => {
    const r = rec.current;
    if (!r.pipeline || r.done) return;
    await r.pipeline.flush(); // closes a sentence in progress -> delivered as an "event" to onMessage
    if (!r.done) {
      r.done = true;
      await stopCapture();
      patch({ status: "not-enrolled", speaking: false, message: "No speech was heard. Press Record and read the sentence aloud." });
    }
  }, [patch, stopCapture]);

  useEffect(() => {
    if (isValidEmail(state.email)) check(state.email); // a returning candidate: straight to the recording step
    return () => void stopCapture();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return { state, setEmail, check, record, stopRecording, enrolledEmail: state.status === "enrolled" ? state.email.trim() : null };
}
