// One verdict per event from BOTH checks. The cases replay a real exam where events 3 and 4 (one voice, but not
// the enrolled candidate's) were wrongly shown as "Valid".
import { describe, expect, it } from "vitest";
import { eventVerdict } from "../src/recording/eventVerdict";
import type { VoiceCheck } from "../src/storage/eventStore";
import type { AnalysisResult, Observation } from "../src/types/contracts";

function result(opts: { flags?: string[]; diarized?: boolean } = {}): AnalysisResult {
  const { flags = [], diarized = true } = opts;
  return {
    status: "completed", processedAt: "", processingMs: 1, models: {}, audio: null,
    speech: { available: true },
    diarization: diarized ? { available: true } : { available: false, reason: "Less than 1.0 s of verified speech: not diarized" },
    findings: [], error: null,
    observations: flags.map((t) => ({ observationType: t, category: "review" }) as unknown as Observation),
  } as AnalysisResult;
}

const voice = (status: string, proctoringFlagged?: boolean): VoiceCheck =>
  ({ state: "done", valid: status === "match", verified: true, status, reason: "", similarity: null, proctoringFlagged }) as VoiceCheck;

describe("eventVerdict", () => {
  it("a different single voice is Invalid even though no other voices were found (events 3 and 4)", () => {
    const v = eventVerdict(result(), voice("mismatch", true))!;
    expect(v.verdict).toBe("invalid");
    expect(v.reasons).toEqual(["The voice does not match the enrolled voice."]);
  });

  it("several voices is Invalid, with both checks' reasons (event 1)", () => {
    const v = eventVerdict(result({ flags: ["MULTIPLE_SPEAKERS_DETECTED", "OVERLAPPING_SPEECH_DETECTED"] }), voice("multiple_speakers", true))!;
    expect(v.verdict).toBe("invalid");
    expect(v.reasons).toHaveLength(2);
  });

  it("too little speech for either check is 'Too short to process', never Valid nor Invalid (events 2 and 5)", () => {
    const v = eventVerdict(result({ diarized: false }), voice("insufficient_speech", false))!;
    expect(v.verdict).toBe("too-short");
    expect(v.reasons[0]).toBe("Too short to process.");
  });

  it("silence is 'No speech detected', never Valid nor Invalid", () => {
    const v = eventVerdict(result({ diarized: false }), voice("no_speech", false))!;
    expect(v.verdict).toBe("no-speech");
    expect(v.reasons[0]).toBe("No speech detected.");
  });

  it("the enrolled voice alone is Valid", () => {
    const v = eventVerdict(result(), voice("match", false))!;
    expect(v.verdict).toBe("valid");
    expect(v.reasons[0]).toBe("The voice matches the enrolled voice.");
  });

  it("an inconclusive voice is Invalid (another person's short clip, or a second voice mixed in)", () => {
    const v = eventVerdict(result(), voice("inconclusive", true))!;
    expect(v.verdict).toBe("invalid");
    expect(v.reasons).toEqual(["The voice could not be confirmed as the enrolled voice (inconclusive)."]);
    expect(eventVerdict(null, voice("inconclusive", true))!.verdict).toBe("invalid"); // before the analysis arrives
  });

  it("inconclusive checks stored before it was flagged are Invalid too", () => {
    expect(eventVerdict(result(), voice("inconclusive", false))!.verdict).toBe("invalid");
    expect(eventVerdict(result(), voice("inconclusive"))!.verdict).toBe("invalid");
  });

  it("no enrolled voice for this exam: the voice is not verified, and that alone is not a violation", () => {
    const v = eventVerdict(result(), voice("not_enrolled", false))!;
    expect(v.verdict).toBe("not-checked");
    expect(v.reasons[0]).toBe("The voice was not verified: no voice is enrolled for this exam.");
  });

  it("a voice mismatch alone makes the event Invalid before the other analysis arrives", () => {
    expect(eventVerdict(null, voice("mismatch", true))!.verdict).toBe("invalid");
  });

  it("too short to verify the voice is never Valid, even when no other voices were found", () => {
    const v = eventVerdict(result(), voice("insufficient_speech", false))!;
    expect(v.verdict).toBe("too-short");
    expect(v.reasons[0]).toBe("Too short to process.");
  });

  it("other voices still make a too-short clip Invalid", () => {
    const flagged = result({ flags: ["OVERLAPPING_SPEECH_DETECTED"] });
    expect(eventVerdict(flagged, voice("insufficient_speech", false))!.verdict).toBe("invalid");
  });

  it("a failed voice check is never Valid", () => {
    expect(eventVerdict(result(), { state: "error", reason: "unreachable" })!.verdict).toBe("not-checked");
  });

  it("waits while the voice check is still running", () => {
    expect(eventVerdict(result(), { state: "pending" })!.verdict).toBe("pending");
  });

  it("checks stored before proctoringFlagged existed are judged by their status", () => {
    expect(eventVerdict(result(), voice("mismatch"))!.verdict).toBe("invalid");
    expect(eventVerdict(result(), voice("match"))!.verdict).toBe("valid");
  });

  it("without any voice check, the event is never Valid; other voices still make it Invalid", () => {
    expect(eventVerdict(result(), undefined)!.verdict).toBe("not-checked");
    expect(eventVerdict(result({ flags: ["MULTIPLE_SPEAKERS_DETECTED"] }), undefined)!.verdict).toBe("invalid");
  });
});
