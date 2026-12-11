// One verdict per event, combining the voice check (POST /voice/verify) with the other-voices analysis.
// Either finding a violation makes it Invalid (an inconclusive voice counts). Valid needs a matched voice.
// too-short / no-speech / not-checked are never Valid and never a violation.
import type { VoiceCheck } from "../storage/eventStore";
import type { AnalysisResult } from "../types/contracts";

export type Verdict = "invalid" | "valid" | "too-short" | "no-speech" | "not-checked" | "pending";

export interface EventVerdict {
  verdict: Verdict;
  reasons: string[];
}

export interface ReviewSummary {
  valid: boolean;
  checked: boolean;
  reason: string;
}

export function summarize(result: AnalysisResult): ReviewSummary {
  const flags = (result.observations ?? []).filter((o) => o.category === "review").map((o) => o.observationType as string);
  const checked = result.diarization?.available ?? true;

  if (flags.length > 0) {
    const counts = new Map<string, number>();
    for (const flag of flags) counts.set(flag, (counts.get(flag) ?? 0) + 1);
    const flaggedBy = "Flagged by Tier 1: " + [...counts].map(([f, n]) => (n > 1 ? `${f} (x${n})` : f)).join(", ") + ".";
    return { valid: false, checked: true, reason: flaggedBy };
  }
  if (!checked) {
    return { valid: true, checked: false, reason: `Not checked for other voices: ${result.diarization?.reason ?? "not enough speech"}.` };
  }
  return { valid: true, checked: true, reason: "No overlap or extra voices were detected." };
}

const VIOLATION_STATUSES: ReadonlySet<string> = new Set(["mismatch", "multiple_speakers", "inconclusive"]);

function voiceViolation(check: VoiceCheck | undefined): string | null {
  if (check?.state !== "done") return null;
  // By status as well: checks stored earlier have proctoringFlagged=false on inconclusive, or no field at all.
  const flagged = check.proctoringFlagged === true || VIOLATION_STATUSES.has(check.status);
  if (!flagged) return null;
  if (check.status === "mismatch") return "The voice does not match the enrolled voice.";
  if (check.status === "inconclusive") return "The voice could not be confirmed as the enrolled voice (inconclusive).";
  return "More than one voice was detected (voice check).";
}

export function eventVerdict(result: AnalysisResult | null, voiceCheck: VoiceCheck | undefined): EventVerdict | null {
  const analysis = result && result.status === "completed" ? summarize(result) : null;
  if (!analysis && !voiceCheck) return null;

  const violations = [voiceViolation(voiceCheck), analysis && !analysis.valid ? analysis.reason : null]
    .filter((r): r is string => r !== null);
  if (violations.length > 0) return { verdict: "invalid", reasons: violations };

  if (voiceCheck?.state === "pending" || !analysis) return { verdict: "pending", reasons: ["Checks still running."] };

  const status = voiceCheck?.state === "done" ? voiceCheck.status : null;
  const voiceMatched = status === "match";
  const voiceNote = voiceMatched ? "The voice matches the enrolled voice."
    : status === "no_speech" ? "No speech detected."
    : status === "insufficient_speech" ? "Too short to process."
    : status === "not_enrolled" ? "The voice was not verified: no voice is enrolled for this exam."
    : status !== null ? "The voice could not be verified."
    : voiceCheck?.state === "error" ? "The voice check failed." : null;
  const reasons = [voiceNote ?? "The voice was not checked.", analysis.reason].filter((r): r is string => r !== null);
  if (status === "no_speech") return { verdict: "no-speech", reasons };
  if (status === "insufficient_speech") return { verdict: "too-short", reasons };
  return { verdict: voiceMatched ? "valid" : "not-checked", reasons };
}
