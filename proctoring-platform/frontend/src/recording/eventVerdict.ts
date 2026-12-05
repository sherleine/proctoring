// The single verdict shown for one exam event. It combines the two independent checks of the clip:
//   1. voice identity - POST /voice/verify: is this the enrolled candidate's voice? (event.voiceCheck)
//   2. other voices   - the exam analysis (Tier 1 rules): a second speaker, overlap, background talk (event.result)
// Either one finding a violation makes the event Invalid; a single, different person speaking alone is therefore
// Invalid even though the "other voices" check finds nothing.
import type { VoiceCheck } from "../storage/eventStore";
import type { AnalysisResult } from "../types/contracts";

// valid: only when the voice was positively matched to the enrolled voice and no other voices were found.
// needs-review: the voice was compared but neither matched nor ruled out (inconclusive). Not a violation.
// not-checked: the voice was not verified (too little speech, no enrollment, check failed or missing). Not a
// violation, and never shown as Valid.
export type Verdict = "invalid" | "valid" | "needs-review" | "not-checked" | "pending";

export interface EventVerdict {
  verdict: Verdict;
  reasons: string[];
}

export interface ReviewSummary {
  valid: boolean;
  /** false: the clip had too little speech to be checked for other voices. */
  checked: boolean;
  reason: string;
}

/** The "other voices" check, from the analysis' Tier 1 observations. */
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

const VIOLATION_STATUSES: ReadonlySet<string> = new Set(["mismatch", "multiple_speakers"]);

function voiceViolation(check: VoiceCheck | undefined): string | null {
  if (check?.state !== "done") return null;
  const flagged = check.proctoringFlagged ?? VIOLATION_STATUSES.has(check.status); // older checks lack the field
  if (!flagged) return null;
  return check.status === "mismatch" ? "The voice does not match the enrolled voice." : "More than one voice was detected (voice check).";
}

/** result: the completed analysis, or null while it has not arrived. */
export function eventVerdict(result: AnalysisResult | null, voiceCheck: VoiceCheck | undefined): EventVerdict | null {
  const analysis = result && result.status === "completed" ? summarize(result) : null;
  if (!analysis && !voiceCheck) return null;

  const violations = [voiceViolation(voiceCheck), analysis && !analysis.valid ? analysis.reason : null]
    .filter((r): r is string => r !== null);
  if (violations.length > 0) return { verdict: "invalid", reasons: violations };

  if (voiceCheck?.state === "pending" || !analysis) return { verdict: "pending", reasons: ["Checks still running."] };

  const voiceMatched = voiceCheck?.state === "done" && voiceCheck.status === "match";
  const voiceInconclusive = voiceCheck?.state === "done" && voiceCheck.status === "inconclusive";
  const voiceNotEnrolled = voiceCheck?.state === "done" && voiceCheck.status === "not_enrolled";
  const voiceNote = voiceMatched ? "The voice matches the enrolled voice."
    : voiceInconclusive ? "The voice was not verified: it could not be confidently matched or ruled out."
    : voiceNotEnrolled ? "The voice was not verified: no voice is enrolled for this exam."
    : voiceCheck?.state === "done" ? "The voice could not be verified (not enough speech)."
    : voiceCheck?.state === "error" ? "The voice check failed." : null;
  const reasons = [voiceNote ?? "The voice was not checked.", analysis.reason].filter((r): r is string => r !== null);
  if (voiceInconclusive) return { verdict: "needs-review", reasons };
  // Valid only when the voice itself was verified; ruling out other voices alone is not enough.
  return { verdict: voiceMatched ? "valid" : "not-checked", reasons };
}
