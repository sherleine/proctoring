import { eventVerdict, type Verdict } from "../recording/eventVerdict";
import type { VoiceCheck } from "../storage/eventStore";
import type { AnalysisResult } from "../types/contracts";

const badge: Record<Verdict, [string, string]> = {
  invalid: ["Invalid", "warn"],
  valid: ["Valid", "ok"],
  "too-short": ["Too short to process", "neutral"],
  "no-speech": ["No speech detected", "neutral"],
  "not-checked": ["Not verified", "neutral"],
  pending: ["Checking…", "busy"],
};

/** One verdict per event: Invalid if EITHER the voice check (not the enrolled voice / several voices) OR the
 *  other-voices analysis (second speaker, overlap, background talk) found a violation. See eventVerdict.ts. */
export function ObservationList({ result, voiceCheck }: { result: AnalysisResult | null; voiceCheck?: VoiceCheck }) {
  const v = eventVerdict(result, voiceCheck);
  if (!v) return null;
  const [label, tone] = badge[v.verdict];
  return (
    <div className="observations">
      {/* Only the verdict is shown to the candidate; why (similarity, thresholds, voices) stays in the service logs. */}
      <span className={`badge ${tone}`}>{label}</span>
    </div>
  );
}
