// AI service voice endpoint: POST /voice/verify. The first clean recording for an email becomes its enrolled voice;
// every later speech clip is compared with it. Audio only: the clips sent here are the same 16 kHz mono WAV files
// the exam already records.
import type { VoiceStatus } from "../storage/eventStore";

export interface VerifyResult {
  /** Whether a reference voice is registered for this email after this request. */
  enrolled: boolean;
  valid: boolean;
  verified: boolean;
  status: VoiceStatus;
  /** true for a violation: mismatch or multiple_speakers against a registered voice. */
  proctoringFlagged: boolean;
  /** Fixed text per status, from the AI service (no model generates it). */
  description: string;
  reason: string;
  similarity: number | null;
}

export class VoiceApiError extends Error {
  constructor(readonly status: number, message: string) { // status 0 = AI service unreachable
    super(message);
  }
}

export class VoiceClient {
  constructor(private readonly baseUrl: string, private readonly fetchImpl: typeof fetch = (...a) => fetch(...a)) {}

  /** Enrolls the voice if the email has none yet; otherwise compares it with the enrolled voice. */
  async verify(email: string, examId: string, wav: Blob, name = "clip.wav"): Promise<VerifyResult> {
    const form = new FormData();
    form.append("emailid", email);
    form.append("examid", examId);
    form.append("voice", new Blob([wav], { type: "audio/wav" }), name);
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}/voice/verify`, { method: "POST", body: form });
    } catch {
      throw new VoiceApiError(0, "The voice verification service is not reachable.");
    }
    const json = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = typeof json?.detail === "string" ? json.detail : `HTTP ${response.status}`;
      throw new VoiceApiError(response.status, detail);
    }
    return json as VerifyResult;
  }
}
