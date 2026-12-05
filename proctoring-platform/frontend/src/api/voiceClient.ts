// AI service voice endpoints. POST /voice/enroll stores the enrollment recording as the reference voice for this exam
// and email (replacing any earlier one); POST /voice/verify compares an exam clip with it and never changes it.
// Audio only: the clips sent here are the same 16 kHz mono WAV files the exam already records.
import type { VoiceStatus } from "../storage/eventStore";

export interface EnrollmentStatusResult {
  enrolled: boolean;
}

export interface VerifyResult {
  /** Whether a reference voice is enrolled for this exam and email after this request. */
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

  /** Checks whether this email already has a reference voice for this exam. */
  async enrollmentStatus(email: string, examId: string): Promise<EnrollmentStatusResult> {
    let response: Response;
    try {
      const query = new URLSearchParams({ emailid: email.trim(), examid: examId.trim() });
      response = await this.fetchImpl(this.baseUrl + "/voice/enrollment?" + query.toString(), { method: "GET" });
    } catch {
      throw new VoiceApiError(0, "The voice verification service is not reachable.");
    }
    const json = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = typeof json?.detail === "string" ? json.detail : "HTTP " + response.status;
      throw new VoiceApiError(response.status, detail);
    }
    if (typeof json?.enrolled !== "boolean") {
      throw new VoiceApiError(response.status, "The voice service returned an invalid enrollment status.");
    }
    return json as EnrollmentStatusResult;
  }

  /** Stores this recording as the exam's reference voice. Success only when status is "registered". */
  enroll(email: string, examId: string, wav: Blob, name = "enrollment.wav"): Promise<VerifyResult> {
    return this.post("enroll", email, examId, wav, name);
  }

  /** Compares a clip with the voice enrolled for this exam (status "not_enrolled" when there is none). */
  verify(email: string, examId: string, wav: Blob, name = "clip.wav"): Promise<VerifyResult> {
    return this.post("verify", email, examId, wav, name);
  }

  private async post(path: "enroll" | "verify", email: string, examId: string, wav: Blob, name: string): Promise<VerifyResult> {
    const form = new FormData();
    form.append("emailid", email);
    form.append("examid", examId);
    form.append("voice", new Blob([wav], { type: "audio/wav" }), name);
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}/voice/${path}`, { method: "POST", body: form });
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
