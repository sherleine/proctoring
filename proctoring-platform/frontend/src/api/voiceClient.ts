import type { VoiceStatus } from "../storage/eventStore";

export interface EnrollmentStatusResult {
  enrolled: boolean;
}

export interface VerifyResult {
  enrolled: boolean;
  valid: boolean;
  verified: boolean;
  status: VoiceStatus;
  proctoringFlagged: boolean;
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

  enroll(email: string, examId: string, wav: Blob, name = "enrollment.wav"): Promise<VerifyResult> {
    return this.post("enroll", email, examId, wav, name);
  }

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
