import { describe, expect, it } from "vitest";
import { VoiceApiError, VoiceClient } from "../src/api/voiceClient";

function fakeFetch(status: number, body: unknown, seen: { url?: string; init?: RequestInit }[] = []): typeof fetch {
  return (async (url: string, init?: RequestInit) => {
    seen.push({ url, init });
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  }) as typeof fetch;
}

describe("VoiceClient", () => {
  const wav = new Blob([new Uint8Array(44)], { type: "audio/wav" });

  it("sends the email, exam id and WAV clip as a multipart form", async () => {
    const seen: { url?: string; init?: RequestInit }[] = [];
    const client = new VoiceClient("http://ai", fakeFetch(200, { enrolled: true, valid: true, verified: true, status: "match", proctoringFlagged: false, description: "d", reason: "ok", similarity: 0.9 }, seen));
    const result = await client.verify("a@example.com", "exam-1", wav);
    expect(result.status).toBe("match");
    expect(seen[0].url).toBe("http://ai/voice/verify");
    const form = seen[0].init!.body as FormData;
    expect(form.get("emailid")).toBe("a@example.com");
    expect(form.get("examid")).toBe("exam-1");
    expect((form.get("voice") as File).type).toBe("audio/wav");
  });

  it("checks enrollment status for the exact email and exam", async () => {
    const seen: { url?: string; init?: RequestInit }[] = [];
    const result = await new VoiceClient("http://ai", fakeFetch(200, { enrolled: true }, seen))
      .enrollmentStatus(" a@example.com ", " exam-1 ");
    expect(result.enrolled).toBe(true);
    expect(seen[0].url).toBe("http://ai/voice/enrollment?emailid=a%40example.com&examid=exam-1");
    expect(seen[0].init?.method).toBe("GET");
  });

  it("enrolls through POST /voice/enroll with the exam id, never through /voice/verify", async () => {
    const seen: { url?: string; init?: RequestInit }[] = [];
    const result = await new VoiceClient("http://ai", fakeFetch(200, { enrolled: true, status: "registered" }, seen))
      .enroll("a@example.com", "exam-1", wav);
    expect(result.enrolled).toBe(true);
    expect(seen[0].url).toBe("http://ai/voice/enroll");
    const form = seen[0].init!.body as FormData;
    expect(form.get("examid")).toBe("exam-1");
    expect((form.get("voice") as File).name).toBe("enrollment.wav");
  });

  it("returns a rejected enrollment as data (enrolled false), not as an error", async () => {
    const client = new VoiceClient("http://ai", fakeFetch(200, { enrolled: false, status: "multiple_speakers", reason: "record again" }));
    const result = await client.enroll("a@example.com", "exam-1", wav);
    expect(result.enrolled).toBe(false);
    expect(result.status).toBe("multiple_speakers");
  });

  it("surfaces an enrollment storage failure (503) as an error", async () => {
    const client = new VoiceClient("http://ai", fakeFetch(503, { detail: "Reference-voice storage (Redis) is unavailable: ConnectionError" }));
    await expect(client.enroll("a@example.com", "e", wav)).rejects.toMatchObject({ status: 503 });
  });

  it("surfaces the service's error detail (e.g. 503 model not loaded)", async () => {
    const client = new VoiceClient("http://ai", fakeFetch(503, { detail: "Voice model not loaded" }));
    await expect(client.verify("a@example.com", "e", wav)).rejects.toMatchObject({ status: 503, message: "Voice model not loaded" });
  });

  it("reports an unreachable service as status 0", async () => {
    const client = new VoiceClient("http://ai", (async () => { throw new TypeError("Failed to fetch"); }) as typeof fetch);
    const err = await client.verify("a@example.com", "e", wav).catch((e) => e);
    expect(err).toBeInstanceOf(VoiceApiError);
    expect(err.status).toBe(0);
  });
});
