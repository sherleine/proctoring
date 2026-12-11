// Guards for "camera = live preview only, recording = audio only".
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { EventDetector, type DetectedEvent } from "../src/audio/eventDetector";
import { encodeWav } from "../src/audio/wav";
import { buildEventRecord } from "../src/recording/eventMetadata";

const SR = 16000;
const FRAME = 512;
const cfg = {
  sampleRate: SR, startThreshold: 0.5, endThreshold: 0.35, minSpeechMs: 250, candidateGapMs: 300, silenceMs: 2000,
  preRollMs: 3000, tailPadMs: 500, maxEventMs: 30000, overlapMs: 1000, bufferMs: 5000,
};

/** Feeds `seconds` of frames with the given speech probability; returns the events produced. */
function feed(detector: EventDetector, seconds: number, probability: number, amplitude: number): DetectedEvent[] {
  const events: DetectedEvent[] = [];
  for (let i = 0; i < Math.round((seconds * SR) / FRAME); i++) {
    const frame = Float32Array.from({ length: FRAME }, () => (Math.random() * 2 - 1) * amplitude);
    for (const out of detector.push(frame, probability)) if (out.type === "event") events.push(out.event);
  }
  return events;
}

describe("speech detection creates audio events only for speech", () => {
  it("silence produces no event", () => {
    const d = new EventDetector(cfg);
    expect([...feed(d, 20, 0, 0), ...d.flush().filter((o) => o.type === "event")]).toHaveLength(0);
  });

  it("ordinary background noise (low speech probability) produces no event", () => {
    const d = new EventDetector(cfg);
    expect([...feed(d, 20, 0.15, 0.05), ...d.flush().filter((o) => o.type === "event")]).toHaveLength(0);
  });

  it("speech produces one short clip that includes audio from before the speech started", () => {
    const d = new EventDetector(cfg);
    const events = [...feed(d, 5, 0, 0.001), ...feed(d, 1.5, 0.9, 0.3), ...feed(d, 4, 0, 0.001)];
    expect(events).toHaveLength(1);
    expect(events[0].preEventSeconds).toBeGreaterThan(0);
    expect(events[0].samples.length / SR).toBeLessThan(10);
  });
});

describe("stored and uploaded events contain audio only", () => {
  it("the event record carries a WAV clip and no video", async () => {
    const samples = new Float32Array(SR).fill(0.1);
    const event = {
      groupId: "g", partIndex: 0, isFinal: true, startSample: 0, endSample: SR, speechStartSample: 0, speechEndSample: SR,
      maxProbability: 0.9, speechSeconds: 1, preEventSeconds: 0, overlapSeconds: 0, noiseFloorDbfs: null,
    };
    const record = await buildEventRecord({
      event, wav: encodeWav(samples), sessionId: "s", sequenceNumber: 0, epochOfSample: (s) => (s / SR) * 1000,
      vad: { startThreshold: 0.5, endThreshold: 0.35, modelName: "silero" },
    });
    expect(record.wav?.type).toBe("audio/wav");
    expect(Object.keys(record).filter((k) => k.toLowerCase().includes("video"))).toEqual([]);
    expect(JSON.parse(record.metadataJson).video).toEqual({ recordedLocally: false, uploaded: false });
  });
});

describe("no source file records, samples or uploads the camera", () => {
  const files: string[] = [];
  const walk = (dir: string) => readdirSync(dir).forEach((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (/\.(ts|tsx)$/.test(name)) files.push(path);
  });
  walk(join(__dirname, "..", "src"));
  const code = (path: string) => readFileSync(path, "utf8").replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, ""); // without comments

  it.each(["new MediaRecorder", "captureStream(", "ImageCapture", "drawImage(", "getImageData(", "requestVideoFrameCallback"])(
    "nothing uses %s", (api) => {
      expect(files.filter((f) => code(f).includes(api))).toEqual([]);
    });

  it("the camera and the microphone are opened as separate streams", () => {
    const calls = files.flatMap((f) => code(f).match(/getUserMedia\(\{[^)]*\}\)/g) ?? []);
    const camera = calls.filter((c) => !/video: false/.test(c));
    expect(camera).toHaveLength(1); // the preview camera: the only stream with video ...
    expect(camera[0]).toMatch(/audio: false/); // ... and it carries no audio
    const microphones = calls.filter((c) => /video: false/.test(c)); // exam + voice enrollment: audio only
    expect(microphones.length).toBeGreaterThanOrEqual(2);
    expect(microphones.length + camera.length).toBe(calls.length);
  });
});

describe("one clip per stretch of speech, however long (maxEventMs 0 = no limit)", () => {
  const unlimited = { ...cfg, maxEventMs: 0 };

  it("three minutes of continuous speech is one clip, not split into parts", () => {
    const d = new EventDetector(unlimited);
    const events = [...feed(d, 2, 0, 0.001), ...feed(d, 180, 0.9, 0.3), ...feed(d, 4, 0, 0.001)];
    expect(events).toHaveLength(1);
    const e = events[0];
    expect(e.partIndex).toBe(0);
    expect(e.isFinal).toBe(true);
    expect(e.samples.length).toBe(e.endSample - e.startSample);
    expect(e.samples.length / SR).toBeGreaterThan(180);
    expect(e.speechSeconds).toBeGreaterThan(179);
  });

  it("the clip holds the real audio from start to end (nothing overwritten)", () => {
    const d = new EventDetector(unlimited);
    feed(d, 3, 0, 0.001);
    const events: DetectedEvent[] = [];
    let n = 0;
    for (let i = 0; i < Math.round((60 * SR) / FRAME); i++) {
      const frame = new Float32Array(FRAME).fill(((n++ % 1000) + 1) / 2000); // a recognisable ramp per frame
      for (const out of d.push(frame, 0.9)) if (out.type === "event") events.push(out.event);
    }
    events.push(...feed(d, 4, 0, 0));
    expect(events).toHaveLength(1);
    const { samples, speechStartSample, startSample } = events[0];
    const lastLoud = (n - 1) % 1000;
    const speechEndIndex = speechStartSample - startSample + n * FRAME - 1;
    expect(samples[speechEndIndex]).toBeCloseTo((lastLoud + 1) / 2000, 5); // the very last speech frame survived
  });

  it("silence still ends a clip, and the next speech starts a new one", () => {
    const d = new EventDetector(unlimited);
    const events = [...feed(d, 40, 0.9, 0.3), ...feed(d, 3, 0, 0.001), ...feed(d, 25, 0.9, 0.3), ...feed(d, 3, 0, 0.001)];
    expect(events.map((e) => e.partIndex)).toEqual([0, 0]);
    expect(events[0].groupId).not.toBe(events[1].groupId);
  });

  it("a positive maxEventMs still splits into parts (enrollment keeps its 30 s)", () => {
    const d = new EventDetector(cfg);
    const events = [...feed(d, 1, 0, 0.001), ...feed(d, 45, 0.9, 0.3), ...feed(d, 4, 0, 0.001)];
    expect(events.map((e) => e.partIndex)).toEqual([0, 1]);
  });
});
