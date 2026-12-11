export type DetectorState = "IDLE" | "SPEECH_DETECTED" | "RECORDING" | "FINALIZING";

export interface DetectorConfig {
  sampleRate: number; 
  startThreshold: number; 
  endThreshold: number; 
  minSpeechMs: number; 
  candidateGapMs: number; 
  silenceMs: number; 
  preRollMs: number; 
  tailPadMs: number; 
  /** Longest clip before it is split into parts (overlapping by overlapMs). 0: no limit - one clip per stretch of
   *  speech, however long, ended only by silenceMs of silence. */
  maxEventMs: number;
  overlapMs: number;
  bufferMs: number; 
}

export interface DetectedEvent {
  groupId: string; 
  partIndex: number;
  isFinal: boolean;
  startSample: number; 
  endSample: number;
  speechStartSample: number;
  speechEndSample: number;
  samples: Float32Array;
  maxProbability: number;
  speechSeconds: number;
  preEventSeconds: number;
  overlapSeconds: number;
  noiseFloorDbfs: number | null;
}

export type DetectorOutput =
  | { type: "speech-start"; groupId: string; partIndex: number; clipStartSample: number; speechStartSample: number }
  | { type: "event"; event: DetectedEvent };

interface Recording {
  groupId: string;
  partIndex: number;
  clipStart: number;
  speechStart: number;
  lastSpeechEnd: number;
  speechSamples: number;
  maxProbability: number;
  overlapSamples: number;
}

interface Candidate {
  start: number;
  speech: number;
  lastSpeechEnd: number;
  maxProbability: number;
}

// Extra room in the rolling buffer for a speech candidate that is still being confirmed.
const CANDIDATE_HEADROOM_MS = 5000;

export class EventDetector {
  private readonly ring: Float32Array;
  /** The clip being recorded, from its first sample (the pre-roll) on; grows as long as the speech lasts. */
  private clip: Float32Array = new Float32Array(0);
  private clipLength = 0;
  private total = 0; // samples received so far (never reset during the exam)
  private candidate: Candidate | null = null;
  private recording: Recording | null = null;
  private noiseFloor: number | null = null;
  private eventsEmitted = 0;
  private readonly ms: (ms: number) => number;

  constructor(
    private readonly cfg: DetectorConfig,
    private readonly newId: () => string = () => crypto.randomUUID(),
  ) {
    if (cfg.endThreshold > cfg.startThreshold) throw new Error("endThreshold must not exceed startThreshold");
    if (cfg.maxEventMs < 0) throw new Error("maxEventMs must be 0 (no limit) or positive");
    if (cfg.maxEventMs > 0 && cfg.overlapMs >= cfg.maxEventMs) throw new Error("overlap must be shorter than the maximum event");
    if (cfg.tailPadMs > cfg.silenceMs) throw new Error("tailPad must not exceed the silence that ends an event");
    this.ms = (ms) => Math.round((ms / 1000) * cfg.sampleRate);
    // Only what precedes a clip lives here (pre-roll, the candidate, a split's overlap); a clip's own audio is copied
    // into `clip` as it arrives, so its length is not bounded by this buffer.
    this.ring = new Float32Array(this.ms(Math.max(cfg.bufferMs, cfg.preRollMs, cfg.overlapMs) + cfg.silenceMs
      + CANDIDATE_HEADROOM_MS));
  }

  get state(): DetectorState {
    return this.recording ? "RECORDING" : this.candidate ? "SPEECH_DETECTED" : "IDLE";
  }

  
  get isActive(): boolean {
    return this.recording !== null;
  }

  get samplesSeen(): number {
    return this.total;
  }

  get eventCount(): number {
    return this.eventsEmitted;
  }

  /** Feeds one frame (usually 512 samples) and its speech probability. Never throws for valid input. */
  push(frame: Float32Array, probability: number): DetectorOutput[] {
    const p = Number.isFinite(probability) ? probability : 0;
    const frameStart = this.total;
    this.write(frame);
    const frameEnd = this.total;
    if (this.recording) {
      this.append(frame);
      return this.whileRecording(frame, p, frameEnd);
    }
    return this.whileIdle(frame, p, frameStart, frameEnd);
  }

  
  flush(): DetectorOutput[] {
    this.candidate = null;
    const r = this.recording;
    if (!r) return [];
    const end = Math.min(this.total, r.lastSpeechEnd + this.ms(this.cfg.tailPadMs));
    return end - r.clipStart >= this.ms(100) ? [this.finalize(end, true)] : (this.recording = null, []);
  }

  private whileIdle(frame: Float32Array, p: number, frameStart: number, frameEnd: number): DetectorOutput[] {
    if (p < this.cfg.endThreshold) this.trackNoise(frame);
    const c = this.candidate;
    if (!c) {
      if (p >= this.cfg.startThreshold) this.candidate = { start: frameStart, speech: frame.length, lastSpeechEnd: frameEnd, maxProbability: p };
    } else if (p >= this.cfg.endThreshold) {
      c.speech += frame.length;
      c.lastSpeechEnd = frameEnd;
      c.maxProbability = Math.max(c.maxProbability, p);
    } else if (frameEnd - c.lastSpeechEnd > this.ms(this.cfg.candidateGapMs)) {
      this.candidate = null; 
    }

    const confirmed = this.candidate;
    if (!confirmed || confirmed.speech < this.ms(this.cfg.minSpeechMs)) return [];
    
    const clipStart = Math.max(0, this.total - this.ring.length, confirmed.start - this.ms(this.cfg.preRollMs));
    this.recording = { groupId: this.newId(), partIndex: 0, clipStart, speechStart: confirmed.start, lastSpeechEnd: confirmed.lastSpeechEnd,
      speechSamples: confirmed.speech, maxProbability: confirmed.maxProbability, overlapSamples: 0 };
    this.candidate = null;
    this.startClip(clipStart);
    return [{ type: "speech-start", groupId: this.recording.groupId, partIndex: 0, clipStartSample: clipStart, speechStartSample: confirmed.start }];
  }

  private whileRecording(frame: Float32Array, p: number, frameEnd: number): DetectorOutput[] {
    const r = this.recording!;
    if (p >= this.cfg.endThreshold) {
      r.lastSpeechEnd = frameEnd;
      r.speechSamples += frame.length;
      r.maxProbability = Math.max(r.maxProbability, p);
    }
    if (frameEnd - r.lastSpeechEnd >= this.ms(this.cfg.silenceMs)) {
      
      return [this.finalize(Math.min(frameEnd, r.lastSpeechEnd + this.ms(this.cfg.tailPadMs)), true)];
    }
    if (this.cfg.maxEventMs > 0 && frameEnd - r.clipStart >= this.ms(this.cfg.maxEventMs)) {
      const out = this.finalize(frameEnd, false);
      const overlap = this.ms(this.cfg.overlapMs);
      const next = frameEnd - overlap;
      this.recording = { groupId: r.groupId, partIndex: r.partIndex + 1, clipStart: next, speechStart: next,
        lastSpeechEnd: frameEnd, speechSamples: 0, maxProbability: 0, overlapSamples: overlap };
      this.startClip(next);
      return [out, { type: "speech-start", groupId: r.groupId, partIndex: r.partIndex + 1, clipStartSample: next, speechStartSample: next }];
    }
    return [];
  }

  
  private finalize(end: number, isFinal: boolean): DetectorOutput {
    const r = this.recording!;
    this.recording = null;
    this.candidate = null;
    this.eventsEmitted++;
    const start = r.clipStart;
    const samples = this.clip.slice(0, Math.max(0, Math.min(this.clipLength, end - start)));
    this.clip = new Float32Array(0); // a long clip's buffer is released as soon as it is handed over
    this.clipLength = 0;
    return {
      type: "event",
      event: {
        groupId: r.groupId,
        partIndex: r.partIndex,
        isFinal,
        startSample: start,
        endSample: end,
        speechStartSample: r.speechStart,
        speechEndSample: Math.min(end, r.lastSpeechEnd),
        samples,
        maxProbability: round(r.maxProbability, 3),
        speechSeconds: round(r.speechSamples / this.cfg.sampleRate, 3),
        preEventSeconds: round((r.speechStart - start) / this.cfg.sampleRate, 3),
        overlapSeconds: round(r.overlapSamples / this.cfg.sampleRate, 3),
        noiseFloorDbfs: this.noiseFloor === null ? null : round(this.noiseFloor, 1),
      },
    };
  }

  private write(frame: Float32Array): void {
    const n = this.ring.length;
    for (let i = 0; i < frame.length; i++) this.ring[(this.total + i) % n] = frame[i];
    this.total += frame.length;
  }

  private read(start: number, end: number): Float32Array {
    const from = Math.max(start, this.total - this.ring.length);
    const out = new Float32Array(Math.max(0, end - from));
    for (let i = 0; i < out.length; i++) out[i] = this.ring[(from + i) % this.ring.length];
    return out;
  }

  /** Starts a clip at `start` with what the rolling buffer still holds from there up to now. */
  private startClip(start: number): void {
    const head = this.read(start, this.total);
    this.clip = new Float32Array(Math.max(head.length * 2, this.ms(10_000)));
    this.clip.set(head);
    this.clipLength = head.length;
  }

  private append(frame: Float32Array): void {
    if (this.clipLength + frame.length > this.clip.length) {
      const grown = new Float32Array(Math.max(this.clip.length * 2, this.clipLength + frame.length));
      grown.set(this.clip.subarray(0, this.clipLength));
      this.clip = grown;
    }
    this.clip.set(frame, this.clipLength);
    this.clipLength += frame.length;
  }

  private trackNoise(frame: Float32Array): void {
    let sum = 0;
    for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
    const db = 20 * Math.log10(Math.sqrt(sum / frame.length) || 1e-6);
    this.noiseFloor = this.noiseFloor === null ? db : this.noiseFloor * 0.98 + db * 0.02;
  }
}

function round(value: number, digits: number): number {
  const f = 10 ** digits;
  return Math.round(value * f) / f;
}
