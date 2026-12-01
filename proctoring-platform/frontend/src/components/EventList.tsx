import { useEffect, useMemo } from "react";
import { describe } from "../recording/eventStatus";
import type { LocalEvent, VoiceCheck } from "../storage/eventStore";
import { formatClock } from "../utils/time";
import { ObservationList } from "./ObservationList";

function useObjectUrl(blob: Blob | null): string | null {
  const url = useMemo(() => (blob ? URL.createObjectURL(blob) : null), [blob]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  return url;
}

const voiceLabel: Record<string, [string, string]> = {
  registered: ["Voice: registered as the enrolled voice", "neutral"],
  match: ["Voice: matches enrolled voice", "ok"],
  mismatch: ["Voice: does NOT match enrolled voice", "error"],
  inconclusive: ["Voice: inconclusive", "neutral"],
  multiple_speakers: ["Voice: more than one voice", "error"],
  no_speech: ["Voice: no speech to verify", "neutral"],
  insufficient_speech: ["Voice: not enough speech to verify", "neutral"],
};

/** Result of comparing this clip with the candidate's enrolled voice (POST /voice/verify). */
function VoiceBadge({ check }: { check?: VoiceCheck }) {
  if (!check) return null;
  if (check.state === "pending") return <div className="voice"><span className="badge busy">Voice: checking…</span></div>;
  if (check.state === "error") return <div className="voice"><span className="badge warn">Voice: check failed</span> <span className="small">{check.reason}</span></div>;
  const [label, tone] = voiceLabel[check.status] ?? [`Voice: ${check.status}`, "neutral"];
  return (
    <div className="voice">
      <span className={`badge ${tone}`}>{label}</span>{" "}
      <span className="small">{check.reason}</span>
    </div>
  );
}

function EventRow({ event, now, onRetry }: { event: LocalEvent; now: number; onRetry: (id: string) => void }) {
  const info = describe(event, now);
  const audioUrl = useObjectUrl(event.wav);
  const transcript = event.result?.transcription;
  return (
    <li className="event">
      <div className="event-head">
        <span className="time">Event {event.sequenceNumber + 1}</span>
        <span className="small">{formatClock(event.startedAt)} · {event.durationSeconds.toFixed(1)} s · speech {event.speechSeconds.toFixed(1)} s{event.partIndex > 0 ? ` · part ${event.partIndex + 1}` : ""}</span>
        <span className={`badge ${info.tone}`}>{info.label}</span>
        {info.analysis && <span className="small">({info.analysis})</span>}
        {(info.stage === "upload-failed" || info.stage === "retry-pending") && <button onClick={() => onRetry(event.eventId)}>Retry upload</button>}
      </div>
      {info.detail && <div className="small detail">{info.detail}</div>}
      <div className="playback">
        {audioUrl ? <audio src={audioUrl} controls preload="none" /> : <span className="small">Audio no longer kept in this browser</span>}
      </div>
      <VoiceBadge check={event.voiceCheck} />
      <ObservationList result={event.result} voiceCheck={event.voiceCheck} />
      {transcript?.available && transcript.text && <blockquote className="transcript">“{transcript.text}”</blockquote>}
    </li>
  );
}

export function EventList({ events, now, onRetry }: { events: LocalEvent[]; now: number; onRetry: (id: string) => void }) {
  if (events.length === 0) return <p className="small">No speech events yet. They are created automatically whenever speech is detected.</p>;
  return <ul className="events">{[...events].reverse().map((e) => <EventRow key={e.eventId} event={e} now={now} onRetry={onRetry} />)}</ul>;
}
