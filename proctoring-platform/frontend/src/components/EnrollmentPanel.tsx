import { config } from "../config";
import { isValidEmail, type EnrollmentState } from "../hooks/useEnrollment";

interface Props {
  enrollment: EnrollmentState;
  /** false while an exam is starting/running: the email and voice cannot change mid-exam. */
  editable: boolean;
  onEmail(email: string): void;
  onCheck(): void;
  onRecord(): void;
  onStop(): void;
}

/** Step 1 of the exam: identify the candidate and check for their existing enrolled voice. */
export function EnrollmentPanel({ enrollment, editable, onEmail, onCheck, onRecord, onStop }: Props) {
  const { email, status, message, speaking } = enrollment;
  const busy = status === "checking" || status === "recording" || status === "submitting";
  const tone = status === "enrolled" ? "ok" : status === "error" ? "error" : message ? "warn" : "neutral";
  return (
    <section className="enrollment">
      <h2>Voice enrollment</h2>
      <form className="controls" onSubmit={(e) => { e.preventDefault(); onCheck(); }}>
        <label className="small">
          Email{" "}
          <input type="email" value={email} placeholder="you@example.com" autoComplete="email"
            disabled={!editable || busy} onChange={(e) => onEmail(e.target.value)} />
        </label>
        {status !== "enrolled" && (
          <button type="submit" disabled={!editable || busy || !isValidEmail(email)}>
            {status === "checking" ? "Checking…" : "Continue"}
          </button>
        )}
        {status === "enrolled" && <span className="badge ok">Voice enrolled</span>}
      </form>

      {status === "checking" && <p className="small">Checking whether a voice is already enrolled for this email…</p>}

      {(status === "not-enrolled" || status === "recording" || status === "submitting") && (
        <div className="enroll-step">
          <p className="small">
            Your voice is enrolled once for this email. Find a quiet place where nobody else is speaking, press
            <b> Record</b> and read this sentence aloud at a normal pace. Recording stops by itself when you stop speaking.
          </p>
          <blockquote className="sentence">{config.enrollmentSentence}</blockquote>
          <div className="controls">
            {status === "not-enrolled" && <button className="primary" disabled={!editable} onClick={onRecord}>Record</button>}
            {status === "recording" && <button onClick={onStop}>Done</button>}
            {status === "recording" && <span className={`speech ${speaking ? "on" : ""}`}>{speaking ? "● Recording your voice…" : "Listening - start reading"}</span>}
            {status === "submitting" && <span className="small">Checking your recording…</span>}
          </div>
        </div>
      )}

      {message && <p className={`small notice-${tone}`}>{message}</p>}
      {status === "error" && editable && <button onClick={onCheck}>Try again</button>}
    </section>
  );
}
