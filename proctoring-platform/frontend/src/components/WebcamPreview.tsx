import { useEffect, useRef } from "react";
import type { DeviceState } from "../hooks/useExam";

const offText: Record<DeviceState, string> = {
  off: "Camera preview off", requesting: "Asking for camera permission…", on: "Camera preview off",
  denied: "Camera permission denied", unavailable: "No camera available", disconnected: "Camera disconnected",
};

/** Live preview only: the camera stream is never recorded, sampled or uploaded. */
export function WebcamPreview({ stream, camera }: { stream: MediaStream | null; camera: DeviceState }) {
  const video = useRef<HTMLVideoElement>(null);
  const live = camera === "on" && !!stream && stream.getVideoTracks().some((t) => t.readyState === "live");
  useEffect(() => {
    if (video.current) video.current.srcObject = live ? stream : null;
  }, [stream, live]);
  return (
    <div className="webcam">
      <video ref={video} autoPlay muted playsInline aria-label="Live camera preview" />
      {live ? <span className="webcam-tag">Live preview · not recorded</span> : <div className="webcam-off">{offText[camera]}</div>}
    </div>
  );
}
