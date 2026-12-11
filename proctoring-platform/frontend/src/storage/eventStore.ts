
import type { AnalysisResult, EventStatus } from "../types/contracts";

export type UploadState = "pending" | "uploading" | "uploaded" | "retry-pending" | "failed";

export interface LocalEvent {
  eventId: string;
  sessionId: string;
  sequenceNumber: number;
  groupId: string;
  partIndex: number;
  isFinal: boolean;
  startedAt: string;
  endedAt: string;
  durationSeconds: number;
  speechSeconds: number;
  
  metadataJson: string;
  wav: Blob | null; 
  wavBytes: number;
  upload: UploadState;
  uploadAttempts: number;
  nextAttemptAt: number;
  lastError: string | null;
  status: EventStatus | null; 
  statusUpdatedAt: string | null;
  result: AnalysisResult | null;
  backendError: { code: string; message: string } | null;
  createdAtMs: number;
  /** Speaker verification of this clip against the candidate's enrolled voice (POST /voice/verify). Absent on
   *  events stored before voice verification existed. */
  voiceCheck?: VoiceCheck;
}

export type VoiceCheck =
  | { state: "pending" }
  | { state: "done"; valid: boolean; verified: boolean; status: VoiceStatus; reason: string; similarity: number | null;
      /** Absent on checks stored before the field existed. */ proctoringFlagged?: boolean }
  | { state: "error"; reason: string };

/** "no_speech": silence. "insufficient_speech": some speech, but too short to process. */
export type VoiceStatus = "registered" | "match" | "mismatch" | "inconclusive" | "multiple_speakers" | "insufficient_speech"
  | "unusable_audio" | "not_enrolled" | "no_speech";

const DB_NAME = "proctoring-poc";
const STORE = "events";

export class EventStore {
  private constructor(private readonly db: IDBDatabase) {}

  static open(factory: IDBFactory = indexedDB): Promise<EventStore> {
    return new Promise((resolve, reject) => {
      const request = factory.open(DB_NAME, 2);
      request.onupgradeneeded = (e) => {
        if (e.oldVersion < 1) {
          const store = request.result.createObjectStore(STORE, { keyPath: "eventId" });
          store.createIndex("sessionId", "sessionId");
        }
        if (e.oldVersion >= 1 && e.oldVersion < 2) {
          // v2 is audio-only: drop video clips that earlier versions kept in the browser.
          const cursorRequest = request.transaction!.objectStore(STORE).openCursor();
          cursorRequest.onsuccess = () => {
            const cursor = cursorRequest.result;
            if (!cursor) return;
            const record = cursor.value as Record<string, unknown>;
            if ("video" in record || "videoMimeType" in record || "videoStartedAt" in record) {
              delete record.video;
              delete record.videoMimeType;
              delete record.videoStartedAt;
              cursor.update(record);
            }
            cursor.continue();
          };
        }
      };
      request.onsuccess = () => resolve(new EventStore(request.result));
      request.onblocked = () => reject(new Error("Local storage (IndexedDB) is held by another open tab of this app - close it and reload."));
      request.onerror = () => reject(new Error(`Local storage (IndexedDB) unavailable: ${request.error?.message}`));
    });
  }

  put(event: LocalEvent): Promise<void> {
    return this.tx("readwrite", (s) => s.put(event)).then(() => undefined);
  }

  get(eventId: string): Promise<LocalEvent | undefined> {
    return this.tx("readonly", (s) => s.get(eventId)) as Promise<LocalEvent | undefined>;
  }

  
  /** Read-modify-write in ONE transaction, so concurrent updates (upload state, backend result, voice check)
   *  never overwrite each other's fields with a stale copy. */
  update(eventId: string, change: (e: LocalEvent) => Partial<LocalEvent>): Promise<LocalEvent | undefined> {
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction(STORE, "readwrite");
      const store = transaction.objectStore(STORE);
      let next: LocalEvent | undefined;
      const read = store.get(eventId);
      read.onsuccess = () => {
        const current = read.result as LocalEvent | undefined;
        if (!current) return;
        next = { ...current, ...change(current) };
        store.put(next);
      };
      transaction.oncomplete = () => resolve(next);
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  }

  async listBySession(sessionId: string): Promise<LocalEvent[]> {
    const all = (await this.tx("readonly", (s) => s.index("sessionId").getAll(sessionId))) as LocalEvent[];
    return all.sort((a, b) => a.sequenceNumber - b.sequenceNumber);
  }

  async listAll(): Promise<LocalEvent[]> {
    return (await this.tx("readonly", (s) => s.getAll())) as LocalEvent[];
  }

  
  async deleteOlderThan(cutoffMs: number): Promise<number> {
    const old = (await this.listAll()).filter((e) => e.createdAtMs < cutoffMs);
    for (const e of old) await this.tx("readwrite", (s) => s.delete(e.eventId));
    return old.length;
  }

  close(): void {
    this.db.close();
  }

  private tx(mode: IDBTransactionMode, run: (store: IDBObjectStore) => IDBRequest): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction(STORE, mode);
      const request = run(transaction.objectStore(STORE));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  }
}
