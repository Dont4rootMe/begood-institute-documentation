/**
 * Debounced persistence for the open protocol.
 *
 * Four decisions carry this hook, and each of them is a bug that would otherwise be
 * found on stage rather than in review:
 *
 *   1. **The pending record is OVERWRITTEN, not queued.** Fifty rapid keystrokes must
 *      collapse into one PUT. A queue would faithfully replay all fifty, each one
 *      carrying the concurrency token the previous one just invalidated.
 *   2. **A pending record SNAPSHOTS its own target** — protocol id and values together
 *      — instead of re-reading "the current protocol" when the timer fires. Without
 *      that, a save scheduled while editing protocol A lands on protocol B after the
 *      user navigates, and silently overwrites it.
 *   3. **Saves are serialised.** Never two PUTs to one protocol in flight, because the
 *      second would carry a token the first has already superseded and come back 409 —
 *      a conflict the app manufactured against itself.
 *   4. **Saves are never aborted.** Supersession happens by overwriting the pending
 *      record before a request starts, not by cancelling one in flight. An aborted PUT
 *      leaves the client unable to say whether the write landed, and "did my edit
 *      save?" is the one question this hook exists to answer.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { ApiError, isAbortError, saveProtocol } from '../api';
import type { SaveProtocolResponse } from '../types';
import type { Values } from './protocolModel';

/** Short enough that a pause between words persists the work, long enough that ordinary
 *  typing does not produce a request per character. */
export const AUTOSAVE_DEBOUNCE_MS = 300;

/**
 * What the user is told about their work:
 *   idle     — there are changes not yet written (or nothing has happened yet)
 *   saving   — a request is in flight
 *   saved    — everything on screen is on disk
 *   error    — the write failed and will be retried
 *   conflict — 409: the protocol changed elsewhere; this client cannot resolve it alone
 */
export type SaveStatus = 'idle' | 'saving' | 'saved' | 'error' | 'conflict';

/** A save waiting to happen, carrying its own destination. See decision 2 above. */
interface PendingSave {
  protocolId: string;
  values: Values;
}

export interface UseAutosaveOptions {
  /** The protocol being edited, or null on a screen that edits nothing. */
  protocolId: string | null;
  /** The concurrency token last received for that protocol. */
  updatedAt: string | null;
  onSaved?: (response: SaveProtocolResponse) => void;
  onError?: (error: unknown) => void;
  delayMs?: number;
}

export interface AutosaveController {
  status: SaveStatus;
  /** True while an edit is waiting to be written or is being written. Drives the
   *  "unsaved changes" guard on page unload. */
  hasPendingChanges: boolean;
  /** Token of the last successful save — a timestamp fit to show next to «Сохранено». */
  lastSavedAt: string | null;
  /** Record an edit and start the debounce. */
  schedule: (values: Values) => void;
  /** Write anything outstanding right now. Await it before navigating away. */
  flushNow: () => Promise<void>;
  /** Discard the pending edit without writing it. For after a conflict, when the
   *  document on screen is known to be based on a stale read. */
  cancel: () => void;
}

/** Attempts one `flushNow` will make before giving up, so a permanently failing save
 *  cannot spin. Two is enough to cover "a newer edit arrived while we were saving". */
const MAX_FLUSH_ATTEMPTS = 3;

export function useAutosave(options: UseAutosaveOptions): AutosaveController {
  const { protocolId, updatedAt, onSaved, onError, delayMs = AUTOSAVE_DEBOUNCE_MS } = options;

  const [status, setStatus] = useState<SaveStatus>('idle');
  const [hasPendingChanges, setHasPendingChanges] = useState(false);
  const [lastSavedAt, setLastSavedAt] = useState<string | null>(null);

  const onSavedRef = useRef(onSaved);
  const onErrorRef = useRef(onError);
  const protocolIdRef = useRef(protocolId);
  onSavedRef.current = onSaved;
  onErrorRef.current = onError;
  protocolIdRef.current = protocolId;

  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingRef = useRef<PendingSave | null>(null);
  const inFlightRef = useRef<Promise<void> | null>(null);

  /**
   * Concurrency tokens keyed BY PROTOCOL ID rather than held as a single value.
   *
   * A flush triggered by leaving protocol A resolves asynchronously, and by the time it
   * reads a token the props may already describe protocol B. Keying by id makes that
   * race unrepresentable: a save for A can only ever pick up A's token.
   */
  const tokensRef = useRef<Map<string, string>>(new Map());

  /** The last values successfully written, and where. Lets an identical re-save be
   *  skipped outright — `protocolModel` shares references, so this costs one compare. */
  const lastSavedRef = useRef<PendingSave | null>(null);

  useEffect(() => {
    if (protocolId !== null && updatedAt !== null) {
      tokensRef.current.set(protocolId, updatedAt);
    }
  }, [protocolId, updatedAt]);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const clearPendingIfUnchanged = useCallback((pending: PendingSave) => {
    // Only clear when nothing newer arrived while the request was in flight; otherwise
    // the edit made during the save would be dropped.
    if (pendingRef.current === pending) {
      pendingRef.current = null;
      setHasPendingChanges(false);
    }
  }, []);

  /** Perform one save. Never rejects — every outcome is reported through `status` and
   *  `onError`, so callers can await it without a try/catch of their own. */
  const performSave = useCallback(
    async (pending: PendingSave): Promise<void> => {
      const token = tokensRef.current.get(pending.protocolId);
      if (token === undefined) {
        // The protocol has not finished loading, so there is no token to write against.
        // The edit stays pending and the next flush picks it up.
        return;
      }

      const last = lastSavedRef.current;
      if (last !== null && last.protocolId === pending.protocolId && last.values === pending.values) {
        clearPendingIfUnchanged(pending);
        setStatus('saved');
        return;
      }

      setStatus('saving');

      try {
        const response = await saveProtocol(pending.protocolId, pending.values, token);
        tokensRef.current.set(pending.protocolId, response.updated_at);
        lastSavedRef.current = pending;
        clearPendingIfUnchanged(pending);
        setStatus('saved');
        setLastSavedAt(response.updated_at);
        onSavedRef.current?.(response);
      } catch (err: unknown) {
        if (isAbortError(err)) return;

        if (err instanceof ApiError && err.isConflict) {
          // Retrying carries the same stale token and 409s again, forever. The document
          // on screen is based on a read that is now known to be out of date, so the
          // only honest resolution is a reload — which the server's message asks for.
          clearPendingIfUnchanged(pending);
          setStatus('conflict');
        } else {
          // Transient by assumption (offline, backend restarting). The pending record is
          // deliberately kept so the next flush retries it.
          setStatus('error');
        }
        onErrorRef.current?.(err);
      }
    },
    [clearPendingIfUnchanged],
  );

  const flushNow = useCallback(async (): Promise<void> => {
    clearTimer();

    for (let attempt = 0; attempt < MAX_FLUSH_ATTEMPTS; attempt += 1) {
      const inFlight = inFlightRef.current;
      if (inFlight !== null) {
        await inFlight;
        continue;
      }

      const pending = pendingRef.current;
      if (pending === null) return;

      const promise = performSave(pending);
      inFlightRef.current = promise;
      try {
        await promise;
      } finally {
        if (inFlightRef.current === promise) inFlightRef.current = null;
      }

      // The record we just tried is still pending, so the save failed. Looping would
      // hammer a backend that is already refusing us.
      if (pendingRef.current === pending) return;
    }
  }, [clearTimer, performSave]);

  const schedule = useCallback(
    (values: Values) => {
      const id = protocolIdRef.current;
      // Nothing to save into: the landing screen, or a protocol still loading. The
      // caller's state is unaffected — this only declines to persist.
      if (id === null) return;

      pendingRef.current = { protocolId: id, values };
      setHasPendingChanges(true);
      setStatus((current) => (current === 'saved' ? 'idle' : current));

      clearTimer();
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        void flushNow();
      }, delayMs);
    },
    [clearTimer, delayMs, flushNow],
  );

  const cancel = useCallback(() => {
    clearTimer();
    pendingRef.current = null;
    setHasPendingChanges(false);
  }, [clearTimer]);

  /**
   * Last-chance save when the tab is backgrounded or closed.
   *
   * `visibilitychange -> hidden` is the event to use, not `beforeunload`: it is the only
   * one mobile browsers reliably fire before discarding a page, and it also covers the
   * ordinary case of switching tabs mid-sentence.
   *
   * `navigator.sendBeacon` is NOT used here, despite being the usual instrument, because
   * it can only issue a POST and `PUT /api/protocols/{id}` is the pinned contract — a
   * beacon would arrive as a 405 and be silently discarded, which is worse than the
   * problem it solves: it looks like it works and never does. The real defence against
   * a teardown mid-save is App's `beforeunload` guard, which asks the user to confirm
   * while `hasPendingChanges` is true.
   */
  useEffect(() => {
    const onHide = () => {
      if (document.visibilityState === 'hidden') void flushNow();
    };
    const onPageHide = () => {
      void flushNow();
    };

    document.addEventListener('visibilitychange', onHide);
    window.addEventListener('pagehide', onPageHide);
    return () => {
      document.removeEventListener('visibilitychange', onHide);
      window.removeEventListener('pagehide', onPageHide);
    };
  }, [flushNow]);

  /**
   * Leaving a protocol — by navigation or by unmount — flushes rather than discards.
   *
   * Safe precisely because the pending record carries its own protocol id: this fires
   * with the OLD id still in `pendingRef`, and the token map is keyed by id, so the
   * write lands where it was meant to even though the props have already moved on.
   */
  useEffect(() => {
    return () => {
      clearTimer();
      if (pendingRef.current !== null) void flushNow();
    };
  }, [protocolId, clearTimer, flushNow]);

  return useMemo<AutosaveController>(
    () => ({ status, hasPendingChanges, lastSavedAt, schedule, flushNow, cancel }),
    [status, hasPendingChanges, lastSavedAt, schedule, flushNow, cancel],
  );
}
