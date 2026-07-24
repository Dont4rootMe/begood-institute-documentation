/**
 * The two-tier analysis clock — the hook the whole product proposition rests on.
 *
 * LIGHT runs on a ~500ms debounce after any change: cheap enough to sit on every
 * keystroke. HEAVY runs only when the user asks for it (field blur, or the «Проверить»
 * button) and requests `['light', 'heavy']`, so an expensive check always carries a
 * current cheap one with it rather than mixing two ages of result.
 *
 * Three failure modes are designed against explicitly, because each of them shows up on
 * stage as "the AI is wrong" rather than as "the client raced itself":
 *
 *   1. **Out-of-order responses.** Two light checks in flight, the older lands second,
 *      and the score jumps back to a value the doctor already fixed. Every request
 *      carries a sequence number and an `AbortController`; a response older than the
 *      one already applied is dropped on the floor.
 *   2. **A right answer to a stale question.** The response is the newest one, but the
 *      user typed while it was in flight, so it describes text that no longer exists.
 *      It is still shown — it is the best information available — but its tiers are
 *      downgraded to `stale`, so the UI marks it instead of claiming freshness.
 *   3. **Light stomping heavy.** A keystroke during an expensive check would abort it if
 *      the two shared one slot. They get one slot each: light supersedes light, heavy
 *      supersedes heavy.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { analyze, isAbortError } from '../api';
import type { Report, TierId, TierInfo } from '../types';
import { contentHash, type Values } from './protocolModel';

/** Long enough to skip the middle of a word, short enough that the sidebar feels live. */
export const LIGHT_DEBOUNCE_MS = 500;

export interface UseDebouncedAnalysisOptions {
  /** The protocol the report should be persisted against, or null to analyse without
   *  storing (an unsaved document is still worth checking). */
  protocolId: string | null;
  /** Called with every report this hook decides to adopt. */
  onReport?: (report: Report) => void;
  /** Called for real failures only — an aborted request is never an error. */
  onError?: (error: unknown) => void;
  delayMs?: number;
  /** Тумблер «реальное решение»: прокидывается в запрос. Читается на момент вызова, а не
   *  замыкается, поэтому переключение действует уже на следующую проверку. */
  realEngines?: boolean;
}

export interface AnalysisController {
  /** The most recent adopted report, or null before the first one lands. */
  report: Report | null;
  /** Any tier is in flight. */
  running: boolean;
  /** Alias of `running`, for call sites that read better this way. */
  isAnalyzing: boolean;
  /** The expensive tier specifically is in flight — worth its own indicator, since it
   *  is the one the user waits for after pressing «Проверить». */
  heavyPending: boolean;
  error: unknown;
  /** Debounced light check. Call on every value change. */
  schedule: (values: Values) => void;
  /** Immediate light+heavy check. Call on blur and on «Проверить». */
  runFull: (values: Values) => void;
  /** Alias of `runFull`. */
  runHeavy: (values: Values) => void;
  /** Drop the pending debounce and abort anything in flight. */
  cancel: () => void;
}

type TierSlot = 'light' | 'heavy';

/** Downgrade `fresh` to `stale`, leaving `error` alone — a tier that failed did not
 *  merely go out of date, and flattening the two would hide the failure. */
function staleTier(info: TierInfo | null): TierInfo | null {
  if (info === null) return null;
  return info.status === 'fresh' ? { ...info, status: 'stale' } : info;
}

/**
 * Re-label a report whose input has already been edited.
 *
 * The server marked these tiers fresh, and it was right when it did: it compared
 * against the values we sent, which were current at send time. Only the client knows
 * the user kept typing. Returning the same object when nothing needed changing keeps
 * the caller's identity checks meaningful.
 */
function markStale(report: Report): Report {
  const light = staleTier(report.tiers.light);
  const heavy = staleTier(report.tiers.heavy);
  if (light === report.tiers.light && heavy === report.tiers.heavy) return report;
  return { ...report, tiers: { light: light as TierInfo, heavy } };
}

export function useDebouncedAnalysis(
  options: UseDebouncedAnalysisOptions,
): AnalysisController {
  const { protocolId, onReport, onError, delayMs = LIGHT_DEBOUNCE_MS, realEngines = false } = options;

  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [lightRunning, setLightRunning] = useState(false);
  const [heavyRunning, setHeavyRunning] = useState(false);

  // Callbacks and the protocol id are read through refs so that `run` can be created
  // once and never again. A `run` that changed identity every render would re-arm the
  // debounce on every keystroke, which is precisely the thing the debounce exists to
  // prevent.
  const onReportRef = useRef(onReport);
  const onErrorRef = useRef(onError);
  const protocolIdRef = useRef(protocolId);
  const realEnginesRef = useRef(realEngines);
  onReportRef.current = onReport;
  onErrorRef.current = onError;
  protocolIdRef.current = protocolId;
  realEnginesRef.current = realEngines;

  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  /** Values waiting for the debounce to expire. Overwritten, never queued. */
  const pendingRef = useRef<Values | null>(null);
  /** The newest values the caller has shown us — the yardstick for "is this answer
   *  still about the current text?". */
  const latestValuesRef = useRef<Values | null>(null);
  /** Content hash of the last values we actually sent, so an unchanged document does
   *  not cost a request when the debounce fires twice over the same text. */
  const lastRequestedHashRef = useRef<string | null>(null);

  const controllersRef = useRef<Record<TierSlot, AbortController | null>>({
    light: null,
    heavy: null,
  });

  const seqRef = useRef(0);
  const appliedSeqRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const setSlotRunning = useCallback((slot: TierSlot, value: boolean) => {
    if (slot === 'heavy') setHeavyRunning(value);
    else setLightRunning(value);
  }, []);

  const run = useCallback(
    (tiers: TierId[], values: Values) => {
      const slot: TierSlot = tiers.includes('heavy') ? 'heavy' : 'light';

      // Supersede the previous request of the same kind. The abort is what makes an
      // out-of-order response impossible rather than merely unlikely.
      controllersRef.current[slot]?.abort();
      const controller = new AbortController();
      controllersRef.current[slot] = controller;

      const seq = seqRef.current + 1;
      seqRef.current = seq;

      const sentHash = contentHash(values);
      lastRequestedHashRef.current = sentHash;

      setSlotRunning(slot, true);

      analyze(
        {
          values,
          tiers,
          protocolId: protocolIdRef.current ?? undefined,
          realEngines: realEnginesRef.current,
        },
        controller.signal,
      )
        .then(({ report: fresh }) => {
          if (!mountedRef.current) return;
          // A newer answer already landed; this one describes older text by definition.
          if (seq < appliedSeqRef.current) return;
          appliedSeqRef.current = seq;

          const latest = latestValuesRef.current;
          const currentHash =
            latest === null || latest === values ? sentHash : contentHash(latest);
          const adopted = currentHash === sentHash ? fresh : markStale(fresh);

          setReport(adopted);
          setError(null);
          onReportRef.current?.(adopted);
        })
        .catch((err: unknown) => {
          // We aborted it ourselves; that is supersession working, not a failure.
          if (isAbortError(err)) return;
          if (!mountedRef.current) return;
          setError(err);
          onErrorRef.current?.(err);
        })
        .finally(() => {
          if (controllersRef.current[slot] === controller) {
            controllersRef.current[slot] = null;
          }
          if (mountedRef.current) setSlotRunning(slot, false);
        });
    },
    [setSlotRunning],
  );

  const schedule = useCallback(
    (values: Values) => {
      latestValuesRef.current = values;
      pendingRef.current = values;
      clearTimer();

      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        const pending = pendingRef.current;
        pendingRef.current = null;
        if (pending === null) return;

        // Typing a character and deleting it inside one debounce window leaves the text
        // exactly as it was analysed. Sending it again would cost a request and produce
        // a byte-identical report.
        if (contentHash(pending) === lastRequestedHashRef.current) return;

        run(['light'], pending);
      }, delayMs);
    },
    [clearTimer, delayMs, run],
  );

  const runFull = useCallback(
    (values: Values) => {
      latestValuesRef.current = values;
      // The heavy request carries the light tier with it, so a queued light check is
      // now redundant.
      clearTimer();
      pendingRef.current = null;
      // Never short-circuited on an unchanged hash: pressing «Проверить» is an explicit
      // instruction, and a button that silently does nothing reads as a broken button.
      run(['light', 'heavy'], values);
    },
    [clearTimer, run],
  );

  const cancel = useCallback(() => {
    clearTimer();
    pendingRef.current = null;
    controllersRef.current.light?.abort();
    controllersRef.current.heavy?.abort();
    controllersRef.current = { light: null, heavy: null };
    setLightRunning(false);
    setHeavyRunning(false);
  }, [clearTimer]);

  // Switching protocols discards everything in flight: a report that arrives for the
  // protocol the user just left would otherwise be painted over the one they opened.
  useEffect(() => {
    setReport(null);
    setError(null);
    latestValuesRef.current = null;
    lastRequestedHashRef.current = null;
    return () => {
      cancel();
    };
  }, [protocolId, cancel]);

  return useMemo<AnalysisController>(
    () => ({
      report,
      running: lightRunning || heavyRunning,
      isAnalyzing: lightRunning || heavyRunning,
      heavyPending: heavyRunning,
      error,
      schedule,
      runFull,
      runHeavy: runFull,
      cancel,
    }),
    [report, lightRunning, heavyRunning, error, schedule, runFull, cancel],
  );
}
