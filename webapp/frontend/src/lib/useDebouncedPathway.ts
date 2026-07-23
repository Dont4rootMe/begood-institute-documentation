/**
 * The clinical-path clock for «Ассистент врача».
 *
 * The pathway analogue of {@link useDebouncedAnalysis}: it lays the K29 graph over the
 * live form values on a ~500ms debounce, so the stepper on the right tracks the doctor's
 * typing without a request per keystroke. It carries the same two race defences that the
 * supervisor's analysis clock does, because the same failure looks on stage like "the
 * assistant is confused" rather than "the client raced itself":
 *
 *   1. **Out-of-order responses.** Two recomputes in flight, the older lands second, and
 *      the panel snaps back to a state the doctor already moved past. Every request
 *      carries a sequence number and an `AbortController`; a response older than the one
 *      already applied is dropped.
 *   2. **A byte-identical re-request.** Typing a character and deleting it inside one
 *      debounce window leaves the values exactly as last computed, so the content hash is
 *      compared and an unchanged document costs no request.
 *
 * Unlike the analysis clock there is a single slot — the pathway call is one cheap tier,
 * not two — so the bookkeeping is a subset of that hook's.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { analyzePathway, isAbortError } from '../api';
import type { PathwayState } from '../types/pathway';
import { contentHash, type Values } from './protocolModel';

/** Same cadence as the light analysis tier: past the middle of a word, still live. */
export const PATHWAY_DEBOUNCE_MS = 500;

export interface UseDebouncedPathwayOptions {
  /** Called with every pathway state this hook decides to adopt. */
  onState?: (state: PathwayState) => void;
  /** Called for real failures only — an aborted request is never an error. */
  onError?: (error: unknown) => void;
  delayMs?: number;
}

export interface PathwayController {
  /** The most recent adopted state, or null before the first one lands. */
  pathway: PathwayState | null;
  /** A recompute is in flight (first analysis, or a debounced re-analysis). */
  loading: boolean;
  error: unknown;
  /** Debounced recompute. Call on every value change. */
  schedule: (values: Values) => void;
  /** Immediate recompute, skipping the debounce. Call on first mount. */
  runNow: (values: Values) => void;
  /** Drop the pending debounce and abort anything in flight. */
  cancel: () => void;
}

export function useDebouncedPathway(
  options: UseDebouncedPathwayOptions = {},
): PathwayController {
  const { onState, onError, delayMs = PATHWAY_DEBOUNCE_MS } = options;

  const [pathway, setPathway] = useState<PathwayState | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  // Callbacks read through refs so `run` is created once — a `run` that changed identity
  // every render would re-arm the debounce on every keystroke.
  const onStateRef = useRef(onState);
  const onErrorRef = useRef(onError);
  onStateRef.current = onState;
  onErrorRef.current = onError;

  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingRef = useRef<Values | null>(null);
  const lastRequestedHashRef = useRef<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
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

  const run = useCallback((values: Values) => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;

    const seq = seqRef.current + 1;
    seqRef.current = seq;

    lastRequestedHashRef.current = contentHash(values);
    setLoading(true);

    analyzePathway(values, controller.signal)
      .then((state) => {
        if (!mountedRef.current) return;
        // A newer answer already landed; this one describes older text by definition.
        if (seq < appliedSeqRef.current) return;
        appliedSeqRef.current = seq;
        setPathway(state);
        setError(null);
        onStateRef.current?.(state);
      })
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        if (!mountedRef.current) return;
        setError(err);
        onErrorRef.current?.(err);
      })
      .finally(() => {
        if (controllerRef.current === controller) controllerRef.current = null;
        if (mountedRef.current) setLoading(false);
      });
  }, []);

  const schedule = useCallback(
    (values: Values) => {
      pendingRef.current = values;
      clearTimer();
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        const pending = pendingRef.current;
        pendingRef.current = null;
        if (pending === null) return;
        if (contentHash(pending) === lastRequestedHashRef.current) return;
        run(pending);
      }, delayMs);
    },
    [clearTimer, delayMs, run],
  );

  const runNow = useCallback(
    (values: Values) => {
      clearTimer();
      pendingRef.current = null;
      run(values);
    },
    [clearTimer, run],
  );

  const cancel = useCallback(() => {
    clearTimer();
    pendingRef.current = null;
    controllerRef.current?.abort();
    controllerRef.current = null;
    setLoading(false);
  }, [clearTimer]);

  return useMemo<PathwayController>(
    () => ({ pathway, loading, error, schedule, runNow, cancel }),
    [pathway, loading, error, schedule, runNow, cancel],
  );
}
