/**
 * A generic snapshot undo/redo stack.
 *
 * Snapshots, not a command log. A protocol is a few kilobytes of strings, edits share
 * structure via `protocolModel` (an untouched medications table is the same array in
 * every snapshot), and an undo that restores a whole document can never drift out of
 * sync with the document the way an inverse-operation log can. For a form editor that
 * trade is not close.
 *
 * The stack carries `present`, so a caller can hold the whole thing in one ref and read
 * the restored document straight off the result of `undo`. `undo` and `redo` also accept
 * the current value explicitly, for callers that own the present themselves and may have
 * moved on since the last push.
 */

/** Maximum number of snapshots kept in each direction. Deep enough that no realistic
 *  editing session hits it, shallow enough that a long one cannot grow without bound. */
export const HISTORY_LIMIT = 100;

/** Past and future are ordered oldest -> newest; the top of the undo stack is the LAST
 *  element of `past`. */
export interface History<T> {
  past: readonly T[];
  present: T;
  future: readonly T[];
}

/** A fresh stack holding one snapshot and nothing to undo. */
export function createHistory<T>(present: T): History<T> {
  return { past: [], present, future: [] };
}

/** Alias of `createHistory`, for callers that read the stack as "empty at this value". */
export const empty = createHistory;

/**
 * Record a new snapshot.
 *
 * An unchanged value is dropped rather than recorded, which is what makes the undo
 * stack match what the user thinks they did: `protocolModel` returns the same reference
 * for a no-op edit, so re-selecting an already-selected option adds nothing to press
 * Ctrl+Z through.
 *
 * A new edit clears the redo stack — the standard branch-discarding model. Keeping a
 * redo that belongs to an abandoned branch is how "redo" starts pasting text the doctor
 * never wrote.
 */
export function pushHistory<T>(history: History<T>, value: T): History<T> {
  if (value === history.present) return history;

  const past = [...history.past, history.present];

  return {
    // Trim from the FRONT: the oldest snapshot is the one worth losing.
    past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
    present: value,
    future: [],
  };
}

/** Alias of `pushHistory`. */
export const push = pushHistory;

/** True when there is a snapshot to go back to. */
export function canUndo<T>(history: History<T>): boolean {
  return history.past.length > 0;
}

/** True when there is a snapshot to go forward to. */
export function canRedo<T>(history: History<T>): boolean {
  return history.future.length > 0;
}

/**
 * Step back one snapshot.
 *
 * `current` is optional and defaults to `history.present`. Passing it matters when the
 * caller owns the present and has changed it without pushing — the value that lands on
 * the redo stack is then what is actually on screen, not the last thing recorded.
 *
 * Returns the same stack when there is nothing to undo, so the caller's identity check
 * stops a pointless re-render.
 */
export function undo<T>(history: History<T>, current?: T): History<T> {
  if (history.past.length === 0) return history;

  const present = current === undefined ? history.present : current;
  const previous = history.past[history.past.length - 1];
  const future = [present, ...history.future];

  return {
    past: history.past.slice(0, -1),
    present: previous,
    future: future.length > HISTORY_LIMIT ? future.slice(0, HISTORY_LIMIT) : future,
  };
}

/** Step forward one snapshot. Mirror of `undo`, including the optional `current`. */
export function redo<T>(history: History<T>, current?: T): History<T> {
  if (history.future.length === 0) return history;

  const present = current === undefined ? history.present : current;
  const past = [...history.past, present];

  return {
    past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
    present: history.future[0],
    future: history.future.slice(1),
  };
}
