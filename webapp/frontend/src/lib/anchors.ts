/**
 * The client half of the anchor contract — the mirror of `protocol_quality/anchors.py`.
 *
 * An anchor carries BOTH character offsets and the quoted text, because the two fail in
 * opposite directions. Offsets are exact but go stale the instant the user types a
 * character above them. The quote survives editing but cannot say which occurrence it
 * meant. Carrying both is what makes graceful degradation possible:
 *
 *   1. trust the offsets, if the text there still slices to the quote;
 *   2. otherwise search for the quote, nearest to where the engine said it was;
 *   3. otherwise return null.
 *
 * Step 3 is the one that matters. Null makes the UI render the defect with no
 * highlight, which is honest. Any attempt to guess paints a red underline under words
 * the doctor never wrote — and in a tool whose whole proposition is "AI suggests, the
 * specialist decides", a highlight on innocent text costs more trust than a missing
 * highlight ever could.
 *
 * DOM-free and React-free on purpose: everything here is a pure function over plain
 * data, so it is unit-testable in a bare node environment.
 */

import type { Anchor, Defect, FormFieldValue, Severity } from '../types';

/** A protocol's values, keyed by form-schema field id. */
export type Values = Record<string, FormFieldValue>;

/* --- Paths ---------------------------------------------------------------- */

/**
 * One step of a field path after the head.
 *   `index` — a bracket subscript: `[0]` on a list field or a table field
 *   `key`   — a dotted column: `.dose` on a table row
 */
export type PathStep = { kind: 'index'; index: number } | { kind: 'key'; key: string };

/** A parsed `Anchor.field_id`: the field it addresses plus the walk into its value. */
export interface ParsedPath {
  fieldId: string;
  steps: PathStep[];
}

/** Head and dotted segments: anything that is not a separator or a bracket. */
const SEGMENT = /^[^.[\]]+/;

/**
 * Parse a field path, or return null if it is not well formed.
 *
 *   "complaints_text"              -> { fieldId: 'complaints_text', steps: [] }
 *   "allergies[0]"                 -> ... [index 0]
 *   "medications_list[1].dose"     -> ... [index 1, key 'dose']
 *
 * Returning null rather than throwing is deliberate: paths come from the engine and are
 * resolved during render, so a malformed one must degrade to "no highlight" instead of
 * taking the whole report down with it.
 */
export function parsePath(path: string): ParsedPath | null {
  if (typeof path !== 'string' || path.length === 0) return null;

  const head = SEGMENT.exec(path);
  if (head === null) return null;

  const fieldId = head[0];
  const steps: PathStep[] = [];
  let cursor = fieldId.length;

  while (cursor < path.length) {
    const char = path[cursor];

    if (char === '[') {
      const close = path.indexOf(']', cursor + 1);
      if (close === -1) return null;
      const inner = path.slice(cursor + 1, close);
      // Only non-negative decimal integers. `[-1]`, `[]` and `[0x1]` are malformed, not
      // clever addressing.
      if (!/^\d+$/.test(inner)) return null;
      steps.push({ kind: 'index', index: Number(inner) });
      cursor = close + 1;
      continue;
    }

    if (char === '.') {
      const segment = SEGMENT.exec(path.slice(cursor + 1));
      if (segment === null) return null;
      steps.push({ kind: 'key', key: segment[0] });
      cursor += 1 + segment[0].length;
      continue;
    }

    return null;
  }

  return { fieldId, steps };
}

/** True when `key` is the object's own property — never something inherited from
 *  `Object.prototype`, which would let a path like `medications_list[0].constructor`
 *  resolve to a function. */
function hasOwn(target: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(target, key);
}

/**
 * Resolve a field path down to the string it addresses, or null.
 *
 * Null means "there is nothing addressable here": the field was never filled in, the
 * row was deleted, the column does not exist, or the path is malformed. An EMPTY STRING
 * is a different answer — the value exists and happens to be blank — and callers must
 * check for `null` explicitly rather than for falsiness.
 */
export function resolvePath(values: Values, path: string): string | null {
  const parsed = parsePath(path);
  if (parsed === null) return null;
  if (values === null || typeof values !== 'object') return null;
  if (!hasOwn(values, parsed.fieldId)) return null;

  let current: unknown = values[parsed.fieldId];

  for (const step of parsed.steps) {
    if (step.kind === 'index') {
      if (!Array.isArray(current)) return null;
      if (step.index >= current.length) return null;
      current = current[step.index];
      continue;
    }

    // A dotted key only means anything on a table ROW, which is a plain object. Applying
    // one to an array is how `medications_list.dose` (a missing subscript) shows up.
    if (typeof current !== 'object' || current === null || Array.isArray(current)) return null;
    const row = current as Record<string, unknown>;
    if (!hasOwn(row, step.key)) return null;
    current = row[step.key];
  }

  return typeof current === 'string' ? current : null;
}

/* --- Locating ------------------------------------------------------------- */

/**
 * Where a defect's fragment actually sits in the text as it stands now.
 *
 * `source` records which rung of the ladder answered. It is not decoration: the UI can
 * treat a quote-recovered highlight more cautiously than an exact one, and when a
 * highlight looks wrong it is the first thing worth knowing.
 */
export interface LocatedSpan {
  start: number;
  end: number;
  source: 'offsets' | 'quote';
}

/**
 * Index of the occurrence of `needle` closest to `preferred`, or -1.
 *
 * Nearest, rather than first, because the anchor's original offset remains the best
 * evidence available about which occurrence the engine meant. When a doctor inserts a
 * sentence at the top of a field, every occurrence shifts by the same amount and the
 * one nearest the original offset is still the right one; taking the first would jump
 * the highlight to an earlier, unrelated mention. Ties go to the earlier occurrence so
 * the result is deterministic.
 */
function nearestOccurrence(text: string, needle: string, preferred: number): number {
  let best = -1;
  let bestDistance = Number.POSITIVE_INFINITY;

  for (let at = text.indexOf(needle); at !== -1; at = text.indexOf(needle, at + 1)) {
    const distance = Math.abs(at - preferred);
    if (distance < bestDistance) {
      best = at;
      bestDistance = distance;
    }
    // Occurrences are found left to right, so once we start moving away from
    // `preferred` no later one can be closer.
    if (at > preferred && best !== -1) break;
  }

  return best;
}

/**
 * Resolve an anchor against the current values.
 *
 * Returns null — meaning "show the defect, but do not highlight anything" — when the
 * field is gone, the value is empty, the quote is empty, or the quoted text is nowhere
 * to be found.
 */
export function locate(values: Values, anchor: Anchor | null | undefined): LocatedSpan | null {
  if (anchor === null || anchor === undefined) return null;

  const quote = anchor.quote;
  // An empty quote matches at index 0 of every string, so a fallback search would
  // "succeed" on any field at all and underline nothing at the start of the text.
  if (typeof quote !== 'string' || quote.length === 0) return null;

  const text = resolvePath(values, anchor.field_id);
  if (text === null || text.length === 0) return null;

  const { start, end } = anchor;
  const offsetsUsable =
    Number.isInteger(start) &&
    Number.isInteger(end) &&
    start >= 0 &&
    end <= text.length &&
    end - start === quote.length;

  // The offsets are only trusted when the text they select is still the quoted text.
  // Checking the range alone is the dangerous shape of this bug: the offsets stay in
  // bounds while the words under them change, and the highlight lands on innocent text.
  if (offsetsUsable && text.slice(start, end) === quote) {
    return { start, end, source: 'offsets' };
  }

  const found = nearestOccurrence(text, quote, Number.isInteger(start) ? start : 0);
  if (found === -1) return null;

  return { start: found, end: found + quote.length, source: 'quote' };
}

/* --- Segmenting ----------------------------------------------------------- */

/** A resolved highlight: a range of one field's text, and the defect that put it there. */
export interface HighlightSpan {
  start: number;
  end: number;
  defectId: string;
  severity: Severity;
}

/** One run of text with the set of spans covering it — empty for unhighlighted runs. */
export interface Segment {
  start: number;
  end: number;
  text: string;
  spans: HighlightSpan[];
}

/** Stable ordering: by start, then by end, then by defect id. Independent of the order
 *  the spans arrived in, so the same set always segments to the same result. */
function compareSpans(a: HighlightSpan, b: HighlightSpan): number {
  if (a.start !== b.start) return a.start - b.start;
  if (a.end !== b.end) return a.end - b.end;
  return a.defectId < b.defectId ? -1 : a.defectId > b.defectId ? 1 : 0;
}

/**
 * Split `text` into contiguous, non-overlapping runs for the highlight mirror.
 *
 * HTML cannot express two overlapping elements, and overlapping findings are the normal
 * case rather than an edge case: a missing dosage and a drug-interaction risk routinely
 * quote the same fragment. So the overlap becomes its own run carrying both defects, and
 * the mirror renders one `<mark>` per run.
 *
 * The result is always lossless — concatenating the runs reproduces `text` exactly —
 * because the mirror has to lay out the same glyphs as the textarea behind it. A single
 * dropped character shifts every line below it.
 *
 * Degenerate spans (zero-length, inverted, entirely outside the text) are dropped, and
 * spans reaching past the end are clamped.
 */
export function segment(text: string, spans: readonly HighlightSpan[]): Segment[] {
  if (typeof text !== 'string' || text.length === 0) return [];

  const usable: HighlightSpan[] = [];
  for (const span of spans) {
    if (!Number.isFinite(span.start) || !Number.isFinite(span.end)) continue;
    const start = Math.max(0, Math.trunc(span.start));
    const end = Math.min(text.length, Math.trunc(span.end));
    if (end <= start) continue;
    // Keep the caller's object when nothing needed clamping, so a consumer can compare
    // spans by identity against the list it passed in.
    usable.push(start === span.start && end === span.end ? span : { ...span, start, end });
  }

  if (usable.length === 0) {
    return [{ start: 0, end: text.length, text, spans: [] }];
  }

  usable.sort(compareSpans);

  // Every span edge is a cut. Because the cuts include all edges, each span either
  // covers a resulting run completely or does not touch it at all — which is what makes
  // the membership test below a simple containment check.
  const cuts = new Set<number>([0, text.length]);
  for (const span of usable) {
    cuts.add(span.start);
    cuts.add(span.end);
  }

  const boundaries = [...cuts].sort((a, b) => a - b);
  const segments: Segment[] = [];

  for (let i = 0; i < boundaries.length - 1; i += 1) {
    const start = boundaries[i];
    const end = boundaries[i + 1];
    if (end <= start) continue;

    const covering = usable.filter((span) => span.start <= start && span.end >= end);
    segments.push({ start, end, text: text.slice(start, end), spans: covering });
  }

  return segments;
}

/* --- Report glue ---------------------------------------------------------- */

/**
 * Every highlight that belongs to one field, resolved against the current text.
 *
 * The bridge from a report to the mirror: pass a field id and the report's flat defect
 * list, get back the spans to paint. Defects whose anchor addresses another field, or
 * whose anchor no longer resolves, are simply absent — they are still shown in the
 * sidebar, just without a highlight.
 *
 * `activeDefectId` is not handled here on purpose; which chip is selected is view state,
 * and this module stays pure.
 */
export function spansForField(
  values: Values,
  defects: readonly Defect[],
  fieldId: string,
): HighlightSpan[] {
  const spans: HighlightSpan[] = [];

  for (const defect of defects) {
    const anchor = defect.anchor;
    if (anchor === null || anchor === undefined) continue;
    // Compare the parsed head rather than the raw string: `medications_list[1].dose`
    // belongs to the `medications_list` field.
    const parsed = parsePath(anchor.field_id);
    if (parsed === null || parsed.fieldId !== fieldId) continue;

    const located = locate(values, anchor);
    if (located === null) continue;

    spans.push({
      start: located.start,
      end: located.end,
      defectId: defect.id,
      severity: defect.severity,
    });
  }

  return spans;
}

/**
 * The exact value a defect's anchor points into, for the sub-field cases the mirror
 * cannot show: a table cell or a list item has its own little input, and highlighting
 * inside it needs the path resolved to that one string.
 */
export function anchoredText(values: Values, anchor: Anchor | null | undefined): string | null {
  if (anchor === null || anchor === undefined) return null;
  return resolvePath(values, anchor.field_id);
}
