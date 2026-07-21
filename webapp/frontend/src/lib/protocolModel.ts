/**
 * The protocol value model: immutable edits with a reference-identity guarantee.
 *
 * Every keystroke in this app fans out into three things — a re-render, a debounced
 * autosave and a debounced re-analysis. That fan-out is only affordable if the question
 * "did this actually change anything?" is answerable with `===` rather than a deep walk
 * of a document containing several tables.
 *
 * So every operation here obeys two rules:
 *
 *   1. **A no-op returns the input object.** Re-selecting the option that is already
 *      selected, or blurring a field without touching it, returns the very same
 *      reference — and the caller kills the redundant save, the phantom undo entry and
 *      the re-render with a single `if (next === prev) return`.
 *   2. **An edit shares structure with its input.** Typing into `complaints_text`
 *      leaves the `medications_list` array at the same reference, so a memoised table
 *      of eight medications does not re-render on every character typed into a textarea
 *      three sections above it.
 *
 * Nothing here imports React or touches the DOM.
 */

import type { FormFieldValue, FormSchema } from '../types';
import { parsePath } from './anchors';

/** A protocol's values, keyed by form-schema field id. */
export type Values = Record<string, FormFieldValue>;

/** One row of a table field: column id -> cell text. Rows are SPARSE — a column the
 *  user never filled in is simply absent, not present-and-empty. */
export type TableRow = Record<string, string>;

/* --- Equality ------------------------------------------------------------- */

/**
 * Structural equality for a field value.
 *
 * Identity is checked first and answers almost every call, because these values come
 * from this module and are shared aggressively. The structural walk exists for the one
 * case identity misses: a controlled component that rebuilds an array on every render
 * and hands back something equal but not identical. Without it, merely rendering a
 * table would look like an edit.
 */
function valuesEqual(a: FormFieldValue | undefined, b: FormFieldValue | undefined): boolean {
  if (a === b) return true;
  if (a === undefined || b === undefined) return false;
  if (!Array.isArray(a) || !Array.isArray(b)) return false;
  if (a.length !== b.length) return false;

  for (let i = 0; i < a.length; i += 1) {
    const left = a[i] as string | TableRow;
    const right = b[i] as string | TableRow;
    if (left === right) continue;
    if (typeof left === 'string' || typeof right === 'string') return false;
    if (!rowsEqual(left, right)) return false;
  }

  return true;
}

function rowsEqual(a: TableRow, b: TableRow): boolean {
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  return keys.every((key) => a[key] === b[key]);
}

/* --- Reading -------------------------------------------------------------- */

/** A field's value, or undefined when it has never been filled in. */
export function getFieldValue(values: Values, fieldId: string): FormFieldValue | undefined {
  return Object.prototype.hasOwnProperty.call(values, fieldId) ? values[fieldId] : undefined;
}

/** A list field's items — always an array, empty when the field is unset or not a list.
 *  Saves every caller the same three-line type narrowing. */
export function getListValue(values: Values, fieldId: string): string[] {
  const value = getFieldValue(values, fieldId);
  if (!Array.isArray(value)) return [];
  return value.every((item) => typeof item === 'string') ? (value as string[]) : [];
}

/** A table field's rows — always an array, empty when the field is unset or not a table. */
export function getTableValue(values: Values, fieldId: string): TableRow[] {
  const value = getFieldValue(values, fieldId);
  if (!Array.isArray(value)) return [];
  return value.every((item) => typeof item === 'object' && item !== null)
    ? (value as TableRow[])
    : [];
}

/** A scalar field's text — '' when the field is unset or holds a collection. */
export function getTextValue(values: Values, fieldId: string): string {
  const value = getFieldValue(values, fieldId);
  return typeof value === 'string' ? value : '';
}

/* --- Writing -------------------------------------------------------------- */

/**
 * Replace a whole field value.
 *
 * Setting a field that was never present to `''` IS a change: "never filled in" and
 * "explicitly cleared" mean the same thing to the engine, but only the second one
 * should be persisted, so it has to produce a new document.
 */
export function setFieldValue(values: Values, fieldId: string, next: FormFieldValue): Values {
  const present = Object.prototype.hasOwnProperty.call(values, fieldId);
  if (present && valuesEqual(values[fieldId], next)) return values;
  return { ...values, [fieldId]: next };
}

/* --- List fields ---------------------------------------------------------- */

/** Replace one item of a list field. Out-of-range indices and non-list fields are
 *  no-ops: a stale index arrives from a component that has not re-rendered since a row
 *  was removed, and growing the array to reach it would fabricate empty entries. */
export function setListItem(values: Values, fieldId: string, index: number, next: string): Values {
  const items = getFieldValue(values, fieldId);
  if (!Array.isArray(items)) return values;
  if (!Number.isInteger(index) || index < 0 || index >= items.length) return values;
  if (items[index] === next) return values;

  const updated = items.slice() as string[];
  updated[index] = next;
  return { ...values, [fieldId]: updated };
}

/** Append an item. The default empty string is the row the user is about to type into
 *  after pressing «добавить». Creates the list when the field has never been filled in. */
export function addListItem(values: Values, fieldId: string, item = ''): Values {
  const existing = getFieldValue(values, fieldId);
  if (existing !== undefined && !Array.isArray(existing)) return values;

  const items = (existing ?? []) as string[];
  return { ...values, [fieldId]: [...items, item] };
}

/** Remove an item by index. An index that is not there is a no-op. */
export function removeListItem(values: Values, fieldId: string, index: number): Values {
  const items = getFieldValue(values, fieldId);
  if (!Array.isArray(items)) return values;
  if (!Number.isInteger(index) || index < 0 || index >= items.length) return values;

  const updated = items.slice() as string[];
  updated.splice(index, 1);
  return { ...values, [fieldId]: updated };
}

/* --- Table fields --------------------------------------------------------- */

/**
 * Write one cell of a table field.
 *
 * Writing `''` over a column the row has never carried is a no-op — otherwise focusing
 * and blurring the empty dosage cell a defect is pointing at would create a key, and
 * merely *looking* at the flagged cell would start a save and a re-analysis. Writing
 * real text into that same absent column does add the key: rows are sparse by design.
 */
export function setTableCell(
  values: Values,
  fieldId: string,
  rowIndex: number,
  columnId: string,
  next: string,
): Values {
  const rows = getFieldValue(values, fieldId);
  if (!Array.isArray(rows)) return values;
  if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= rows.length) return values;

  const row = rows[rowIndex];
  if (typeof row !== 'object' || row === null) return values;
  if ((row[columnId] ?? '') === next) return values;

  const updatedRows = rows.slice() as TableRow[];
  updatedRows[rowIndex] = { ...(row as TableRow), [columnId]: next };
  return { ...values, [fieldId]: updatedRows };
}

/** Append a row. The default `{}` is an empty row — sparse, like every other row.
 *  Creates the table when the field has never been filled in. */
export function addTableRow(values: Values, fieldId: string, row: TableRow = {}): Values {
  const existing = getFieldValue(values, fieldId);
  if (existing !== undefined && !Array.isArray(existing)) return values;

  const rows = (existing ?? []) as TableRow[];
  return { ...values, [fieldId]: [...rows, row] };
}

/** Remove a row by index. An index that is not there is a no-op. */
export function removeTableRow(values: Values, fieldId: string, rowIndex: number): Values {
  const rows = getFieldValue(values, fieldId);
  if (!Array.isArray(rows)) return values;
  if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= rows.length) return values;

  const updated = rows.slice() as TableRow[];
  updated.splice(rowIndex, 1);
  return { ...values, [fieldId]: updated };
}

/* --- Path-addressed writes ------------------------------------------------ */

/**
 * Write a string through an anchor-style path — the same grammar `Anchor.field_id`
 * uses, so a defect can be acted on without the caller taking the path apart:
 *
 *   setField(values, 'complaints_text', '…')
 *   setField(values, 'allergies[0]', '…')
 *   setField(values, 'medications_list[1].dose', '5 мг')
 *
 * A malformed path, or one that addresses something that no longer exists, is a no-op
 * rather than an error — same reasoning as `locate` returning null: paths reach here
 * from the engine, and a bad one must not take an edit down with it.
 */
export function setField(values: Values, path: string, next: string): Values {
  const parsed = parsePath(path);
  if (parsed === null) return values;

  const { fieldId, steps } = parsed;

  if (steps.length === 0) {
    return setFieldValue(values, fieldId, next);
  }

  if (steps.length === 1 && steps[0].kind === 'index') {
    return setListItem(values, fieldId, steps[0].index, next);
  }

  if (steps.length === 2 && steps[0].kind === 'index' && steps[1].kind === 'key') {
    return setTableCell(values, fieldId, steps[0].index, steps[1].key, next);
  }

  // Deeper nesting is not expressible in the form schema: the six field types bottom
  // out at a table cell. A path that goes further describes a document we cannot have.
  return values;
}

/* --- Construction --------------------------------------------------------- */

/**
 * A blank document for a form schema: every field present, holding the empty value for
 * its type.
 *
 * Present-and-empty rather than absent, because an empty form is a form the doctor has
 * seen and left blank — and the analysis of "no medications prescribed" should not
 * depend on whether a key exists.
 */
export function emptyValues(formSchema: FormSchema): Values {
  const values: Values = {};

  for (const section of formSchema.sections) {
    for (const field of section.fields) {
      switch (field.type) {
        case 'list':
        case 'table':
          values[field.id] = [];
          break;
        case 'text':
        case 'textarea':
        case 'date':
        case 'select':
          values[field.id] = '';
          break;
      }
    }
  }

  return values;
}

/* --- Content hashing ------------------------------------------------------ */

/**
 * Canonical JSON: sorted keys, no insignificant whitespace.
 *
 * The same canonical form the backend builds with
 * `json.dumps(sort_keys=True, ensure_ascii=False, separators=(',', ':'))`, so that a
 * hash depends on the CONTENT and not on key order or on how the JSON was formatted.
 */
export function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value ?? null) ?? 'null';
  }

  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(',')}]`;
  }

  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).sort();
  return `{${keys.map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(',')}}`;
}

/** One 32-bit FNV-1a pass. `Math.imul` keeps the multiply in 32-bit integer space —
 *  plain `*` would silently promote to a double and lose the low bits. */
function fnv1a32(input: string, seed: number): number {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

/**
 * A stable fingerprint of a protocol's content.
 *
 * ⚠ THIS IS NOT THE SERVER'S `content_hash` AND MUST NEVER BE COMPARED TO IT. The
 * backend uses SHA-256 over the same canonical string; the browser's only SHA-256 is
 * `crypto.subtle`, which is async and unavailable on insecure origins — neither of
 * which a function called on every keystroke can accept. So this is a synchronous
 * 64-bit FNV-1a, and its single job is comparing two snapshots taken by THIS client:
 * "are the values I just got an answer for still the values on screen?"
 *
 * Freshness as the user sees it is decided by the server, which compares its own hash
 * and puts the verdict in `report.tiers[*].status`.
 */
export function contentHash(values: Values): string {
  const canonical = canonicalJson(values);
  // Two independently seeded passes, concatenated: one 32-bit hash collides noticeably
  // often across an editing session, and a false "unchanged" would drop a re-analysis.
  const low = fnv1a32(canonical, 0x811c9dc5);
  const high = fnv1a32(canonical, 0x9e3779b9);
  return low.toString(16).padStart(8, '0') + high.toString(16).padStart(8, '0');
}

/** True when two documents carry the same content. Identity first, so the common case
 *  costs one comparison; the hash only runs when the references genuinely differ. */
export function sameContent(a: Values, b: Values): boolean {
  return a === b || contentHash(a) === contentHash(b);
}
