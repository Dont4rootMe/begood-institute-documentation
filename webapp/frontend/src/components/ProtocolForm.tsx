/**
 * The protocol form — schema-driven, top to bottom.
 *
 * The reference this case is modelled on shows a PDF. This is not a PDF: it is a live
 * HTML form the specialist edits, and the analysis runs against what they are typing.
 * Which is why this component knows no field ids at all. It walks
 * `data/form_schema.json` and renders one `FormField` per entry, so when the real ТЗ
 * arrives the only file that changes is the JSON.
 *
 * It also owns the mapping from the ANCHOR path space to the FIELD space: a defect
 * addresses `medications_list[1].dose`, and something has to turn that into "the dose
 * cell of row 1 of the medications table". `parseFieldPath` and `locateDefects` live
 * here, and both `Report` and `CriteriaSidebar` import them from here — this module
 * imports neither of them back, so the dependency stays one-way.
 */

import { useCallback, useMemo, useRef } from 'react';

import { locate } from '../lib/anchors';
import {
  addListItem,
  addTableRow,
  removeListItem,
  removeTableRow,
  setFieldValue,
  setListItem,
  setTableCell,
} from '../lib/protocolModel';
import type { Defect, Dictionary, FormFieldValue, FormSchema } from '../types';
import { FormField } from './FormField';
import './ProtocolForm.css';

type Values = Record<string, FormFieldValue>;

/* --- The anchor path space ------------------------------------------------- */

/**
 * An anchor's `field_id` broken into the three things a form needs to know.
 *
 *   "complaints_text"              -> { fieldId, index: null,  column: null   }
 *   "allergies[0]"                 -> { fieldId, index: 0,     column: null   }
 *   "medications_list[1].dose"     -> { fieldId, index: 1,     column: "dose" }
 */
export interface FieldPath {
  fieldId: string;
  /** Row of a table, or item of a list. Null for a scalar field. */
  index: number | null;
  /** Column of a table row. Null for lists and scalars. */
  column: string | null;
}

/** A defect together with where it points *right now*. */
export interface LocatedDefect {
  defect: Defect;
  /** Null when the defect has no anchor, or the path is malformed. */
  path: FieldPath | null;
  /** Character range in the CURRENT value, or null when the fragment is gone. */
  range: { start: number; end: number } | null;
  /** True when the form can actually take the user somewhere. False renders the jump
   *  affordance visibly disabled rather than dead. */
  jumpable: boolean;
}

/** A request from the sidebar: "take me to this defect". `seq` makes a repeat click on
 *  the same defect a new event rather than a no-op. */
export interface FocusRequest {
  defectId: string;
  seq: number;
}

/** What one field receives when it is the target of a `FocusRequest`. */
export interface FocusTarget {
  seq: number;
  defectId: string;
  path: FieldPath;
  range: { start: number; end: number } | null;
}

/**
 * A field id, optionally an index, optionally a column — and nothing else.
 *
 * This is a parser, not `anchors.resolvePath`: that one turns a path into a *value*,
 * this one turns it into *coordinates in the rendered form*. Anything the grammar does
 * not cover returns null, and the caller degrades to "no jump" — an engine that emits a
 * strange path must not be able to crash a render.
 */
const FIELD_PATH_RE = /^([A-Za-z_][\w-]*)(?:\[(\d+)\])?(?:\.([A-Za-z_][\w-]*))?$/;

export function parseFieldPath(raw: string): FieldPath | null {
  const match = FIELD_PATH_RE.exec(raw);
  if (!match) return null;

  const [, fieldId, rawIndex, column] = match;
  const index = rawIndex === undefined ? null : Number(rawIndex);

  // A column without a row ("medications_list.dose") addresses nothing: table values
  // are arrays of rows, so there is no such cell to point at.
  if (column !== undefined && index === null) return null;

  return { fieldId, index, column: column ?? null };
}

/**
 * Resolve every defect against the values as they stand, keyed by defect id.
 *
 * Recomputed whenever the text or the report changes, which is exactly what makes a
 * highlight follow an edit instead of pointing at where the words used to be.
 *
 * `knownFieldIds` — the ids the form schema actually renders — is what separates "this
 * anchor is stale" from "this anchor names a field that does not exist in this form".
 * Both end up unjumpable, but only the second one would otherwise be a click that
 * silently does nothing.
 */
export function locateDefects(
  defects: readonly Defect[],
  values: Values,
  knownFieldIds?: ReadonlySet<string>,
): Map<string, LocatedDefect> {
  const result = new Map<string, LocatedDefect>();

  for (const defect of defects) {
    const path = defect.anchor === null ? null : parseFieldPath(defect.anchor.field_id);
    const located = defect.anchor === null ? null : locate(values, defect.anchor);
    const range = located === null ? null : { start: located.start, end: located.end };
    const fieldExists =
      path !== null && (knownFieldIds === undefined || knownFieldIds.has(path.fieldId));

    result.set(defect.id, { defect, path, range, jumpable: fieldExists });
  }

  return result;
}

/* --- The form -------------------------------------------------------------- */

/**
 * The callbacks a field mutates the document through.
 *
 * Every one of them goes through a `protocolModel` helper rather than a hand-rolled
 * spread, because those helpers guarantee the two properties the app's fan-out depends
 * on: a no-op edit returns the *same* object (so blurring a field does not trigger a
 * save and a re-analysis), and an edit shares structure with its input.
 *
 * They are also reference-stable, and they read the current document from a ref rather
 * than closing over it. A callback that closed over `values` would be recreated on
 * every keystroke, and two edits landing in the same tick would drop the first.
 */
export interface FieldActions {
  setValue: (fieldId: string, next: string) => void;
  setListItem: (fieldId: string, index: number, next: string) => void;
  addListItem: (fieldId: string) => void;
  removeListItem: (fieldId: string, index: number) => void;
  setTableCell: (fieldId: string, index: number, column: string, next: string) => void;
  addTableRow: (fieldId: string) => void;
  removeTableRow: (fieldId: string, index: number) => void;
}

/** One shared empty array, so a clean field's `defects` prop keeps a stable identity. */
const EMPTY_DEFECTS: LocatedDefect[] = [];

export interface ProtocolFormProps {
  schema: FormSchema;
  values: Values;
  dictionary: Dictionary;
  /** Every defect, already resolved against `values` by the report screen. */
  located: ReadonlyMap<string, LocatedDefect>;
  focusRequest: FocusRequest | null;
  activeDefectId: string | null;
  onChange: (next: Values) => void;
  /** Blur runs the heavy tier. Wired to every control, not just textareas. */
  onFieldBlur?: (() => void) | undefined;
}

export function ProtocolForm({
  schema,
  values,
  dictionary,
  located,
  focusRequest,
  activeDefectId,
  onChange,
  onFieldBlur,
}: ProtocolFormProps) {
  const valuesRef = useRef(values);
  valuesRef.current = values;

  const emit = useCallback(
    (next: Values) => {
      // The helpers return the input unchanged for a no-op, so this identity check is
      // what stops a pointless save-and-reanalyse cycle at the source.
      if (next !== valuesRef.current) onChange(next);
    },
    [onChange],
  );

  const actions = useMemo<FieldActions>(
    () => ({
      setValue: (fieldId, next) => emit(setFieldValue(valuesRef.current, fieldId, next)),
      setListItem: (fieldId, index, next) =>
        emit(setListItem(valuesRef.current, fieldId, index, next)),
      addListItem: (fieldId) => emit(addListItem(valuesRef.current, fieldId)),
      removeListItem: (fieldId, index) => emit(removeListItem(valuesRef.current, fieldId, index)),
      setTableCell: (fieldId, index, column, next) =>
        emit(setTableCell(valuesRef.current, fieldId, index, column, next)),
      addTableRow: (fieldId) => emit(addTableRow(valuesRef.current, fieldId)),
      removeTableRow: (fieldId, index) => emit(removeTableRow(valuesRef.current, fieldId, index)),
    }),
    [emit],
  );

  /** Criterion label per id, so a field can show what it is graded under. */
  const criterionLabels = useMemo(() => {
    const map = new Map<string, string>();
    for (const criterion of dictionary.criteria) map.set(criterion.id, criterion.label);
    return map;
  }, [dictionary]);

  /** Defects grouped by the field they point at, in report order. A field that owns no
   *  findings gets an empty array and renders clean. */
  const defectsByField = useMemo(() => {
    const map = new Map<string, LocatedDefect[]>();
    for (const item of located.values()) {
      if (item.path === null) continue;
      const bucket = map.get(item.path.fieldId);
      if (bucket === undefined) map.set(item.path.fieldId, [item]);
      else bucket.push(item);
    }
    return map;
  }, [located]);

  /** The one field the current focus request points at, if any. */
  const focusTarget = useMemo<FocusTarget | null>(() => {
    if (focusRequest === null) return null;
    const item = located.get(focusRequest.defectId);
    if (item === undefined || item.path === null || !item.jumpable) return null;
    return {
      seq: focusRequest.seq,
      defectId: focusRequest.defectId,
      path: item.path,
      range: item.range,
    };
  }, [focusRequest, located]);

  return (
    <form
      className="protocol-form"
      // A protocol is saved continuously, so there is no submit. Swallowing the event
      // keeps Enter in a text input from reloading the page and losing the edit.
      onSubmit={(event) => event.preventDefault()}
      noValidate
    >
      {schema.sections.map((section) => (
        <section className="protocol-form__section" key={section.id} aria-labelledby={`section-${section.id}`}>
          <h2 className="caps protocol-form__section-title" id={`section-${section.id}`}>
            {section.title}
          </h2>

          <div className="protocol-form__fields">
            {section.fields.map((field) => (
              <FormField
                key={field.id}
                field={field}
                value={values[field.id]}
                criterionLabel={
                  field.criterion_id === undefined
                    ? null
                    : criterionLabels.get(field.criterion_id) ?? null
                }
                defects={defectsByField.get(field.id) ?? EMPTY_DEFECTS}
                focusTarget={focusTarget?.path.fieldId === field.id ? focusTarget : null}
                activeDefectId={activeDefectId}
                actions={actions}
                onBlur={onFieldBlur}
              />
            ))}
          </div>
        </section>
      ))}
    </form>
  );
}

export default ProtocolForm;
