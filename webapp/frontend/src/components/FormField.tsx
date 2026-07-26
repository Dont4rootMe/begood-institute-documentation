/**
 * One field of the protocol form — a switch over the six types the schema allows.
 *
 * Every control here is fully controlled: the value comes from the document above and
 * every keystroke goes straight back up. No local mirror of the text, ever. A local
 * copy would drift from the analysed document the first time an undo, an autosave
 * response or a jump-to-defect landed, and the whole product rests on the report and
 * the text describing the same thing.
 *
 * Mutations go through the `FieldActions` bundle rather than hand-rolled spreads, so a
 * no-op edit stays a no-op all the way up (see `protocolModel`).
 *
 * The field also carries its own findings: a severity chip, a coloured edge, the
 * messages underneath, and — for textareas — the inline highlight itself. For a list or
 * a table there is no inline highlighting to be had, so the flagged row or cell is
 * outlined instead. A defect nobody can see next to the text it is about is a defect
 * the specialist has to hunt for.
 */

import { memo, useEffect, useMemo, useRef, useState } from 'react';

import type {
  FormField as FormFieldDef,
  FormFieldValue,
  SelectOption,
  Severity,
  TableColumn,
} from '../types';
import type { HighlightSpan } from '../lib/anchors';
import { HighlightedTextarea, type HighlightedTextareaHandle } from './HighlightedTextarea';
import type { FieldActions, FocusTarget, LocatedDefect } from './ProtocolForm';

/** How long a jumped-to cell, list item or whole field stays outlined. */
const FLASH_MS = 1400;

/** Structural, rather than React's own ref type: the two have been renamed twice across
 *  React majors and this shape is the part that never changed. */
type TextareaHandleRef = { current: HighlightedTextareaHandle | null };

export interface FormFieldProps {
  field: FormFieldDef;
  /** Undefined means "never filled in", which renders exactly like empty. */
  value: FormFieldValue | undefined;
  /** Label of the criterion this field is graded under; null for header fields. */
  criterionLabel: string | null;
  defects: readonly LocatedDefect[];
  /** Non-null only when the sidebar is pointing at this field. */
  focusTarget: FocusTarget | null;
  activeDefectId: string | null;
  actions: FieldActions;
  onBlur?: (() => void) | undefined;
}

/* --- Value normalisation ---------------------------------------------------
 * Values arrive from JSON that a previous version of the schema — or an imported
 * file — may have shaped differently. A field renders empty rather than throwing.
 */

function asString(value: FormFieldValue | undefined): string {
  return typeof value === 'string' ? value : '';
}

function asList(value: FormFieldValue | undefined): string[] {
  if (!Array.isArray(value)) return [];
  return value.map((item) => (typeof item === 'string' ? item : ''));
}

function asTable(value: FormFieldValue | undefined): Array<Record<string, string>> {
  if (!Array.isArray(value)) return [];
  return value.map((row) =>
    row !== null && typeof row === 'object' ? (row as Record<string, string>) : {},
  );
}

/** The worst severity among a field's findings — what its edge is coloured by. */
function worstOf(defects: readonly LocatedDefect[]): Severity | null {
  if (defects.length === 0) return null;
  return defects.some((d) => d.defect.severity === 'красный') ? 'красный' : 'жёлтый';
}

/** The worst severity among the findings pointing at one row/cell of a list or table. */
function severityAt(
  defects: readonly LocatedDefect[],
  index: number,
  column: string | null,
): Severity | null {
  const hits = defects.filter(
    (d) => d.path !== null && d.path.index === index && d.path.column === column,
  );
  return worstOf(hits);
}

export const FormField = memo(function FormField({
  field,
  value,
  criterionLabel,
  defects,
  focusTarget,
  activeDefectId,
  actions,
  onBlur,
}: FormFieldProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HighlightedTextareaHandle | null>(null);
  /** `seq` of the focus request currently being flashed, or null. */
  const [flashSeq, setFlashSeq] = useState<number | null>(null);

  const controlId = `field-${field.id}`;
  const defectsId = `${controlId}__defects`;
  const worst = worstOf(defects);

  /**
   * Take the user to this field.
   *
   * Two separate motions, deliberately: the page scrolls the whole field into view, and
   * then the control draws attention to the exact fragment. Doing only the first leaves
   * the specialist reading a paragraph looking for the problem; doing only the second
   * flashes something off-screen.
   */
  useEffect(() => {
    if (focusTarget === null) return undefined;

    const root = rootRef.current;
    const reduceMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    root?.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'center' });

    if (field.type === 'textarea' && focusTarget.range !== null && textareaRef.current !== null) {
      // The textarea owns its own flash: it can select the exact characters, which no
      // outline on the box could express.
      textareaRef.current.focusSpan(focusTarget.range.start, focusTarget.range.end);
      return undefined;
    }

    setFlashSeq(focusTarget.seq);
    const timer = window.setTimeout(() => setFlashSeq(null), FLASH_MS);
    return () => window.clearTimeout(timer);
  }, [focusTarget, field.type]);

  const flashing = focusTarget !== null && flashSeq === focusTarget.seq;
  /** True when the flash targets this exact row/cell of a list or table. */
  const flashesAt = (index: number, column: string | null): boolean =>
    flashing &&
    focusTarget !== null &&
    focusTarget.path.index === index &&
    focusTarget.path.column === column;

  return (
    <div
      className="form-field"
      ref={rootRef}
      data-type={field.type}
      data-defect={worst ?? undefined}
      data-flash={flashing && focusTarget?.path.index === null ? 'true' : undefined}
    >
      <div className="form-field__head">
        <label className="form-field__label" htmlFor={controlId}>
          {field.label}
        </label>

        <div className="form-field__meta">
          {criterionLabel !== null && (
            <span className="caps form-field__criterion">{criterionLabel}</span>
          )}
          {worst !== null && (
            <span className="form-field__badge" data-severity={worst}>
              <span className="form-field__badge-dot" aria-hidden="true" />
              <span className="count" data-numeric>
                {defects.length}
              </span>
            </span>
          )}
        </div>
      </div>

      <FieldControl
        field={field}
        value={value}
        controlId={controlId}
        describedBy={defects.length > 0 ? defectsId : undefined}
        defects={defects}
        activeDefectId={activeDefectId}
        actions={actions}
        onBlur={onBlur}
        textareaRef={textareaRef}
        flashesAt={flashesAt}
      />

      {defects.length > 0 && (
        <ul className="form-field__defects" id={defectsId}>
          {defects.map((item) => (
            <li
              className="form-field__defect"
              key={item.defect.id}
              data-severity={item.defect.severity}
              data-active={item.defect.id === activeDefectId ? 'true' : undefined}
            >
              <span className="caps form-field__defect-code">{item.defect.code}</span>
              <span className="form-field__defect-body">
                <span className="form-field__defect-message">{item.defect.message}</span>
                {item.defect.fix_suggestion && (
                  <span className="form-field__defect-fix">
                    <span className="form-field__defect-fix-label">Как исправить:</span>{' '}
                    {item.defect.fix_suggestion}
                  </span>
                )}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
});

/* --- The six types ---------------------------------------------------------- */

interface FieldControlProps {
  field: FormFieldDef;
  value: FormFieldValue | undefined;
  controlId: string;
  describedBy: string | undefined;
  defects: readonly LocatedDefect[];
  activeDefectId: string | null;
  actions: FieldActions;
  onBlur: (() => void) | undefined;
  textareaRef: TextareaHandleRef;
  flashesAt: (index: number, column: string | null) => boolean;
}

function FieldControl({
  field,
  value,
  controlId,
  describedBy,
  defects,
  activeDefectId,
  actions,
  onBlur,
  textareaRef,
  flashesAt,
}: FieldControlProps) {
  switch (field.type) {
    case 'text':
    case 'date':
      return (
        <input
          id={controlId}
          className="form-field__input"
          type={field.type === 'date' ? 'date' : 'text'}
          value={asString(value)}
          aria-describedby={describedBy}
          onChange={(event) => actions.setValue(field.id, event.target.value)}
          onBlur={onBlur}
        />
      );

    case 'select':
      return (
        <select
          id={controlId}
          className="form-field__select"
          value={asString(value)}
          aria-describedby={describedBy}
          onChange={(event) => actions.setValue(field.id, event.target.value)}
          onBlur={onBlur}
        >
          {/* Always present, so a value chosen by mistake can be taken back. An
              unclearable select is a field the doctor cannot correct. */}
          <option value="">— не выбрано —</option>
          {field.options.map((option: SelectOption) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      );

    case 'textarea':
      return (
        <TextareaControl
          field={field}
          value={asString(value)}
          controlId={controlId}
          describedBy={describedBy}
          defects={defects}
          activeDefectId={activeDefectId}
          actions={actions}
          onBlur={onBlur}
          handleRef={textareaRef}
        />
      );

    case 'list':
      return (
        <ListControl
          fieldId={field.id}
          controlId={controlId}
          itemLabel={field.item_label}
          items={asList(value)}
          describedBy={describedBy}
          defects={defects}
          actions={actions}
          onBlur={onBlur}
          flashesAt={flashesAt}
        />
      );

    case 'table':
      return (
        <TableControl
          fieldId={field.id}
          controlId={controlId}
          label={field.label}
          columns={field.columns}
          rows={asTable(value)}
          describedBy={describedBy}
          defects={defects}
          actions={actions}
          onBlur={onBlur}
          flashesAt={flashesAt}
        />
      );

    default: {
      // The union is closed, so this is unreachable — but a schema shipped from the
      // backend is data, and data can be wrong. Say so instead of rendering nothing.
      const unknown = field as { type: string };
      return (
        <p className="form-field__unsupported">
          Неизвестный тип поля: <code>{unknown.type}</code>
        </p>
      );
    }
  }
}

/* --- textarea --------------------------------------------------------------- */

interface TextareaControlProps {
  field: Extract<FormFieldDef, { type: 'textarea' }>;
  value: string;
  controlId: string;
  describedBy: string | undefined;
  defects: readonly LocatedDefect[];
  activeDefectId: string | null;
  actions: FieldActions;
  onBlur: (() => void) | undefined;
  handleRef: TextareaHandleRef;
}

function TextareaControl({
  field,
  value,
  controlId,
  describedBy,
  defects,
  activeDefectId,
  actions,
  onBlur,
  handleRef,
}: TextareaControlProps) {
  /**
   * Only findings that resolved to a range in the text as it stands get painted. A
   * defect whose fragment the doctor has already rewritten still appears in the
   * sidebar and under the field — it simply has nothing left to underline, which is
   * the honest outcome and never a highlight over innocent words.
   */
  const spans = useMemo<HighlightSpan[]>(
    () =>
      defects.flatMap((item) => {
        // A range that survived resolution, on this field itself (not a row of it).
        if (item.range === null || item.path === null || item.path.index !== null) return [];
        return [
          {
            start: item.range.start,
            end: item.range.end,
            defectId: item.defect.id,
            severity: item.defect.severity,
          },
        ];
      }),
    [defects],
  );

  return (
    <HighlightedTextarea
      ref={handleRef}
      id={controlId}
      value={value}
      rows={field.rows}
      spans={spans}
      activeDefectId={activeDefectId}
      severity={worstOf(defects)}
      ariaDescribedBy={describedBy}
      onChange={(next) => actions.setValue(field.id, next)}
      onBlur={onBlur}
    />
  );
}

/* --- list ------------------------------------------------------------------- */

interface ListControlProps {
  fieldId: string;
  controlId: string;
  itemLabel: string | undefined;
  items: string[];
  describedBy: string | undefined;
  defects: readonly LocatedDefect[];
  actions: FieldActions;
  onBlur: (() => void) | undefined;
  flashesAt: (index: number, column: string | null) => boolean;
}

function ListControl({
  fieldId,
  controlId,
  itemLabel,
  items,
  describedBy,
  defects,
  actions,
  onBlur,
  flashesAt,
}: ListControlProps) {
  const placeholder = itemLabel ?? 'Значение';

  return (
    <div className="form-field__list" aria-describedby={describedBy}>
      {items.length === 0 ? (
        <p className="form-field__empty">Список пуст</p>
      ) : (
        <ul className="form-field__list-items">
          {items.map((item, index) => (
            // Index as key: the items are plain strings with no identity of their own,
            // and the list is edited in place. Keying by content would remount the input
            // on every keystroke and lose the caret.
            <li className="form-field__list-item" key={index}>
              <input
                id={index === 0 ? controlId : undefined}
                className="form-field__input"
                type="text"
                value={item}
                placeholder={placeholder}
                aria-label={`${placeholder}, строка ${index + 1}`}
                data-defect={severityAt(defects, index, null) ?? undefined}
                data-flash={flashesAt(index, null) ? 'true' : undefined}
                onChange={(event) => actions.setListItem(fieldId, index, event.target.value)}
                onBlur={onBlur}
              />
              <button
                type="button"
                className="form-field__row-remove"
                aria-label={`Удалить строку ${index + 1}`}
                title="Удалить строку"
                onClick={() => actions.removeListItem(fieldId, index)}
              >
                ✕
              </button>
            </li>
          ))}
        </ul>
      )}

      <button
        type="button"
        className="form-field__add"
        onClick={() => actions.addListItem(fieldId)}
      >
        + Добавить строку
      </button>
    </div>
  );
}

/* --- table ------------------------------------------------------------------ */

interface TableControlProps {
  fieldId: string;
  controlId: string;
  label: string;
  columns: readonly TableColumn[];
  rows: Array<Record<string, string>>;
  describedBy: string | undefined;
  defects: readonly LocatedDefect[];
  actions: FieldActions;
  onBlur: (() => void) | undefined;
  flashesAt: (index: number, column: string | null) => boolean;
}

function TableControl({
  fieldId,
  controlId,
  label,
  columns,
  rows,
  describedBy,
  defects,
  actions,
  onBlur,
  flashesAt,
}: TableControlProps) {
  return (
    <div className="form-field__table-wrap" aria-describedby={describedBy}>
      {rows.length === 0 ? (
        <p className="form-field__empty">Ничего не назначено</p>
      ) : (
        <table className="form-field__table">
          <caption className="form-field__table-caption">{label}</caption>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column.id} scope="col" className="caps">
                  {column.label}
                </th>
              ))}
              <th scope="col">
                <span className="form-field__sr-only">Действия</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              // Index as key, for the same reason as the list: a row has no id, and the
              // table is edited in place.
              <tr key={index} data-defect={severityAt(defects, index, null) ?? undefined}>
                {columns.map((column, columnIndex) => (
                  <td
                    key={column.id}
                    data-defect={severityAt(defects, index, column.id) ?? undefined}
                    data-flash={flashesAt(index, column.id) ? 'true' : undefined}
                  >
                    <TableCell
                      id={index === 0 && columnIndex === 0 ? controlId : undefined}
                      column={column}
                      value={row[column.id] ?? ''}
                      ariaLabel={`${column.label}, строка ${index + 1}`}
                      onChange={(next) => actions.setTableCell(fieldId, index, column.id, next)}
                      onBlur={onBlur}
                    />
                  </td>
                ))}
                <td className="form-field__row-actions">
                  <button
                    type="button"
                    className="form-field__row-remove"
                    aria-label={`Удалить строку ${index + 1}`}
                    title="Удалить строку"
                    onClick={() => actions.removeTableRow(fieldId, index)}
                  >
                    ✕
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <button
        type="button"
        className="form-field__add"
        onClick={() => actions.addTableRow(fieldId)}
      >
        + Добавить строку
      </button>
    </div>
  );
}

interface TableCellProps {
  id: string | undefined;
  column: TableColumn;
  value: string;
  ariaLabel: string;
  onChange: (next: string) => void;
  onBlur: (() => void) | undefined;
}

function TableCell({ id, column, value, ariaLabel, onChange, onBlur }: TableCellProps) {
  if (column.type === 'select') {
    return (
      <select
        id={id}
        className="form-field__select form-field__cell"
        value={value}
        aria-label={ariaLabel}
        onChange={(event) => onChange(event.target.value)}
        onBlur={onBlur}
      >
        <option value="">—</option>
        {column.options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    );
  }

  return (
    <input
      id={id}
      className="form-field__input form-field__cell"
      type={column.type === 'date' ? 'date' : 'text'}
      value={value}
      aria-label={ariaLabel}
      onChange={(event) => onChange(event.target.value)}
      onBlur={onBlur}
    />
  );
}

export default FormField;
