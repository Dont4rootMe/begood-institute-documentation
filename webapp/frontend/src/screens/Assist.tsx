/**
 * The «Ассистент врача» screen — the second product.
 *
 * Same two-column shell as {@link Report} and the SAME `ProtocolForm` on the left; only
 * the right column changes. Where the supervisor screen shows a list of defects after the
 * fact, this one shows a live clinical-path stepper (`PathwayPanel`) that leads the doctor
 * through the K29 pathway during the appointment. The engine underneath is identical —
 * `POST /api/pathway` runs the same light detector and inverts its findings into node
 * statuses (see `protocol_quality.pathway`).
 *
 * This screen owns exactly one thing the report screen does not: its own debounced call to
 * the pathway endpoint, so the stepper recomputes as the doctor types. Everything else —
 * the document, autosave, navigation — still lives in `App`, reached through `onChange`.
 * Template insertion appends a suggested phrase to the end of the matching section and
 * routes the edit back through that same `onChange`, so free text is never overwritten and
 * the autosave/history plumbing sees it like any keystroke.
 */

import { useCallback, useEffect, useRef } from 'react';

import { PathwayPanel } from '../components/PathwayPanel';
import { ProtocolForm } from '../components/ProtocolForm';
import type { LocatedDefect } from '../components/ProtocolForm';
import { getTextValue, setFieldValue } from '../lib/protocolModel';
import { useDebouncedPathway } from '../lib/useDebouncedPathway';
import type { Dictionary, FormFieldValue, FormSchema, ProtocolDoc } from '../types';
import './Report.css';
import './Assist.css';

type Values = Record<string, FormFieldValue>;

/** No defect highlighting in assistant mode: the pathway panel, not the form, carries the
 *  guidance. A shared empty map keeps `ProtocolForm`'s `located` prop reference-stable. */
const NO_DEFECTS: ReadonlyMap<string, LocatedDefect> = new Map();

export interface AssistProps {
  dictionary: Dictionary;
  formSchema: FormSchema;
  protocol: ProtocolDoc;
  /** The title as edited in this session; falls back to the stored one. */
  title?: string | undefined;
  /** The live document. Falls back to what was loaded. */
  values?: Values | undefined;
  onChange: (next: Values) => void;
  onTitleChange: (title: string) => void;
  onBack: () => void | Promise<void>;
  /** Switch to the supervisor (report) view of the same protocol. */
  onOpenReport: () => void | Promise<void>;
  /** Surface a recompute failure through the app's banner. */
  onError?: ((error: unknown) => void) | undefined;
}

export function Assist({
  dictionary,
  formSchema,
  protocol,
  title,
  values,
  onChange,
  onTitleChange,
  onBack,
  onOpenReport,
  onError,
}: AssistProps) {
  const documentValues = values ?? protocol.values;

  // The latest values as a ref, so a burst of template insertions in one tick each append
  // onto the previous edit rather than all onto the value captured when the callback was
  // created.
  const valuesRef = useRef(documentValues);
  valuesRef.current = documentValues;

  const pathway = useDebouncedPathway({ onError: onError ?? undefined });
  const { schedule, runNow } = pathway;

  // First mount computes immediately (no empty stepper while the debounce ticks); every
  // later value change rides the debounce. `schedule`/`runNow` are reference-stable, so
  // this effect fires only when the document actually changes.
  const didInit = useRef(false);
  useEffect(() => {
    if (didInit.current) {
      schedule(documentValues);
    } else {
      didInit.current = true;
      runNow(documentValues);
    }
  }, [documentValues, schedule, runNow]);

  /**
   * Insert a guideline template at the end of the section behind `criterionId`.
   *
   * Field ids equal criterion ids in this form, so the node's `criterion_id` is the field
   * to write. A non-empty section keeps its text and the phrase is appended on a new line;
   * an empty one just takes the phrase. The write goes through `onChange`, so autosave,
   * undo history and the pathway recompute all react to it exactly as they do to typing.
   */
  const handleInsert = useCallback(
    (criterionId: string, text: string) => {
      const current = getTextValue(valuesRef.current, criterionId);
      const trimmed = current.replace(/\s+$/, '');
      const next = trimmed ? `${trimmed}\n${text}` : text;
      const updated = setFieldValue(valuesRef.current, criterionId, next);
      if (updated !== valuesRef.current) {
        valuesRef.current = updated;
        onChange(updated);
      }
    },
    [onChange],
  );

  return (
    <div className="report assist">
      <header className="report__bar">
        <div className="report__bar-left">
          <button type="button" className="report__back" onClick={() => void onBack()}>
            ← К списку
          </button>

          <div className="report__title-wrap">
            <label className="report__sr-only" htmlFor="assist-title">
              Название протокола
            </label>
            <input
              id="assist-title"
              className="report__title"
              type="text"
              value={title ?? protocol.title}
              placeholder="Без названия"
              onChange={(event) => onTitleChange(event.target.value)}
            />
            <span className="caps report__protocol-id">{protocol.id}</span>
          </div>
        </div>

        <div className="report__bar-right">
          <span className="caps assist__mode">Режим: ассистент врача</span>
          <button
            type="button"
            className="assist__switch"
            onClick={() => void onOpenReport()}
            title="Открыть супервайзерскую проверку этого протокола"
          >
            Супервайзер →
          </button>
        </div>
      </header>

      <div className="report__body">
        <main className="report__main">
          <ProtocolForm
            schema={formSchema}
            values={documentValues}
            dictionary={dictionary}
            located={NO_DEFECTS}
            focusRequest={null}
            activeDefectId={null}
            onChange={onChange}
          />
        </main>

        <aside className="report__sidebar assist__sidebar">
          <PathwayPanel
            pathway={pathway.pathway}
            isLoading={pathway.loading}
            onInsertTemplate={handleInsert}
          />
        </aside>
      </div>
    </div>
  );
}

export default Assist;
