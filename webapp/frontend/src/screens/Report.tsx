/**
 * The report screen — the product.
 *
 * Two columns: the criteria accordion on the left, the protocol itself on the right,
 * full width. The form is not a PDF preview; it is the document, live, and the analysis
 * runs against what is in it right now.
 *
 * This screen is presentational. `App` owns the protocol, both debounce clocks and
 * every network call — nothing here fetches, and nothing here re-derives a score. The
 * one piece of state it does own is the bridge between its two halves: which defect the
 * user just asked to see. That belongs here because it is the only thing both columns
 * need to agree on, and it exists only while this screen is mounted.
 *
 * The other job it does is resolve anchors, once per (report × text), and hand the
 * result to both columns. Doing it in one place is what stops the sidebar from calling a
 * defect jumpable while the form disagrees.
 */

import { useCallback, useMemo, useRef, useState } from 'react';

import { CriteriaSidebar } from '../components/CriteriaSidebar';
import { ProtocolForm, locateDefects, type FocusRequest } from '../components/ProtocolForm';
import { ScoreChip } from '../components/ScoreChip';
import type {
  Dictionary,
  FormFieldValue,
  FormSchema,
  ProtocolDoc,
  Report as ReportData,
} from '../types';
import './Report.css';

type Values = Record<string, FormFieldValue>;

/**
 * The save states this screen knows how to render.
 *
 * The `saveStatus` prop is typed as a plain `string`, not as this union, on purpose:
 * the autosave hook owns the vocabulary, and a state it grows later must not be able to
 * break the build of the screen that merely displays it. Unknown values render as
 * nothing at all, which is the right failure mode for chrome — the lookup below is a
 * `Record` with a null fallback rather than an exhaustive switch.
 */
export type SaveStatus =
  | 'idle'
  | 'dirty'
  | 'pending'
  | 'saving'
  | 'saved'
  | 'conflict'
  | 'error';

interface SaveIndicator {
  label: string;
  tone: 'idle' | 'pending' | 'ok' | 'error';
}

const SAVE_INDICATORS: Record<string, SaveIndicator> = {
  idle: { label: 'Сохранено', tone: 'idle' },
  saved: { label: 'Сохранено', tone: 'ok' },
  dirty: { label: 'Есть несохранённые изменения', tone: 'pending' },
  pending: { label: 'Есть несохранённые изменения', tone: 'pending' },
  saving: { label: 'Сохраняем…', tone: 'pending' },
  error: { label: 'Не сохранено', tone: 'error' },
  conflict: { label: 'Изменён в другой вкладке', tone: 'error' },
};

export interface ReportProps {
  dictionary: Dictionary;
  formSchema: FormSchema;
  protocol: ProtocolDoc;
  /** The title as edited in this session; falls back to the stored one. */
  title?: string | undefined;
  /** The live document. Falls back to what was loaded, for a caller that passes neither. */
  values?: Values | undefined;
  /** Null until the protocol has been analysed for the first time. */
  report: ReportData | null;
  saveStatus?: SaveStatus | string | undefined;
  /** True while either tier is in flight. */
  analyzing?: boolean | undefined;
  /** Тумблер «реальное решение»: OFF — заглушки, ON — реальные движки (RAG + LLM). */
  realEngines?: boolean | undefined;
  onToggleRealEngines?: ((on: boolean) => void) | undefined;
  onChange: (next: Values) => void;
  /** Field blur runs the heavy tier. */
  onFieldBlur?: (() => void) | undefined;
  /** The «Проверить» button. */
  onRunHeavy: () => void;
  onTitleChange: (title: string) => void;
  onBack: () => void | Promise<void>;
  /** Open the same protocol in «Ассистент врача» (the clinical-path stepper). Optional so
   *  the report screen still stands alone in a caller that ships only the supervisor. */
  onOpenAssistant?: (() => void | Promise<void>) | undefined;
}

export function Report({
  dictionary,
  formSchema,
  protocol,
  title,
  values,
  report,
  saveStatus = 'idle',
  analyzing = false,
  realEngines = false,
  onToggleRealEngines,
  onChange,
  onFieldBlur,
  onRunHeavy,
  onTitleChange,
  onBack,
  onOpenAssistant,
}: ReportProps) {
  /** Which defect the user last asked to see. `seq` makes a repeat click a fresh event
   *  — otherwise clicking the same defect twice would do nothing the second time. */
  const [focusRequest, setFocusRequest] = useState<FocusRequest | null>(null);
  const seqRef = useRef(0);

  const documentValues = values ?? protocol.values;

  /** Field ids the form actually renders. An anchor naming anything else is honestly
   *  unjumpable rather than a click that silently does nothing. */
  const knownFieldIds = useMemo(() => {
    const ids = new Set<string>();
    for (const section of formSchema.sections) {
      for (const field of section.fields) ids.add(field.id);
    }
    return ids;
  }, [formSchema]);

  /**
   * Every defect resolved against the text as it stands.
   *
   * Recomputed on each edit, which is exactly what makes a highlight follow the words
   * it is about instead of staying where they used to be.
   */
  const located = useMemo(
    () => locateDefects(report?.defects ?? [], documentValues, knownFieldIds),
    [report, documentValues, knownFieldIds],
  );

  const handleFocusDefect = useCallback((defectId: string) => {
    seqRef.current += 1;
    setFocusRequest({ defectId, seq: seqRef.current });
  }, []);

  const indicator = SAVE_INDICATORS[saveStatus] ?? null;

  // Freshness is per tier, but the headline score is one number produced from both, so
  // it is stale if either half is.
  const scoreIsStale =
    report !== null &&
    (report.tiers.light.status === 'stale' || report.tiers.heavy?.status === 'stale');

  return (
    <div className="report">
      <header className="report__bar">
        <div className="report__bar-left">
          <button type="button" className="report__back" onClick={() => void onBack()}>
            ← К списку
          </button>

          <div className="report__title-wrap">
            <label className="report__sr-only" htmlFor="report-title">
              Название протокола
            </label>
            <input
              id="report-title"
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
          {onOpenAssistant !== undefined && (
            <button
              type="button"
              className="report__assistant"
              onClick={() => void onOpenAssistant()}
              title="Открыть этот протокол в «Ассистенте врача»"
            >
              Ассистент врача →
            </button>
          )}

          {indicator !== null && (
            <span className="report__save" data-tone={indicator.tone} role="status" aria-live="polite">
              <span className="report__save-dot" aria-hidden="true" />
              {indicator.label}
            </span>
          )}

          <ScoreChip score={report?.score ?? null} size="lg" stale={scoreIsStale} />

          <label
            className="report__real-toggle"
            title={
              realEngines
                ? 'Реальное решение: правила + RAG + LLM. «Проверить» может занять ~1 минуту.'
                : 'Заглушка (быстро). Включите, чтобы работали реальные детекторы (RAG + LLM).'
            }
          >
            <input
              type="checkbox"
              checked={realEngines}
              onChange={(e) => onToggleRealEngines?.(e.target.checked)}
            />
            <span>Реальное решение{realEngines ? '' : ' (выкл.)'}</span>
          </label>

          <button
            type="button"
            className="report__check"
            onClick={onRunHeavy}
            disabled={analyzing}
            aria-busy={analyzing}
          >
            {analyzing ? (
              <>
                <span className="report__spinner" aria-hidden="true" />
                Проверяем…
              </>
            ) : (
              'Проверить'
            )}
          </button>
        </div>
      </header>

      <div className="report__body">
        <aside className="report__sidebar">
          <CriteriaSidebar
            dictionary={dictionary}
            report={report}
            located={located}
            activeDefectId={focusRequest?.defectId ?? null}
            isAnalyzing={analyzing}
            onFocusDefect={handleFocusDefect}
          />
        </aside>

        <main className="report__main">
          <ProtocolForm
            schema={formSchema}
            values={documentValues}
            dictionary={dictionary}
            located={located}
            focusRequest={focusRequest}
            activeDefectId={focusRequest?.defectId ?? null}
            onChange={onChange}
            onFieldBlur={onFieldBlur}
          />
        </main>
      </div>
    </div>
  );
}

export default Report;
