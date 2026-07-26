/**
 * The criteria accordion — the left column of the report screen.
 *
 * Verbatim from the user: «слева находится просто столбец с типами проблем, и каждая
 * проблема есть выпадающий список — типо если ты на него нажмешь => появится точный
 * список проблем». So: seven rows, one per criterion, each of which opens to reveal the
 * exact findings underneath it. Not a flat checklist — the checklist is what the
 * reference implementation has, and it cannot answer "which problems, exactly?".
 *
 * Three decisions worth stating:
 *
 *   1. **All seven criteria, always.** The rows are driven by the dictionary, not by
 *      the report, so a criterion at норма with no findings still gets a row. An empty
 *      green row is information — "this was checked and it is fine" — and a criterion
 *      that quietly vanished when it passed would make the sidebar's length depend on
 *      the verdict.
 *   2. **Nothing is recomputed.** Statuses, weights and points come from the report as
 *      the engine wrote them. The sidebar sorts and renders; it never scores.
 *   3. **The ‹/› cursor remembers a defect ID, not an index.** Stepping resumes from
 *      where the user actually is, and a re-analysis that reorders or drops findings
 *      cannot leave the cursor pointing at a different problem than the one last
 *      visited.
 */

import { useCallback, useMemo, useRef, useState } from 'react';

import { formatDate, pluralizeRu } from '../lib/format';
import type {
  Criterion,
  CriterionResult,
  Defect,
  Dictionary,
  Report,
  Severity,
  StatusId,
  TierId,
  TierInfo,
} from '../types';
import type { LocatedDefect } from './ProtocolForm';
import './CriteriaSidebar.css';

export interface CriteriaSidebarProps {
  dictionary: Dictionary;
  /** Null until the protocol has been analysed for the first time. */
  report: Report | null;
  /** Every defect resolved against the current text, keyed by defect id. */
  located: ReadonlyMap<string, LocatedDefect>;
  activeDefectId: string | null;
  isAnalyzing: boolean;
  onFocusDefect: (defectId: string) => void;
}

/** One rendered row: the criterion as defined, plus its verdict if there is one. */
interface Row {
  criterion: Criterion;
  result: CriterionResult | null;
  defects: Defect[];
}

/** Short, honest names for the two tiers. The split is cost and latency, so the labels
 *  talk about speed and depth rather than about "rules" and "AI" — both are analysis. */
const TIER_LABEL: Record<TierId, string> = {
  light: 'Быстрая проверка',
  heavy: 'Глубокая проверка',
};

const TIER_SHORT: Record<TierId, string> = {
  light: 'быстрая',
  heavy: 'глубокая',
};

/** Severity is a StatusId, so its wording belongs to the dictionary. This is only the
 *  fallback for a vocabulary that somehow arrived without it. */
const SEVERITY_FALLBACK: Record<Severity, string> = {
  'жёлтый': 'Жёлтый',
  'красный': 'Красный',
};

export function CriteriaSidebar({
  dictionary,
  report,
  located,
  activeDefectId,
  isAnalyzing,
  onFocusDefect,
}: CriteriaSidebarProps) {
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(() => new Set<string>());

  /**
   * Where the ‹/› stepper left off in each criterion, as a defect ID.
   *
   * A ref rather than state: moving the cursor always triggers a jump, and the jump is
   * what re-renders. Keeping it in state would render twice for one click.
   */
  const cursorsRef = useRef(new Map<string, string>());

  const statusLabels = useMemo(() => {
    const map = new Map<StatusId, string>();
    for (const status of dictionary.statuses) map.set(status.id, status.label);
    return map;
  }, [dictionary]);

  /**
   * Rows come from the dictionary and are ordered by `order`, which the dictionary
   * defines as descending weight. Driving the list from the vocabulary rather than from
   * `report.criteria` is what guarantees all seven appear even if a report were ever
   * to arrive short of one.
   */
  const rows = useMemo<Row[]>(() => {
    const results = new Map<string, CriterionResult>();
    const byId = new Map<string, Defect>();
    if (report !== null) {
      for (const result of report.criteria) results.set(result.id, result);
      for (const defect of report.defects) byId.set(defect.id, defect);
    }

    return [...dictionary.criteria]
      .sort((a, b) => a.order - b.order)
      .map((criterion) => {
        const result = results.get(criterion.id) ?? null;
        // Resolved through `defect_ids`, exactly as the flat-list contract intends —
        // no walking, no filtering the whole defect list per criterion.
        const defects =
          result === null
            ? []
            : result.defect_ids.flatMap((id) => {
                const defect = byId.get(id);
                return defect === undefined ? [] : [defect];
              });
        return { criterion, result, defects };
      });
  }, [dictionary, report]);

  const totalDefects = report?.defects.length ?? 0;
  const allExpanded = rows.every(
    (row) => row.defects.length === 0 || expanded.has(row.criterion.id),
  );

  const toggle = useCallback((criterionId: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(criterionId)) next.delete(criterionId);
      else next.add(criterionId);
      return next;
    });
  }, []);

  const toggleAll = useCallback(() => {
    setExpanded((prev) => {
      const shouldCollapse = rows.every(
        (row) => row.defects.length === 0 || prev.has(row.criterion.id),
      );
      if (shouldCollapse) return new Set<string>();
      return new Set(rows.filter((row) => row.defects.length > 0).map((row) => row.criterion.id));
    });
  }, [rows]);

  const jumpTo = useCallback(
    (criterionId: string, defectId: string) => {
      cursorsRef.current.set(criterionId, defectId);
      setExpanded((prev) => (prev.has(criterionId) ? prev : new Set(prev).add(criterionId)));
      onFocusDefect(defectId);
    },
    [onFocusDefect],
  );

  /**
   * Step one defect forward or back within a criterion, wrapping at both ends.
   *
   * The cursor prefers the globally active defect when it belongs to this criterion —
   * that is what "resume from where the user actually is" means: clicking a defect and
   * then pressing › should advance from the one on screen, not from wherever the arrow
   * keys last were.
   */
  const step = useCallback(
    (criterionId: string, defects: Defect[], direction: 1 | -1) => {
      if (defects.length === 0) return;

      const activeIndex = defects.findIndex((d) => d.id === activeDefectId);
      const rememberedId = cursorsRef.current.get(criterionId);
      // findIndex on a remembered id returns -1 once that defect is gone, which starts
      // the walk cleanly from either end instead of at a stale position.
      const rememberedIndex =
        rememberedId === undefined ? -1 : defects.findIndex((d) => d.id === rememberedId);
      const from = activeIndex >= 0 ? activeIndex : rememberedIndex;

      const next =
        from < 0
          ? direction === 1
            ? 0
            : defects.length - 1
          : (from + direction + defects.length) % defects.length;

      jumpTo(criterionId, defects[next].id);
    },
    [activeDefectId, jumpTo],
  );

  return (
    <nav className="criteria" aria-label="Критерии качества">
      <header className="criteria__header">
        <div className="criteria__header-line">
          <h2 className="caps criteria__eyebrow">Критерии качества</h2>
          {rows.some((row) => row.defects.length > 0) && (
            <button type="button" className="criteria__toggle-all" onClick={toggleAll}>
              {allExpanded ? 'Свернуть все' : 'Развернуть все'}
            </button>
          )}
        </div>

        <p className="criteria__summary">
          {report === null ? (
            <span className="criteria__summary-muted">
              {isAnalyzing ? 'Идёт первая проверка…' : 'Проверка ещё не выполнялась'}
            </span>
          ) : (
            <>
              <span className="count" data-numeric>
                {totalDefects}
              </span>{' '}
              {pluralizeRu(totalDefects, ['замечание', 'замечания', 'замечаний'])} по{' '}
              <span className="count" data-numeric>
                {rows.length}
              </span>{' '}
              {pluralizeRu(rows.length, ['критерию', 'критериям', 'критериям'])}
            </>
          )}
        </p>
      </header>

      <ul className="criteria__list">
        {rows.map((row) => (
          <CriterionRow
            key={row.criterion.id}
            row={row}
            statusLabel={row.result === null ? null : statusLabels.get(row.result.status) ?? null}
            statusLabels={statusLabels}
            expanded={expanded.has(row.criterion.id)}
            located={located}
            activeDefectId={activeDefectId}
            heavyTier={report?.tiers.heavy ?? null}
            analysed={report !== null}
            onToggle={() => toggle(row.criterion.id)}
            onStep={(direction) => step(row.criterion.id, row.defects, direction)}
            onJump={(defectId) => jumpTo(row.criterion.id, defectId)}
          />
        ))}
      </ul>

      {report !== null && <TierFooter tiers={report.tiers} />}
    </nav>
  );
}

/* --- One criterion ---------------------------------------------------------- */

interface CriterionRowProps {
  row: Row;
  statusLabel: string | null;
  statusLabels: ReadonlyMap<StatusId, string>;
  expanded: boolean;
  located: ReadonlyMap<string, LocatedDefect>;
  activeDefectId: string | null;
  heavyTier: TierInfo | null;
  analysed: boolean;
  onToggle: () => void;
  onStep: (direction: 1 | -1) => void;
  onJump: (defectId: string) => void;
}

function CriterionRow({
  row,
  statusLabel,
  statusLabels,
  expanded,
  located,
  activeDefectId,
  heavyTier,
  analysed,
  onToggle,
  onStep,
  onJump,
}: CriterionRowProps) {
  const { criterion, result, defects } = row;
  const panelId = `criterion-panel-${criterion.id}`;
  const buttonId = `criterion-button-${criterion.id}`;
  const status = result?.status ?? null;
  const count = defects.length;

  // Card importance follows the verdict, per the design brief: a defect criterion earns
  // a black border and a hard shadow, a risk one the soft tan treatment, a norm one
  // nothing but a hover background.
  return (
    <li className="criteria__item" data-status={status ?? 'none'}>
      <div className="criterion" data-status={status ?? 'none'} data-expanded={expanded}>
        <div className="criterion__row">
          {/* A real button with real ARIA. The stepper sits outside it, because a
              button inside a button is not a thing the accessibility tree allows. */}
          <button
            type="button"
            id={buttonId}
            className="criterion__disclosure"
            aria-expanded={expanded}
            aria-controls={panelId}
            onClick={onToggle}
          >
            <span className="criterion__caret" aria-hidden="true">
              ▶
            </span>
            <span className="criterion__label">{criterion.label}</span>
            <span className="caps criterion__weight" title={`Вес критерия: ${criterion.weight}`}>
              {criterion.weight}
            </span>
            <span
              className="criterion__dot"
              data-status={status ?? 'none'}
              aria-hidden="true"
            />
            <span className="criterion__count count" data-numeric>
              {analysed ? count : '—'}
            </span>
            <span className="criterion__sr-only">
              {statusLabel === null
                ? 'не проверено'
                : `${statusLabel}, ${count} ${pluralizeRu(count, [
                    'замечание',
                    'замечания',
                    'замечаний',
                  ])}`}
            </span>
          </button>

          {count > 1 && (
            <div className="criterion__stepper" role="group" aria-label={`Замечания: ${criterion.label}`}>
              <button
                type="button"
                className="criterion__step"
                aria-label="Предыдущее замечание"
                title="Предыдущее замечание"
                onClick={() => onStep(-1)}
              >
                ‹
              </button>
              <button
                type="button"
                className="criterion__step"
                aria-label="Следующее замечание"
                title="Следующее замечание"
                onClick={() => onStep(1)}
              >
                ›
              </button>
            </div>
          )}
        </div>

        <div
          className="criterion__panel"
          id={panelId}
          role="region"
          aria-labelledby={buttonId}
          hidden={!expanded}
        >
          <CriterionPanel
            result={result}
            defects={defects}
            statusLabels={statusLabels}
            located={located}
            activeDefectId={activeDefectId}
            heavyTier={heavyTier}
            analysed={analysed}
            onJump={onJump}
          />
        </div>
      </div>
    </li>
  );
}

interface CriterionPanelProps {
  result: CriterionResult | null;
  defects: Defect[];
  statusLabels: ReadonlyMap<StatusId, string>;
  located: ReadonlyMap<string, LocatedDefect>;
  activeDefectId: string | null;
  heavyTier: TierInfo | null;
  analysed: boolean;
  onJump: (defectId: string) => void;
}

function CriterionPanel({
  result,
  defects,
  statusLabels,
  located,
  activeDefectId,
  heavyTier,
  analysed,
  onJump,
}: CriterionPanelProps) {
  // Grouped by tier so the stale marker has something to attach to: the two tiers ran
  // at different moments, and only one of them can be out of date.
  const groups: Array<{ tier: TierId; items: Defect[] }> = [
    { tier: 'light', items: defects.filter((d) => d.tier === 'light') },
    { tier: 'heavy', items: defects.filter((d) => d.tier === 'heavy') },
  ];

  return (
    <>
      {result !== null && (
        <p className="criterion__score">
          <span className="caps">Баллы</span>
          <span className="count" data-numeric>
            {result.earned} / {result.weight}
          </span>
        </p>
      )}

      {!analysed && <p className="criterion__empty">Протокол ещё не проверялся.</p>}

      {analysed && defects.length === 0 && (
        // The empty green panel. Saying "нарушений не найдено" is the point of keeping
        // norm criteria in the list at all.
        <p className="criterion__empty criterion__empty--ok">
          Нарушений не найдено — критерий выполнен.
        </p>
      )}

      {groups.map((group) =>
        group.items.length === 0 ? null : (
          <div className="criterion__group" key={group.tier} data-tier={group.tier}>
            <div className="criterion__group-head">
              <span className="caps criterion__group-label">{TIER_LABEL[group.tier]}</span>
              {group.tier === 'heavy' && heavyTier?.status === 'stale' && (
                // Without this, a chip keeps claiming a problem the doctor has already
                // fixed — the exact failure the two-tier freshness model exists to stop.
                <span className="criterion__stale" title="Текст изменился после этой проверки">
                  <span className="criterion__stale-dot" aria-hidden="true" />
                  устарело
                </span>
              )}
            </div>

            <ul className="criterion__defects">
              {group.items.map((defect) => (
                <DefectItem
                  key={defect.id}
                  defect={defect}
                  severityLabel={statusLabels.get(defect.severity) ?? SEVERITY_FALLBACK[defect.severity]}
                  located={located.get(defect.id) ?? null}
                  active={defect.id === activeDefectId}
                  onJump={() => onJump(defect.id)}
                />
              ))}
            </ul>
          </div>
        ),
      )}
    </>
  );
}

/* --- One defect ------------------------------------------------------------- */

interface DefectItemProps {
  defect: Defect;
  severityLabel: string;
  located: LocatedDefect | null;
  active: boolean;
  onJump: () => void;
}

function DefectItem({ defect, severityLabel, located, active, onJump }: DefectItemProps) {
  const canJump = located?.jumpable === true;
  // Resolved to a field but not to a fragment: the doctor has rewritten the text the
  // finding quoted. Worth saying out loud — the alternative is a highlight that lands
  // on innocent words, which costs far more trust than a missing one.
  const lostFragment = canJump && located?.range === null && defect.anchor !== null;

  return (
    <li className="defect" data-severity={defect.severity} data-active={active ? 'true' : undefined}>
      <button
        type="button"
        className="defect__body"
        disabled={!canJump}
        title={canJump ? 'Показать в тексте протокола' : 'Замечание не привязано к полю формы'}
        onClick={onJump}
      >
        <span className="defect__head">
          <span className="caps defect__code">{defect.code}</span>
          <span className="defect__severity" data-severity={defect.severity}>
            {severityLabel}
          </span>
          <span className="caps defect__tier" data-tier={defect.tier}>
            {TIER_SHORT[defect.tier]}
          </span>
        </span>

        <span className="defect__message">{defect.message}</span>

        {defect.fix_suggestion && (
          <span className="defect__fix">
            <span className="defect__fix-label">Как исправить:</span> {defect.fix_suggestion}
          </span>
        )}

        {lostFragment && (
          <span className="defect__note">Фрагмент изменён — подсветка недоступна</span>
        )}
        {!canJump && <span className="defect__note">Нет привязки к полю формы</span>}
      </button>
    </li>
  );
}

/* --- Tier provenance -------------------------------------------------------- */

function TierFooter({ tiers }: { tiers: Report['tiers'] }) {
  const entries: Array<{ tier: TierId; info: TierInfo | null }> = [
    { tier: 'light', info: tiers.light },
    { tier: 'heavy', info: tiers.heavy },
  ];

  return (
    <footer className="criteria__footer">
      <h3 className="caps criteria__footer-title">Проверки</h3>
      <ul className="criteria__tiers">
        {entries.map(({ tier, info }) => (
          <li className="criteria__tier" key={tier} data-state={info?.status ?? 'none'}>
            <span className="criteria__tier-name">{TIER_LABEL[tier]}</span>
            {info === null ? (
              <span className="criteria__tier-state">не запускалась</span>
            ) : (
              <>
                <span className="criteria__tier-state">
                  {info.status === 'fresh' && 'актуально'}
                  {info.status === 'stale' && 'устарело'}
                  {info.status === 'error' && 'ошибка'}
                </span>
                <span className="criteria__tier-when">{formatDate(info.generated_at)}</span>
                <span className="caps criteria__tier-engine">{info.engine}</span>
                {info.error !== null && <span className="criteria__tier-error">{info.error}</span>}
              </>
            )}
          </li>
        ))}
      </ul>
    </footer>
  );
}

export default CriteriaSidebar;
