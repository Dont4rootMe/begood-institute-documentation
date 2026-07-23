/**
 * The «Ассистент врача» panel — the right column of the report screen when the tool runs
 * in assistant mode, standing in for CriteriaSidebar.
 *
 * The supervisor sidebar answers "what is wrong with this protocol?" after the fact. This
 * panel answers "what should I do next?" during the appointment. Same engine, inverted:
 * the defect list computed server-side by `protocol_quality.pathway.compute_state` is
 * already a per-node status + hint, and the panel only renders it as a vertical stepper.
 *
 *   done      — step complete, collapsed, green; click to reopen and review.
 *   attention — section filled but the detector has a suggestion (hint = its message),
 *               framed as «можно дополнить», never as an error.
 *   pending   — section empty; hint = `expects`, the neutral "what this step is about".
 *   locked    — a step after the diagnosis while no K29 diagnosis is set; muted, the graph
 *               has not unrolled yet. A gate banner sits where the locked run begins.
 *
 * We do NOT push the doctor into a choice: templates/options are click-to-insert
 * suggestions, and free text is always kept — a direct client requirement.
 *
 * Types: the shared mirror of `pathway.py` lives at `src/types/pathway.ts` (owned by a
 * parallel change). Until it lands they are declared here with the exact field names from
 * the design doc, so switching to `import type { … } from '../types/pathway'` is a
 * one-line edit with no shape changes.
 */

import { Fragment, useState } from 'react';

import './PathwayPanel.css';

/* --- Types (temporary local mirror of src/types/pathway.ts) ----------------- */

export type NodeStatus = 'pending' | 'attention' | 'done' | 'locked';

/** A grouped bundle of click-insert variants (HP-diagnostics, therapy regimens). */
export interface PathwayOptionGroup {
  group: string;
  items: string[];
}

/** One step of the clinical path, as `PathwayNode.to_dict` serialises it. */
export interface PathwayNode {
  id: string;
  title: string;
  /** Primary protocol field this node writes into — the target of onInsertTemplate. */
  criterion_id: string;
  /** All sections influencing the node's status (usually just [criterion_id]). */
  criteria: string[];
  /** Neutral "what this step is about" — the pending hint. */
  expects: string;
  /** Flat click-insert phrases. */
  templates: string[];
  /** Grouped click-insert variants. */
  options: PathwayOptionGroup[];
  order: number;
  status: NodeStatus;
  /** Status-dependent line: `expects` when pending, the detector message when attention. */
  hint: string;
}

/** The graph laid over the current protocol, as `PathwayState.to_dict` serialises it. */
export interface PathwayState {
  /** The raw МКБ-10 string from the protocol. */
  icd: string;
  nodes: PathwayNode[];
  /** First non-done node — what to do now — or null when the whole path is done. */
  active_id: string | null;
  /** Share of done nodes, 0..1. */
  progress: number;
}

export interface PathwayPanelProps {
  /** Null until the protocol has been analysed for the first time. */
  pathway: PathwayState | null;
  /** A recompute is in flight (first analysis, or a debounced re-analysis). */
  isLoading: boolean;
  /** Insert a suggested phrase into the protocol field behind `criterionId`. */
  onInsertTemplate: (criterionId: string, text: string) => void;
}

/* --- Component -------------------------------------------------------------- */

export function PathwayPanel({ pathway, isLoading, onInsertTemplate }: PathwayPanelProps) {
  /**
   * Explicit open/close overrides, keyed by node id. A node with no override follows the
   * default — open iff it is the active node — so the current step is always expanded
   * without a click, and the doctor can still collapse it or reopen a done step to review.
   * Stale keys after `active_id` moves are harmless: the override just keeps meaning
   * "the doctor opened/closed this one on purpose".
   */
  const [overrides, setOverrides] = useState<Record<string, boolean>>({});

  const toggle = (id: string, open: boolean) =>
    setOverrides((prev) => ({ ...prev, [id]: !open }));

  return (
    <section className="pathway" aria-label="Ассистент врача" aria-busy={isLoading}>
      <header className="pathway__header">
        <div className="pathway__header-line">
          <h2 className="caps pathway__eyebrow">Ассистент врача</h2>
          {isLoading && pathway !== null && (
            <span className="caps pathway__updating">обновление…</span>
          )}
        </div>

        {pathway !== null && <ProgressBar pathway={pathway} />}
      </header>

      {pathway === null ? (
        <p className="pathway__placeholder">
          {isLoading
            ? 'Анализируем протокол…'
            : 'Начните заполнять протокол — ассистент подскажет клинический путь.'}
        </p>
      ) : (
        <Steps pathway={pathway} overrides={overrides} onToggle={toggle} onInsert={onInsertTemplate} />
      )}
    </section>
  );
}

/* --- Progress --------------------------------------------------------------- */

function ProgressBar({ pathway }: { pathway: PathwayState }) {
  const total = pathway.nodes.length;
  const done = pathway.nodes.filter((n) => n.status === 'done').length;
  const pct = Math.round(pathway.progress * 100);

  return (
    <div className="pathway__progress">
      <div
        className="pathway__progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={done}
        aria-label="Пройдено шагов клинического пути"
      >
        <div className="pathway__progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="pathway__progress-label count" data-numeric>
        {done} / {total}
      </span>
    </div>
  );
}

/* --- The stepper ------------------------------------------------------------ */

interface StepsProps {
  pathway: PathwayState;
  overrides: Record<string, boolean>;
  onToggle: (id: string, open: boolean) => void;
  onInsert: (criterionId: string, text: string) => void;
}

function Steps({ pathway, overrides, onToggle, onInsert }: StepsProps) {
  const { nodes, active_id } = pathway;
  const allDone = active_id === null && nodes.every((n) => n.status !== 'locked');

  return (
    <>
      {allDone && (
        <p className="pathway__done-note">Все шаги клинического пути пройдены.</p>
      )}

      <ol className="pathway__steps">
        {nodes.map((node, index) => {
          const open = isOpen(node, active_id, overrides);
          // The gate banner is drawn once, right before the first locked step in a run —
          // it reads as "everything below unrolls when the diagnosis is set".
          const startsLockedRun =
            node.status === 'locked' && (index === 0 || nodes[index - 1].status !== 'locked');

          return (
            <Fragment key={node.id}>
              {startsLockedRun && <GateBanner />}
              <NodeRow
                node={node}
                active={node.id === active_id}
                open={open}
                onToggle={() => onToggle(node.id, open)}
                onInsert={onInsert}
              />
            </Fragment>
          );
        })}
      </ol>
    </>
  );
}

/** Whether a node's panel is shown: locked never; otherwise the override, or the default
 *  of "open iff active". */
function isOpen(
  node: PathwayNode,
  activeId: string | null,
  overrides: Record<string, boolean>,
): boolean {
  if (node.status === 'locked') return false;
  const override = overrides[node.id];
  return override === undefined ? node.id === activeId : override;
}

function GateBanner() {
  return (
    <li className="pathway__gate">
      <span className="caps pathway__gate-label">Диагноз</span>
      <p className="pathway__gate-text">
        Поставьте основной диагноз группы K29 — клинический путь развернётся автоматически.
      </p>
    </li>
  );
}

/* --- One node --------------------------------------------------------------- */

interface NodeRowProps {
  node: PathwayNode;
  active: boolean;
  open: boolean;
  onToggle: () => void;
  onInsert: (criterionId: string, text: string) => void;
}

function NodeRow({ node, active, open, onToggle, onInsert }: NodeRowProps) {
  const locked = node.status === 'locked';
  const panelId = `pathway-panel-${node.id}`;
  const buttonId = `pathway-button-${node.id}`;

  return (
    <li
      className="pw-node"
      data-status={node.status}
      data-active={active ? 'true' : undefined}
      data-open={open ? 'true' : undefined}
    >
      <div className="pw-node__gutter" aria-hidden="true">
        <span className="pw-node__marker" data-status={node.status}>
          {node.status === 'done' ? '✓' : ''}
        </span>
      </div>

      <div className="pw-node__content">
        {/* Locked steps are not interactive: there is nothing to reveal yet. */}
        <button
          type="button"
          id={buttonId}
          className="pw-node__head"
          disabled={locked}
          aria-expanded={locked ? undefined : open}
          aria-controls={locked ? undefined : panelId}
          onClick={onToggle}
        >
          {!locked && (
            <span className="pw-node__caret" aria-hidden="true">
              ▶
            </span>
          )}
          <span className="pw-node__title">{node.title}</span>
          <span className="caps pw-node__order">Шаг {node.order}</span>
        </button>

        {open && (
          <div className="pw-node__panel" id={panelId} role="region" aria-labelledby={buttonId}>
            <NodeBody node={node} onInsert={onInsert} />
          </div>
        )}
      </div>
    </li>
  );
}

function NodeBody({
  node,
  onInsert,
}: {
  node: PathwayNode;
  onInsert: (criterionId: string, text: string) => void;
}) {
  // For a pending node the engine sets hint == expects, so showing both would double up;
  // the extra suggestion line is meaningful only for attention, where hint is the
  // detector's message (e.g. «осмотр проведён частично: опишите живот»).
  const showSuggest = node.status === 'attention' && node.hint.trim().length > 0;

  const insert = (text: string) => onInsert(node.criterion_id, text);

  return (
    <>
      {node.expects && <p className="pw-node__expects">{node.expects}</p>}

      {showSuggest && (
        <div className="pw-node__suggest">
          <span className="caps pw-node__suggest-label">Можно дополнить</span>
          <p className="pw-node__suggest-text">{node.hint}</p>
        </div>
      )}

      {node.templates.length > 0 && (
        <div className="pw-node__inserts">
          <span className="caps pw-node__inserts-label">Можно вставить</span>
          <div className="pw-chips">
            {node.templates.map((text) => (
              <Chip key={text} text={text} onClick={() => insert(text)} />
            ))}
          </div>
        </div>
      )}

      {node.options.map((group) => (
        <div className="pw-node__inserts" key={group.group}>
          <span className="caps pw-node__inserts-label">{group.group}</span>
          <div className="pw-chips">
            {group.items.map((text) => (
              <Chip key={text} text={text} onClick={() => insert(text)} />
            ))}
          </div>
        </div>
      ))}

      {(node.templates.length > 0 || node.options.length > 0) && (
        <p className="pw-node__free">
          Подсказки по клинрекомендациям. Свободный ввод сохраняется.
        </p>
      )}
    </>
  );
}

function Chip({ text, onClick }: { text: string; onClick: () => void }) {
  return (
    <button
      type="button"
      className="pw-chip"
      title="Вставить в раздел протокола"
      onClick={onClick}
    >
      <span className="pw-chip__plus" aria-hidden="true">
        +
      </span>
      <span className="pw-chip__text">{text}</span>
    </button>
  );
}

export default PathwayPanel;
