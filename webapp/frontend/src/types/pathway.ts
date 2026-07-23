/**
 * Wire contract for the «Ассистент врача» clinical-path panel — the TypeScript mirror of
 * `webapp/models_pathway.py`.
 *
 * Second product of the case, on the same engine as the supervisor tool. The supervisor
 * (see `types/index.ts`) reports defects after the fact; the assistant leads the doctor
 * along the clinical path during the appointment. Mechanically it is the SAME defect
 * detector turned inside out: an empty section becomes «fill this in», a partial one shows
 * the detector's own message, a clean one is a passed step.
 *
 * Field names and optionality match the JSON on the wire exactly. `?` means the key may be
 * absent; `| null` means the key is present and explicitly null — here `active_id` is
 * always present and null when the whole path is passed. Change this file and
 * `webapp/models_pathway.py` in lockstep.
 */

import type { FormFieldValue } from './index';

/* --- Vocabulary ----------------------------------------------------------- */

/**
 * Status of one clinical-path node.
 *   pending   — the section is empty, the step is not done yet; hint = what is expected.
 *   attention — the section is filled but the detector found a defect; hint = its message.
 *   done      — the section is filled and clean; the step is passed (render it green).
 *   locked    — a node after the diagnosis while no K29 diagnosis is set: the path is
 *               collapsed and the hint tells the doctor to make the diagnosis first.
 * Style by value via a lookup, never by string-matching in a component.
 */
export type NodeStatus = 'pending' | 'attention' | 'done' | 'locked';

/* --- Graph ---------------------------------------------------------------- */

/**
 * A titled group of click-to-insert variants for a node.
 *
 * Used by the H. pylori diagnostics node (invasive vs. non-invasive) and the therapy node
 * (triple / quad regimens). These are guideline-backed SUGGESTIONS: the customer's hard
 * requirement is that the doctor's free text is never forced into a choice and is always
 * saved, so offer these for insertion, never selection.
 */
export interface PathwayOptionGroup {
  group: string;
  items: string[];
}

/**
 * One step of the clinical path.
 *
 * Static fields (`id`..`order`, `criteria`) come from the graph data; `status`/`hint` are
 * computed per protocol by the backend. In the raw graph from the definition endpoint they
 * carry neutral defaults (`status: 'pending'`, `hint: ''`).
 *
 * `criterion_id` is the primary protocol section the node binds to — scroll the form to
 * that field when the node is active. `criteria` is every section that affects the node's
 * status; it equals `[criterion_id]` for all nodes except `hp_diagnostics`, which spans
 * «lab + instrumental» with any-of semantics (one modality suffices).
 */
export interface PathwayNode {
  id: string;
  title: string;
  criterion_id: string;
  /** Every section feeding this node's status. Usually `[criterion_id]`; the H. pylori
   *  node lists both «lab» and «instrumental» (any-of). */
  criteria: string[];
  /** The pending-hint: what the doctor is expected to add when the section is empty. */
  expects: string;
  /** Click-to-insert phrases (guideline-backed). Never imposed; free text still wins. */
  templates: string[];
  /** Grouped variants for insertion; empty for nodes that only offer flat templates. */
  options: PathwayOptionGroup[];
  order: number;
  status: NodeStatus;
  /** What to show the doctor now: `expects` when pending, the detector's message when
   *  attention, the lock explanation when locked, empty when done. */
  hint: string;
}

/**
 * The clinical path laid over one concrete protocol.
 *
 * `icd` is the МКБ-10 string read from the protocol. `nodes` are the graph nodes with
 * computed `status`/`hint`. `active_id` is the first node not yet `done` (what the doctor
 * should do now), or null when the whole path is passed. `progress` is the fraction of
 * nodes `done`, 0..1.
 */
export interface PathwayState {
  icd: string;
  nodes: PathwayNode[];
  active_id: string | null;
  progress: number;
}

/**
 * The raw clinical-path graph, independent of any protocol — a preview of the steps.
 * Its nodes carry the neutral default `status`/`hint`; POST /api/pathway to get real ones.
 */
export interface PathwayDefinition {
  schema_version: number;
  icd_prefix: string;
  title: string;
  nodes: PathwayNode[];
}

/* --- Requests and responses ----------------------------------------------- */

/**
 * POST /api/pathway — compute node statuses for `values`.
 *
 * STATELESS: send the current form `values` (unsaved edits included, so the panel updates
 * while the doctor types) and get back the whole `PathwayState`. This is the debounced
 * per-keystroke call, the role `/api/analyze` plays for the supervisor tool.
 *
 * `icd10` is a convenience: when given it overrides `values.icd10`, so a client keeping the
 * МКБ-10 code outside the form values need not splice it in. When omitted the code is read
 * from `values.icd10`. The K29 diagnosis in that code is what unrolls the graph.
 */
export interface PathwayRequest {
  values: Record<string, FormFieldValue>;
  icd10?: string;
}

/** POST /api/pathway — the computed clinical-path state. */
export interface PathwayResponse {
  pathway: PathwayState;
}

/** GET /api/pathway/definition/{icd_prefix} — the raw graph for previewing the steps. */
export type PathwayDefinitionResponse = PathwayDefinition;
