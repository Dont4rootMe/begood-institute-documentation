/**
 * Wire contract — the TypeScript mirror of `webapp/models.py`.
 *
 * Field names and optionality match the JSON on the wire exactly. `?` means the key
 * may be absent; `| null` means the key is present and explicitly null. The two are
 * NOT interchangeable here: the form schema omits keys that do not apply to a field
 * type, while a report always carries `anchor`, `score` and `error` keys even when
 * their value is null ("checked, nothing to point at" differs from "not checked").
 *
 * Change this file and `webapp/models.py` in lockstep.
 */

/* --- Closed vocabularies -------------------------------------------------- */

/**
 * Quality verdict for a criterion, and severity of a defect.
 *
 * These are the RUSSIAN COLOUR WORDS, not latin tokens, because §6 of the ТЗ fixes the
 * output format down to the literal `{"Жалобы": {"статус": "жёлтый", ...}}`. A latin id
 * would have to be translated on the way out, putting the same fact in two places.
 * Note «жёлтый» carries ё — the reference справочник spells it that way and it is
 * compared literally. Style by id via a lookup in the design tokens; never by string
 * matching in a component.
 */
export type StatusId = 'зелёный' | 'жёлтый' | 'красный';

/** Severity of a defect definition — a subset of StatusId. A defect is never «зелёный»:
 *  the absence of defects is what makes a criterion green. */
export type Severity = 'жёлтый' | 'красный';

/** Where a defect definition came from. `dataset_only` marks the two formulations the
 *  labelled dataset uses but the customer's reference.xlsx omits — the discrepancy is
 *  carried rather than absorbed. Scoring treats both identically. */
export type DefectSource = 'reference' | 'dataset_only';

/** Overall score band. Ids stay latin — they are keys, not display text. */
export type BandId = 'good' | 'medium' | 'poor';

/** The word the ТЗ prints under «уровень», and a `Band`'s `label`. Render this; never
 *  map `BandId` to Russian in a component. */
export type Level = 'хороший' | 'средний' | 'плохой';

/**
 * Which engine tier produced or describes something.
 * `light` is cheap and runs on every keystroke (debounced ~500ms); `heavy` is
 * expensive (LLM etc.) and runs on field blur and the explicit «Проверить» button.
 * Both are real analysis — the split is cost/latency, not technique.
 */
export type TierId = 'light' | 'heavy';

/** Freshness of a tier's result relative to the protocol as it stands right now. */
export type TierStatus = 'fresh' | 'stale' | 'error';

/**
 * The six form field types. This set is closed.
 *
 * The shipped form is ten scalar fields — three `text` and seven `textarea`. The other
 * four are unused today, not deprecated: the renderer supports them and the free-text
 * sections could grow structure later.
 */
export type FieldType = 'text' | 'textarea' | 'date' | 'select' | 'list' | 'table';

/** Column types available inside a `table` field. */
export type ColumnType = 'text' | 'date' | 'select';

/**
 * The ONE place a status becomes a DOM/CSS token.
 *
 * `StatusId` is Russian because the ТЗ prints it verbatim, but `data-severity="жёлтый"`
 * and a CSS selector to match it are a bad trade: the ё/е spelling that is load-bearing
 * in the output becomes a silent styling failure the moment anyone retypes it. So
 * components set `data-severity={STATUS_SLUG[status]}` and stylesheets match the latin
 * slug. Text shown to the user comes from `StatusDef.label`, never from this map.
 *
 * This is the only runtime value in this file, and it earns its place: the alternative
 * is every component inventing the same conversion slightly differently.
 */
export const STATUS_SLUG: Record<StatusId, 'green' | 'yellow' | 'red'> = {
  'зелёный': 'green',
  'жёлтый': 'yellow',
  'красный': 'red',
};

/**
 * One field's value.
 *   scalar fields (text/textarea/date/select) -> string
 *   list fields                               -> string[]
 *   table fields                              -> Array<Record<columnId, string>>
 * Everything is a string at the leaves: this is free-text medical documentation and
 * coercing types would lose what the doctor actually typed.
 */
export type FormFieldValue = string | string[] | Array<Record<string, string>>;

/* --- Dictionary ----------------------------------------------------------- */

/**
 * One of the seven weighted criteria. Weights sum to exactly 100; `order` is the
 * display order, so the client never sorts by weight itself.
 *
 * `code` is the customer's own criterion code from reference.xlsx (101-112) — how the
 * medical side refers to a criterion in correspondence. `label` is the Russian name
 * verbatim from that file and doubles as the key under «критерии» in the §6 output, so
 * it is data rather than decoration: it reads «Анамнез текущего заболевания», and the
 * shorter «Анамнез заболевания» matches nothing.
 */
export interface Criterion {
  id: string;
  code: string;
  label: string;
  weight: number;
  order: number;
}

/** Display definition of a status. Colours are NOT here — statuses are semantic and
 *  are styled by id from `design/tokens.css`. `label` is the capitalised chip form
 *  («Жёлтый»); `id` is the lowercase word §6 prints verbatim. */
export interface StatusDef {
  id: StatusId;
  label: string;
}

/** A score band with an INCLUSIVE range (`min <= total <= max`). Kept as data so the
 *  boundary policy stays a one-line edit — the ТЗ's ranges leave 59 uncovered and that
 *  question is still open with the customer. */
export interface Band {
  id: BandId;
  label: Level;
  min: number;
  max: number;
}

/** An entry in the CLOSED defect dictionary (64 entries). The engine may only emit these
 *  codes, and `label` is the canonical formulation character-for-character as the
 *  customer wrote it — never reflow, re-case or tidy it for display. */
export interface DefectDef {
  code: string;
  criterion_id: string;
  severity: Severity;
  label: string;
  source: DefectSource;
}

/** The full reference vocabulary, delivered once at bootstrap. */
export interface Dictionary {
  schema_version: number;
  criteria: Criterion[];
  statuses: StatusDef[];
  bands: Band[];
  defects: DefectDef[];
}

/* --- Form schema ---------------------------------------------------------- */

/** One option of a `select` field or a `select` table column. */
export interface SelectOption {
  value: string;
  label: string;
}

/** A column of a `table` field. Discriminated on `type` so `options` is required
 *  exactly when the column is a select. */
export type TableColumn =
  | { id: string; label: string; type: 'text' }
  | { id: string; label: string; type: 'date' }
  | { id: string; label: string; type: 'select'; options: SelectOption[] };

/**
 * Keys shared by every field.
 *
 * `criterion_id` binds a field to a quality criterion; it is absent on header fields
 * (patient/doctor metadata), which are not graded. This binding is what lets the
 * sidebar show which fields a criterion covers, and what lets anchors be validated
 * server-side.
 */
interface FormFieldBase {
  id: string;
  label: string;
  criterion_id?: string;
}

export interface TextField extends FormFieldBase {
  type: 'text';
}

export interface TextareaField extends FormFieldBase {
  type: 'textarea';
  /** Preferred height in rows. Absent means the component decides. */
  rows?: number;
}

export interface DateField extends FormFieldBase {
  type: 'date';
}

export interface SelectField extends FormFieldBase {
  type: 'select';
  options: SelectOption[];
}

/** A dynamic list of plain strings. Value type: `string[]`. */
export interface ListField extends FormFieldBase {
  type: 'list';
  /** Label for a single item, shown on the add button / row affordance. */
  item_label?: string;
}

/** A dynamic table. Value type: `Array<Record<columnId, string>>`. */
export interface TableField extends FormFieldBase {
  type: 'table';
  columns: TableColumn[];
}

/** Discriminated union over `type` covering all six field types. */
export type FormField =
  | TextField
  | TextareaField
  | DateField
  | SelectField
  | ListField
  | TableField;

/** A titled group of fields, rendered as one block of the form. */
export interface FormSection {
  id: string;
  title: string;
  fields: FormField[];
}

/**
 * The whole protocol form definition: three metadata fields (Пол, Возраст, МКБ-10) plus
 * seven textareas named exactly after the criteria. No tables, lists, dates or names —
 * the source protocols are anonymised free text.
 *
 * `_note` is an editorial comment carried verbatim from `data/form_schema.json`. It is
 * addressed to whoever edits that file, not to the user; nothing renders it.
 */
export interface FormSchema {
  schema_version: number;
  _note?: string;
  sections: FormSection[];
}

/* --- Protocol ------------------------------------------------------------- */

/**
 * A stored protocol document.
 *
 * `updated_at` doubles as the optimistic-concurrency token: echo back the one you
 * last received on save, and the server answers 409 if it has moved on since.
 */
export interface ProtocolDoc {
  schema_version: number;
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  form_schema_version: number;
  values: Record<string, FormFieldValue>;
}

/**
 * A protocol as it appears in the history list — enough to render a row without
 * fetching the document.
 *
 * `score` is null when the protocol has never been analysed. `stale` means the stored
 * report ran against different content than the protocol now holds, so the score and
 * defect count describe an older version of the text.
 */
export interface ProtocolCard {
  id: string;
  title: string;
  updated_at: string;
  score: Score | null;
  defect_count: number;
  stale: boolean;
}

/* --- Report --------------------------------------------------------------- */

/**
 * A pointer to the exact fragment of protocol text a defect is about.
 *
 * `field_id` is a form field id — "complaints", "medications", "main_diagnosis". The
 * path syntax also covers nested values, unused by today's all-scalar form:
 *   "allergies[0]"               -> item 0 of a list field
 *   "medications_list[1].dose"   -> row 1, column "dose" of a table field
 *
 * `start`/`end` are half-open character offsets into that value's string, so that
 * `value.slice(start, end) === quote` held at analysis time.
 *
 * Offsets go stale the instant the user types above them; the quote does not. Resolve
 * an anchor by trusting offsets first, falling back to searching for `quote`, and if
 * both fail render the defect WITHOUT a highlight — never highlight the wrong span.
 */
export interface Anchor {
  field_id: string;
  start: number;
  end: number;
  quote: string;
}

/**
 * One finding.
 *
 * `message` is the protocol-specific phrasing to show the specialist; the generic
 * wording is the dictionary `label` for `code`. `anchor` is null when the finding is
 * about an absence and there is nothing to highlight.
 *
 * `data` is deliberately untyped so the engine can attach new kinds of structured
 * evidence without a frontend type change. Narrow it at the point of use.
 *
 * `fix_suggestion` is a short LLM-written «как исправить» hint the heavy tier attaches
 * (see backend `heavy/fix_advice`). It is null on light-tier, per-keystroke defects and
 * on any the advisor did not reach, so render it only when present.
 */
export interface Defect {
  id: string;
  code: string;
  criterion_id: string;
  severity: Severity;
  tier: TierId;
  message: string;
  anchor: Anchor | null;
  data: Record<string, unknown>;
  fix_suggestion: string | null;
}

/**
 * The verdict for one criterion.
 *
 * All seven always appear, including «зелёный» ones with an empty `defect_ids` — an
 * empty green row is information ("this was checked and it is fine").
 *
 * `status` is the WORST severity among this criterion's defects. `earned` is `weight`
 * minus this criterion's SINGLE deduction — a criterion is charged for its worst defect
 * only, never for the sum of them, so five missing dosages cost exactly what one costs.
 * The engine owns that arithmetic: the frontend must NEVER recompute weights or totals.
 */
export interface CriterionResult {
  id: string;
  label: string;
  weight: number;
  status: StatusId;
  earned: number;
  defect_ids: string[];
}

/**
 * Total score 0-100 and the band it falls into.
 *
 * `total` is §6's «балл». To show §6's «уровень», look `band` up in `Dictionary.bands`
 * and render that entry's `label` — the mapping is data, so a shifted boundary or a
 * renamed grade never needs a frontend change.
 */
export interface Score {
  total: number;
  band: BandId;
}

/**
 * Provenance and freshness of one tier's contribution to a report.
 *
 * The tiers run at different moments, so parts of a report have different ages.
 * `content_hash` is the hash of the protocol content this tier actually ran against;
 * the server compares it to the current protocol to set `status`. Show a stale marker
 * when it is `stale`, so a chip never keeps claiming a problem already fixed.
 */
export interface TierInfo {
  engine: string;
  generated_at: string;
  content_hash: string;
  status: TierStatus;
  error: string | null;
}

/** Per-tier provenance. `heavy` is null until the heavy tier has run. */
export interface ReportTiers {
  light: TierInfo;
  heavy: TierInfo | null;
}

/**
 * A complete analysis result.
 *
 * `defects` is a FLAT list alongside the nested `criteria` — deliberately, so the UI
 * resolves `CriterionResult.defect_ids` against it by id and never walks a tree.
 */
export interface Report {
  schema_version: number;
  protocol_id: string;
  dictionary_version: number;
  score: Score;
  criteria: CriterionResult[];
  defects: Defect[];
  tiers: ReportTiers;
}

/* --- Requests and responses ----------------------------------------------- */

/** GET /api/bootstrap — everything needed to render the first frame in one trip. */
export interface BootstrapResponse {
  dictionary: Dictionary;
  form_schema: FormSchema;
  protocols: ProtocolCard[];
  /**
   * Extensions this build can import, e.g. [".csv", ".json", ".xlsx"]. Server-supplied
   * rather than hardcoded in the client, so registering a new parser stays a one-line
   * backend change and the file picker follows it automatically.
   *
   * Optional so a client built against an older backend still runs — UploadZone falls
   * back to its own list when this is absent.
   */
  upload_extensions?: string[];
}

/** POST /api/protocols — create a blank protocol ("создать с нуля"). */
export interface CreateProtocolRequest {
  title?: string;
}

/** POST /api/protocols and /api/protocols/import — id of the new protocol. Only the
 *  id comes back: navigate to it and fetch, so there is one load path. */
export interface CreateProtocolResponse {
  id: string;
  /**
   * What the importer could not make sense of, in user-facing Russian. Empty for a
   * blank protocol and for a clean import.
   *
   * A partial parse is the intended outcome rather than a failure — but only if the
   * specialist is told which fields did not arrive, otherwise it is silent data loss.
   */
  warnings?: string[];
}

/** GET /api/protocols — the history list. */
export interface ProtocolListResponse {
  protocols: ProtocolCard[];
}

/** GET /api/protocols/{id} — the document plus its last stored report. `report` is
 *  null when never analysed; a non-null report may still be stale per tier. */
export interface ProtocolDetailResponse {
  protocol: ProtocolDoc;
  report: Report | null;
}

/** PUT /api/protocols/{id} — persist edited values. `updated_at` is the token you
 *  last saw; the server answers 409 if the stored protocol is newer. */
export interface SaveProtocolRequest {
  values: Record<string, FormFieldValue>;
  updated_at: string;
}

/** PUT /api/protocols/{id} — the saved document and its new concurrency token. */
export interface SaveProtocolResponse {
  protocol: ProtocolDoc;
  updated_at: string;
}

/**
 * POST /api/analyze — run the requested tiers over `values`.
 *
 * STATELESS with respect to tiers: the caller says which tiers to run and gets a
 * report built from exactly those. `['light']` is the debounced per-keystroke call;
 * `['light', 'heavy']` is blur and the «Проверить» button.
 *
 * `values` — not an id — is the input, so unsaved edits can be checked. When
 * `protocol_id` is given the report is also persisted against that protocol.
 */
export interface AnalyzeRequest {
  protocol_id?: string;
  values: Record<string, FormFieldValue>;
  tiers: TierId[];
  /** Тумблер «реальное решение»: false — заглушки (по умолчанию), true — реальные
   *  движки (light-plus + rag-heavy: правила + RAG + LLM). Действует на один запрос. */
  real_engines?: boolean;
}

/** POST /api/analyze — the resulting report. */
export interface AnalyzeResponse {
  report: Report;
}

/** DELETE /api/protocols/{id} — acknowledgement. Idempotent. */
export interface DeleteResponse {
  ok: boolean;
}

/** Body of any non-2xx response. `code` is a stable machine-readable slug. */
export interface ErrorResponse {
  detail: string;
  code?: string;
}
