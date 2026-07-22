/**
 * Presentation helpers: dates, Russian plurals, and the names of the CSS custom
 * properties that carry status colour.
 *
 * Pure functions over plain data — no React, no DOM. The colour helpers return the NAME
 * of a token rather than a hex value, so that this file never becomes a second place
 * where the palette is defined. `design/tokens.css` stays the only one.
 */

import type { BandId, Severity, StatusId } from '../types';

/* --- Dates ---------------------------------------------------------------- */

/** Shown when a timestamp is missing or unparseable. An em dash reads as "no value",
 *  where an empty cell reads as a rendering bug. */
const NO_VALUE = '—';

const DATE_TIME: Intl.DateTimeFormatOptions = {
  day: '2-digit',
  month: '2-digit',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
};

const DATE_ONLY: Intl.DateTimeFormatOptions = {
  day: '2-digit',
  month: '2-digit',
  year: 'numeric',
};

function parseIso(iso: string | null | undefined): Date | null {
  if (typeof iso !== 'string' || iso.length === 0) return null;
  const parsed = new Date(iso);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

/**
 * An ISO timestamp as `дд.мм.гггг, чч:мм` in the user's local time.
 *
 * The backend sends timezone-aware ISO strings, so the conversion is the browser's job
 * and no offset arithmetic happens here. A value that will not parse renders as an em
 * dash instead of "Invalid Date" — a history row with a broken timestamp is still a row
 * the doctor can open.
 */
export function formatDate(iso: string | null | undefined): string {
  const date = parseIso(iso);
  if (date === null) return NO_VALUE;
  return date.toLocaleString('ru-RU', DATE_TIME);
}

/** The same, without the time. For the protocol's own «дата приёма», where a clock
 *  reading would be noise. */
export function formatDay(iso: string | null | undefined): string {
  const date = parseIso(iso);
  if (date === null) return NO_VALUE;
  return date.toLocaleDateString('ru-RU', DATE_ONLY);
}

/* --- Russian plurals ------------------------------------------------------ */

/**
 * The Russian plural form for `count`.
 *
 * Returns the WORD ONLY, not the number, so callers compose the two themselves:
 * `{n} {pluralizeRu(n, [...])}`. Some places want a differently formatted number
 * (tabular figures, a «+» prefix) and gluing them together here would take that away.
 *
 * `forms` is [one, few, many]:
 *   1 дефект · 2 дефекта · 5 дефектов
 * The rule is the standard Russian one, including the 11-14 exception that catches
 * naive implementations: 11 takes «дефектов», not «дефект».
 */
export function pluralizeRu(count: number, forms: readonly [string, string, string]): string {
  const n = Math.abs(Math.trunc(count));
  const lastTwo = n % 100;
  if (lastTwo >= 11 && lastTwo <= 14) return forms[2];

  const last = n % 10;
  if (last === 1) return forms[0];
  if (last >= 2 && last <= 4) return forms[1];
  return forms[2];
}

/* --- Labels --------------------------------------------------------------- */

/**
 * Russian label for a score band.
 *
 * The dictionary from `/api/bootstrap` is the authoritative source for these strings,
 * and a component holding a `Dictionary` should read the label from it. This exists for
 * the components that legitimately do not — a score chip renders from a `Score` alone —
 * and for the moment before bootstrap has resolved.
 */
export function bandLabel(band: BandId): string {
  switch (band) {
    case 'good':
      return 'Хороший';
    case 'medium':
      return 'Средний';
    case 'poor':
      return 'Плохой';
  }
}

/** Russian label for a criterion status. Same caveat as `bandLabel`: prefer the
 *  dictionary when one is at hand. */
export function statusLabel(status: StatusId): string {
  switch (status) {
    case 'зелёный':
      return 'Зелёный';
    case 'жёлтый':
      return 'Жёлтый';
    case 'красный':
      return 'Красный';
  }
}

/** Russian label for a defect's severity. A defect is never «зелёный» — the absence of
 *  defects is what makes a criterion green — so these two cases are the whole vocabulary. */
export function severityLabel(severity: Severity): string {
  return severity === 'красный' ? 'Красный' : 'Жёлтый';
}

/* --- Colour tokens -------------------------------------------------------- */

/**
 * `solid` fills a chip; `ink` is for text and borders, which need more contrast than a
 * fill does against the bone background.
 */
export type ColorTone = 'solid' | 'ink';

/**
 * The name of the custom property carrying a band's colour, e.g. `--band-good-solid`.
 *
 * The NAME, not the value: the caller writes it into a `var()` or a style property, and
 * the hex stays in `design/tokens.css`. A helper that returned `#2E9E5B` would be a
 * second palette, and the two would drift apart the first time a colour was tuned.
 */
export function scoreColorVar(band: BandId, tone: ColorTone = 'solid'): string {
  return `--band-${band}-${tone}`;
}

/** The same for a criterion status: `--status-risk-ink` and friends. */
export function statusColorVar(status: StatusId, tone: ColorTone = 'solid'): string {
  return `--status-${status}-${tone}`;
}

/** Ready to drop into a style object: `{ color: colorRef(scoreColorVar(band, 'ink')) }`. */
export function colorRef(customProperty: string): string {
  return `var(${customProperty})`;
}
