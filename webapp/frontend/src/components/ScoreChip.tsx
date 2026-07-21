/**
 * The score badge: "74 · Средний".
 *
 * Used at `sm` in the history list and at `lg` on the report screen — one component so
 * the two never drift apart.
 *
 * Colour comes from `data-band`, not from a prop or an inline style: statuses and bands
 * are semantic, and `ScoreChip.css` owns what each one looks like. That is also why the
 * component never reads the dictionary's band ranges — the ENGINE decides which band a
 * total falls into, and the frontend only renders the answer.
 */

import type { Score } from '../types';
import { bandLabel } from '../lib/format';
import './ScoreChip.css';

export interface ScoreChipProps {
  /** null when the protocol has never been analysed. */
  score: Score | null;
  size?: 'sm' | 'lg' | undefined;
  /** Marks the chip as describing an older version of the text. */
  stale?: boolean | undefined;
  className?: string | undefined;
}

export function ScoreChip({ score, size = 'sm', stale = false, className }: ScoreChipProps) {
  const classes = ['score-chip', className].filter(Boolean).join(' ');

  // "Never analysed" is a real state, not a zero. Rendering 0 here would read as a
  // catastrophic protocol when in fact nothing has been checked yet.
  if (score === null) {
    return (
      <span className={classes} data-band="none" data-size={size}>
        <span className="score-chip__band">Не проверен</span>
      </span>
    );
  }

  const label = bandLabel(score.band);

  return (
    <span
      className={classes}
      data-band={score.band}
      data-size={size}
      data-stale={stale ? 'true' : undefined}
      aria-label={`Оценка ${score.total} из 100 — ${label}`}
    >
      <span className="score-chip__value tabular">{score.total}</span>
      <span className="score-chip__sep" aria-hidden="true">
        ·
      </span>
      <span className="score-chip__band">{label}</span>
    </span>
  );
}

export default ScoreChip;
