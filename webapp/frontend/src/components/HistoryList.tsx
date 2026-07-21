/**
 * «Предыдущие проверки» — the history of analysed protocols, rendered as a vertical
 * timeline.
 *
 * Three render branches, always: loading, empty, list. A bare blank area is never an
 * acceptable frame — on a slow first load it reads as a broken app, and on an empty
 * account it reads as a lost one.
 *
 * The component does not fetch. Deletion is optimistic HERE (the row disappears the
 * moment it is clicked) while the request, its 404 tolerance and the refetch live in
 * App, which owns the data. The `finally` below is the other half of that contract: it
 * releases the optimistic hide whether the parent's delete succeeded or failed, so a
 * failed delete puts the row back instead of losing it from the UI until reload.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { ProtocolCard } from '../types';
import { formatDate, pluralizeRu } from '../lib/format';
import { ScoreChip } from './ScoreChip';
import './HistoryList.css';

export interface HistoryListProps {
  protocols: ProtocolCard[];
  isLoading: boolean;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void | Promise<void>;
}

/** Card weight follows the verdict: a poor protocol earns a black border and a hard
 *  shadow, a medium one a soft grey edge, a good one nothing at all. */
function tierOf(card: ProtocolCard): 'defect' | 'risk' | 'norm' {
  if (card.score === null) return 'norm';
  if (card.score.band === 'poor') return 'defect';
  if (card.score.band === 'medium') return 'risk';
  return 'norm';
}

export function HistoryList({ protocols, isLoading, onOpen, onDelete }: HistoryListProps) {
  const [removingIds, setRemovingIds] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const handleDelete = useCallback(
    async (id: string) => {
      setError(null);
      setRemovingIds((prev) => new Set(prev).add(id));
      try {
        await onDelete(id);
      } catch {
        if (mountedRef.current) setError('Не удалось удалить протокол. Попробуйте ещё раз.');
      } finally {
        if (mountedRef.current) {
          setRemovingIds((prev) => {
            const next = new Set(prev);
            next.delete(id);
            return next;
          });
        }
      }
    },
    [onDelete],
  );

  const visible = protocols.filter((card) => !removingIds.has(card.id));

  return (
    <section className="history" aria-labelledby="history-heading" aria-busy={isLoading}>
      <header className="history__header">
        <h2 className="caps history__eyebrow" id="history-heading">
          Предыдущие проверки
        </h2>
        {/* Counts `visible`, not `protocols`: an optimistic delete hides the row
            immediately but the parent's list only shrinks after the refetch, and a
            header reading "1 протокол" above the empty state is worse than a count
            that ticks down a beat early. */}
        {!isLoading && visible.length > 0 && (
          <span className="history__count count" data-numeric>
            {visible.length} {pluralizeRu(visible.length, ['протокол', 'протокола', 'протоколов'])}
          </span>
        )}
      </header>

      {error !== null && (
        <p className="history__error" role="alert">
          {error}
        </p>
      )}

      {isLoading ? (
        <HistorySkeleton />
      ) : visible.length === 0 ? (
        <HistoryEmpty />
      ) : (
        <ol className="history__items">
          {visible.map((card) => (
            <li className="history__item" key={card.id} data-tier={tierOf(card)}>
              <article className="history-card" data-tier={tierOf(card)}>
                <div className="history-card__body">
                  <h3 className="history-card__title">
                    {/* The stretched-link pattern: one real button for "open", expanded
                        by ::after to cover the card. Keeps the whole card clickable
                        without nesting the delete button inside another button. */}
                    <button
                      type="button"
                      className="history-card__open"
                      onClick={() => onOpen(card.id)}
                    >
                      {card.title}
                    </button>
                  </h3>

                  <p className="history-card__meta">
                    <time className="history-card__date" dateTime={card.updated_at}>
                      {formatDate(card.updated_at)}
                    </time>
                    <span className="history-card__sep" aria-hidden="true">
                      ·
                    </span>
                    <span className="history-card__defects count" data-numeric>
                      {card.defect_count}{' '}
                      {pluralizeRu(card.defect_count, ['дефект', 'дефекта', 'дефектов'])}
                    </span>
                    {card.stale && (
                      /* A card claiming 92 for a protocol the user has since gutted is
                         the worst failure mode in the demo. Say so, in place. */
                      <span className="history-card__stale">
                        <span className="history-card__stale-dot" aria-hidden="true" />
                        анализ устарел
                      </span>
                    )}
                  </p>
                </div>

                <div className="history-card__side">
                  <ScoreChip score={card.score} size="sm" stale={card.stale} />
                  <button
                    type="button"
                    className="history-card__delete"
                    aria-label={`Удалить протокол «${card.title}»`}
                    title="Удалить"
                    onClick={() => void handleDelete(card.id)}
                  >
                    ✕
                  </button>
                </div>
              </article>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

/** Placeholder rows keep the timeline rule and page height stable while loading, so
 *  the real list does not shove the page down when it lands. */
function HistorySkeleton() {
  return (
    <ol className="history__items" aria-hidden="true">
      {[0, 1, 2].map((i) => (
        <li className="history__item" key={i}>
          <article className="history-card history-card--skeleton">
            <div className="history-card__body">
              <span className="history-card__skeleton-line history-card__skeleton-line--title" />
              <span className="history-card__skeleton-line history-card__skeleton-line--meta" />
            </div>
            <span className="history-card__skeleton-chip" />
          </article>
        </li>
      ))}
    </ol>
  );
}

function HistoryEmpty() {
  return (
    <div className="history__empty">
      <p className="history__empty-title">Здесь пока пусто</p>
      <p className="history__empty-hint">
        Загрузите протокол приёма или создайте его с нуля — проверенные документы
        появятся в этом списке.
      </p>
    </div>
  );
}

export default HistoryList;
