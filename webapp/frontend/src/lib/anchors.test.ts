/**
 * Anchor resolution and highlight segmentation — the client half of the anchor contract.
 *
 * An anchor carries both offsets and the quoted text, and it does so because the two
 * fail in opposite directions. Offsets are exact but go stale the instant the user
 * types a character above them; the quote survives editing but cannot say *which*
 * occurrence it meant. `locate` therefore runs a three-step ladder:
 *
 *   1. trust the offsets if they still slice to the quote;
 *   2. otherwise search for the quote;
 *   3. otherwise give up and return null.
 *
 * Step 3 is the one that matters most. Returning null makes the UI render the defect
 * with no highlight — which is honest — whereas any attempt to guess would paint a red
 * underline under words the doctor never wrote. In a tool whose whole proposition is
 * "AI suggests, the specialist decides", a highlight pointing at innocent text costs
 * more trust than a missing highlight ever could.
 *
 * `segment` then flattens a set of possibly-overlapping spans into a contiguous,
 * non-overlapping run of pieces, because that is what a `<mark>`-based mirror can
 * actually render: HTML has no way to express two overlapping elements.
 */

import { describe, expect, it } from 'vitest';

import type { Anchor, FormFieldValue } from '../types';
import { locate, segment, type HighlightSpan } from './anchors';

type Values = Record<string, FormFieldValue>;

const COMPLAINTS = 'Головная боль в затылочной области, тошнота.';

function makeValues(): Values {
  return {
    complaints_text: COMPLAINTS,
    icd10_code: 'I10',
    allergies: ['Пенициллин — крапивница', 'Пыльца берёзы — ринит'],
    medications_list: [
      { drug: 'Периндоприл', dose: '5 мг', duration: 'длительно' },
      { drug: 'Индапамид', dose: '', duration: '3 месяца' },
    ],
  };
}

function anchorAt(fieldId: string, start: number, end: number, quote: string): Anchor {
  return { field_id: fieldId, start, end, quote };
}

/** Build an anchor whose offsets are correct for `text`, the way an engine would. */
function anchorFor(fieldId: string, text: string, quote: string): Anchor {
  const start = text.indexOf(quote);
  expect(start).toBeGreaterThanOrEqual(0);
  return anchorAt(fieldId, start, start + quote.length, quote);
}

describe('locate — trusting offsets', () => {
  it('uses the offsets when they still slice to the quote', () => {
    const values = makeValues();
    const anchor = anchorFor('complaints_text', COMPLAINTS, 'затылочной');

    expect(locate(values, anchor)).toEqual({
      start: anchor.start,
      end: anchor.end,
      source: 'offsets',
    });
  });

  it('counts in characters, not bytes', () => {
    // Cyrillic is two bytes per character in UTF-8. An implementation that had picked
    // up a byte offset somewhere would land at roughly double the correct index and
    // silently fall through to the quote search, hiding the bug behind a right answer.
    const values = makeValues();

    expect(locate(values, anchorAt('complaints_text', 0, 8, 'Головная'))).toEqual({
      start: 0,
      end: 8,
      source: 'offsets',
    });
  });

  it('resolves a list item by index', () => {
    const values = makeValues();
    const anchor = anchorFor('allergies[0]', 'Пенициллин — крапивница', 'крапивница');

    expect(locate(values, anchor)?.source).toBe('offsets');
  });

  it('resolves a table cell by row and column', () => {
    const values = makeValues();
    const anchor = anchorFor('medications_list[0].duration', 'длительно', 'длительно');

    expect(locate(values, anchor)).toEqual({ start: 0, end: 9, source: 'offsets' });
  });
});

describe('locate — falling back to the quote', () => {
  it('finds the quote after text was inserted above the anchor', () => {
    // The defining scenario: the doctor adds a sentence at the top of the field and
    // every offset below it is now wrong by that many characters.
    const anchor = anchorFor('complaints_text', COMPLAINTS, 'затылочной');
    const prefix = 'Обратилась впервые. ';
    const values: Values = { complaints_text: prefix + COMPLAINTS };

    expect(locate(values, anchor)).toEqual({
      start: prefix.length + anchor.start,
      end: prefix.length + anchor.end,
      source: 'quote',
    });
  });

  it('finds the quote after text was deleted above the anchor', () => {
    const values: Values = { complaints_text: 'боль в затылочной области.' };
    const anchor = anchorFor('complaints_text', COMPLAINTS, 'затылочной');

    expect(locate(values, anchor)).toEqual({ start: 7, end: 17, source: 'quote' });
  });

  it('does not trust offsets that slice to different text', () => {
    // The most dangerous shape of drift: the offsets are still in range, so a naive
    // implementation happily highlights whatever now sits at those indices.
    const values: Values = { complaints_text: 'Одышка при нагрузке. затылочной боли нет.' };
    const anchor = anchorFor('complaints_text', COMPLAINTS, 'затылочной');
    const located = locate(values, anchor);

    expect(located?.source).toBe('quote');
    expect((values.complaints_text as string).slice(located!.start, located!.end)).toBe(
      'затылочной',
    );
  });

  it('takes the first occurrence when the quote is ambiguous', () => {
    // Two occurrences of «боль», and offsets that no longer slice to either of them.
    // The quote alone cannot say which one was meant, so the rule has to be stated and
    // stable — first occurrence — rather than left to whichever index a search happens
    // to return.
    const values: Values = { complaints_text: 'боль сильная, боль тупая' };
    const anchor = anchorAt('complaints_text', 5, 9, 'боль');

    expect((values.complaints_text as string).slice(5, 9)).not.toBe('боль');
    expect(locate(values, anchor)).toEqual({ start: 0, end: 4, source: 'quote' });
  });

  it('falls back when the offsets run past the end of the value', () => {
    const values: Values = { complaints_text: 'Головная боль.' };
    const anchor = anchorAt('complaints_text', 200, 208, 'Головная');

    expect(locate(values, anchor)).toEqual({ start: 0, end: 8, source: 'quote' });
  });
});

describe('locate — giving up', () => {
  it('returns null when the quoted text is gone', () => {
    const values: Values = { complaints_text: 'Жалоб не предъявляет.' };
    const anchor = anchorFor('complaints_text', COMPLAINTS, 'затылочной');

    expect(locate(values, anchor)).toBeNull();
  });

  it('returns null when the field is absent', () => {
    const anchor = anchorFor('complaints_text', COMPLAINTS, 'затылочной');
    expect(locate({}, anchor)).toBeNull();
  });

  it('returns null when the addressed row has been deleted', () => {
    const values = makeValues();
    const anchor = anchorFor('medications_list[1].drug', 'Индапамид', 'Индапамид');

    values.medications_list = [(values.medications_list as Array<Record<string, string>>)[0]];

    expect(locate(values, anchor)).toBeNull();
  });

  it('returns null rather than throwing on a malformed path', () => {
    // Resolution runs during render. A bad path from an engine must degrade to "no
    // highlight", not take the whole report down.
    const values = makeValues();

    expect(locate(values, anchorAt('allergies[', 0, 1, 'П'))).toBeNull();
    expect(locate(values, anchorAt('medications_list.drug', 0, 1, 'П'))).toBeNull();
    expect(locate(values, anchorAt('', 0, 1, 'П'))).toBeNull();
  });

  it('returns null for an empty quote', () => {
    // Nothing to underline, and an empty quote matches at index 0 of every string —
    // so a fallback search would "succeed" on any field at all.
    expect(locate(makeValues(), anchorAt('complaints_text', 0, 0, ''))).toBeNull();
  });

  it('returns null when the value is an empty string', () => {
    const values = makeValues();
    const anchor = anchorAt('medications_list[1].dose', 0, 3, '5 мг');

    expect(locate(values, anchor)).toBeNull();
  });
});

/* --- segment -------------------------------------------------------------- */

/** Ten characters, so an expected boundary can be read off the literal. */
const TEXT = '0123456789';

function span(start: number, end: number, defectId: string): HighlightSpan {
  return { start, end, defectId, severity: 'красный' };
}

/** The invariant every result must satisfy: contiguous, gapless, lossless. */
function expectCoversTextExactly(text: string, segments: ReturnType<typeof segment>): void {
  expect(segments.map((s) => s.text).join('')).toBe(text);

  let cursor = 0;
  for (const piece of segments) {
    expect(piece.start).toBe(cursor);
    expect(piece.end).toBeGreaterThan(piece.start);
    expect(piece.text).toBe(text.slice(piece.start, piece.end));
    cursor = piece.end;
  }
  expect(cursor).toBe(text.length);
}

describe('segment', () => {
  it('returns the whole text as one unhighlighted piece when there are no spans', () => {
    expect(segment(TEXT, [])).toEqual([
      { start: 0, end: 10, text: TEXT, spans: [] },
    ]);
  });

  it('splits a single span into before / inside / after', () => {
    const a = span(3, 6, 'd-01');
    const pieces = segment(TEXT, [a]);

    expect(pieces.map((p) => [p.start, p.end, p.spans.length])).toEqual([
      [0, 3, 0],
      [3, 6, 1],
      [6, 10, 0],
    ]);
    expect(pieces[1].spans).toEqual([a]);
  });

  it('omits the leading piece when a span starts at zero', () => {
    expect(segment(TEXT, [span(0, 4, 'd-01')]).map((p) => [p.start, p.end])).toEqual([
      [0, 4],
      [4, 10],
    ]);
  });

  it('omits the trailing piece when a span reaches the end', () => {
    expect(segment(TEXT, [span(6, 10, 'd-01')]).map((p) => [p.start, p.end])).toEqual([
      [0, 6],
      [6, 10],
    ]);
  });

  it('splits OVERLAPPING spans at every boundary and reports both in the overlap', () => {
    // Two defects on the same sentence is the normal case, not an edge case: a dosage
    // omission and a drug-interaction risk routinely quote the same fragment. HTML
    // cannot nest two overlapping <mark>s, so the overlap has to become its own piece
    // carrying both findings.
    const a = span(0, 4, 'd-01');
    const b = span(2, 7, 'd-02');
    const pieces = segment(TEXT, [a, b]);

    expect(pieces.map((p) => [p.start, p.end, p.spans.map((s) => s.defectId)])).toEqual([
      [0, 2, ['d-01']],
      [2, 4, ['d-01', 'd-02']],
      [4, 7, ['d-02']],
      [7, 10, []],
    ]);
    expectCoversTextExactly(TEXT, pieces);
  });

  it('splits a span fully nested inside another', () => {
    const outer = span(0, 10, 'd-01');
    const inner = span(3, 6, 'd-02');
    const pieces = segment(TEXT, [outer, inner]);

    expect(pieces.map((p) => [p.start, p.end, p.spans.map((s) => s.defectId)])).toEqual([
      [0, 3, ['d-01']],
      [3, 6, ['d-01', 'd-02']],
      [6, 10, ['d-01']],
    ]);
  });

  it('keeps adjacent spans in separate pieces', () => {
    // Touching but not overlapping. Merging them would draw one continuous underline
    // across two different findings.
    const pieces = segment(TEXT, [span(0, 5, 'd-01'), span(5, 10, 'd-02')]);

    expect(pieces.map((p) => [p.start, p.end, p.spans.map((s) => s.defectId)])).toEqual([
      [0, 5, ['d-01']],
      [5, 10, ['d-02']],
    ]);
  });

  it('handles identical spans from two different defects', () => {
    const pieces = segment(TEXT, [span(2, 5, 'd-01'), span(2, 5, 'd-02')]);

    expect(pieces.map((p) => [p.start, p.end, p.spans.map((s) => s.defectId)])).toEqual([
      [0, 2, []],
      [2, 5, ['d-01', 'd-02']],
      [5, 10, []],
    ]);
  });

  it('handles three mutually overlapping spans', () => {
    const pieces = segment(TEXT, [
      span(0, 6, 'd-01'),
      span(2, 8, 'd-02'),
      span(4, 10, 'd-03'),
    ]);

    expect(pieces.map((p) => [p.start, p.end, p.spans.map((s) => s.defectId)])).toEqual([
      [0, 2, ['d-01']],
      [2, 4, ['d-01', 'd-02']],
      [4, 6, ['d-01', 'd-02', 'd-03']],
      [6, 8, ['d-02', 'd-03']],
      [8, 10, ['d-03']],
    ]);
    expectCoversTextExactly(TEXT, pieces);
  });

  it('does not depend on the order the spans arrive in', () => {
    const spans = [span(4, 10, 'd-03'), span(0, 6, 'd-01'), span(2, 8, 'd-02')];
    const sorted = [...spans].sort((x, y) => x.start - y.start);

    expect(segment(TEXT, spans)).toEqual(segment(TEXT, sorted));
  });

  it('ignores zero-length and inverted spans', () => {
    // A degenerate span would otherwise produce an empty piece, and an empty <mark>
    // renders as an invisible artefact that still shifts nothing but confuses diffing.
    expect(segment(TEXT, [span(4, 4, 'd-01')])).toEqual(segment(TEXT, []));
    expect(segment(TEXT, [span(6, 2, 'd-01')])).toEqual(segment(TEXT, []));
  });

  it('clamps spans that reach past the end of the text', () => {
    const pieces = segment(TEXT, [span(6, 99, 'd-01')]);

    expect(pieces.map((p) => [p.start, p.end])).toEqual([
      [0, 6],
      [6, 10],
    ]);
    expectCoversTextExactly(TEXT, pieces);
  });

  it('drops spans that lie entirely outside the text', () => {
    expect(segment(TEXT, [span(20, 30, 'd-01')])).toEqual(segment(TEXT, []));
  });

  it('preserves severity so the mirror can style risk and defect differently', () => {
    const risk: HighlightSpan = { start: 2, end: 5, defectId: 'd-02', severity: 'жёлтый' };
    const pieces = segment(TEXT, [risk]);

    expect(pieces[1].spans[0].severity).toBe('жёлтый');
  });

  it('never loses a character of Cyrillic text', () => {
    const pieces = segment(COMPLAINTS, [span(0, 8, 'd-01'), span(16, 26, 'd-02')]);

    expectCoversTextExactly(COMPLAINTS, pieces);
    expect(pieces.find((p) => p.spans.some((s) => s.defectId === 'd-02'))?.text).toBe(
      'затылочной',
    );
  });

  it('handles an empty text without losing anything', () => {
    expect(segment('', []).map((p) => p.text).join('')).toBe('');
    expect(segment('', [span(0, 3, 'd-01')]).map((p) => p.text).join('')).toBe('');
  });
});
