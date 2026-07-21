/**
 * The protocol value model: immutable edits with reference-identity guarantees.
 *
 * Every keystroke in this app fans out into three things — a re-render, a debounced
 * autosave and a debounced analysis. That fan-out is only affordable if "did this
 * actually change?" is answerable by an `===` comparison rather than a deep walk of a
 * document containing several tables.
 *
 * Two properties make that work, and both are tested here with `toBe` (reference
 * identity) rather than `toEqual` (structural equality), because `toEqual` would pass
 * for an implementation that rebuilds the whole document on every call and would
 * therefore hide the exact bug these tests exist to catch:
 *
 *   1. **A no-op edit returns the input object.** Re-selecting the option that is
 *      already selected, or blurring a field without touching it, must not start an
 *      autosave-and-reanalyse cycle.
 *   2. **An edit shares structure with its input.** Typing in `complaints_text` must
 *      leave the `medications_list` array at the same reference, so a memoised table
 *      of eight medication rows does not re-render on every character typed into a
 *      textarea three sections above it.
 */

import { describe, expect, it } from 'vitest';

import type { FormFieldValue } from '../types';
import {
  addListItem,
  addTableRow,
  removeListItem,
  removeTableRow,
  setFieldValue,
  setListItem,
  setTableCell,
} from './protocolModel';

type Values = Record<string, FormFieldValue>;

/** A miniature protocol covering all three value shapes: scalar, list and table. */
function makeValues(): Values {
  return {
    icd10_code: 'I10',
    complaints_text: 'Головная боль в затылочной области.',
    allergies: ['Пенициллин — крапивница', 'Пыльца берёзы — ринит'],
    medications_list: [
      { drug: 'Периндоприл', dose: '5 мг', route: 'oral' },
      { drug: 'Индапамид', dose: '', route: 'oral' },
    ],
  };
}

describe('setFieldValue', () => {
  it('returns a new document when the value changes', () => {
    const before = makeValues();
    const after = setFieldValue(before, 'icd10_code', 'I11');

    expect(after).not.toBe(before);
    expect(after.icd10_code).toBe('I11');
  });

  it('returns the SAME document when the value is unchanged', () => {
    const before = makeValues();
    expect(setFieldValue(before, 'icd10_code', 'I10')).toBe(before);
  });

  it('treats setting an absent field to the empty string as a real change', () => {
    // "never filled in" and "explicitly cleared" are the same for analysis, but only
    // the second one should be persisted — so it has to produce a new document.
    const before = makeValues();
    const after = setFieldValue(before, 'diagnosis_text', '');

    expect(after).not.toBe(before);
    expect(after.diagnosis_text).toBe('');
  });

  it('never mutates its input', () => {
    const before = makeValues();
    const snapshot = JSON.parse(JSON.stringify(before)) as Values;

    setFieldValue(before, 'icd10_code', 'I11');

    expect(before).toEqual(snapshot);
  });

  it('leaves untouched fields at the same reference', () => {
    const before = makeValues();
    const after = setFieldValue(before, 'complaints_text', 'Одышка при нагрузке.');

    expect(after.allergies).toBe(before.allergies);
    expect(after.medications_list).toBe(before.medications_list);
  });
});

describe('list fields', () => {
  it('replaces an item and returns a new list', () => {
    const before = makeValues();
    const after = setListItem(before, 'allergies', 0, 'Пенициллин — отёк Квинке');

    expect(after).not.toBe(before);
    expect(after.allergies).toEqual([
      'Пенициллин — отёк Квинке',
      'Пыльца берёзы — ринит',
    ]);
  });

  it('returns the SAME document when the item is unchanged', () => {
    const before = makeValues();
    expect(setListItem(before, 'allergies', 0, 'Пенициллин — крапивница')).toBe(before);
  });

  it('returns the SAME document when the index is out of range', () => {
    // A stale index arrives from a component that has not re-rendered since a row was
    // removed. Growing the array to reach it would fabricate empty allergy entries.
    const before = makeValues();

    expect(setListItem(before, 'allergies', 9, 'Латекс')).toBe(before);
    expect(setListItem(before, 'allergies', -1, 'Латекс')).toBe(before);
  });

  it('returns the SAME document when the field does not exist', () => {
    const before = makeValues();
    expect(setListItem(before, 'no_such_list', 0, 'Латекс')).toBe(before);
  });

  it('appends an item', () => {
    const before = makeValues();
    const after = addListItem(before, 'allergies', 'Латекс — контактный дерматит');

    expect(after.allergies).toHaveLength(3);
    expect((after.allergies as string[])[2]).toBe('Латекс — контактный дерматит');
  });

  it('appends an empty item when none is supplied', () => {
    // Pressing "добавить" creates the row the user is about to type into.
    const before = makeValues();
    const after = addListItem(before, 'allergies');

    expect(after.allergies).toHaveLength(3);
    expect((after.allergies as string[])[2]).toBe('');
  });

  it('creates the list when the field has never been filled in', () => {
    const after = addListItem({}, 'allergies', 'Латекс');
    expect(after.allergies).toEqual(['Латекс']);
  });

  it('removes an item by index', () => {
    const before = makeValues();
    const after = removeListItem(before, 'allergies', 0);

    expect(after.allergies).toEqual(['Пыльца берёзы — ринит']);
  });

  it('returns the SAME document when removing an index that is not there', () => {
    const before = makeValues();

    expect(removeListItem(before, 'allergies', 9)).toBe(before);
    expect(removeListItem(before, 'allergies', -1)).toBe(before);
    expect(removeListItem(before, 'no_such_list', 0)).toBe(before);
  });

  it('leaves sibling fields at the same reference', () => {
    const before = makeValues();
    const after = addListItem(before, 'allergies', 'Латекс');

    expect(after.medications_list).toBe(before.medications_list);
    expect(after.complaints_text).toBe(before.complaints_text);
  });
});

describe('table fields', () => {
  it('replaces a cell and returns a new document', () => {
    const before = makeValues();
    const after = setTableCell(before, 'medications_list', 1, 'dose', '2.5 мг');

    expect(after).not.toBe(before);
    expect((after.medications_list as Array<Record<string, string>>)[1].dose).toBe('2.5 мг');
  });

  it('returns the SAME document when the cell is unchanged', () => {
    const before = makeValues();
    expect(setTableCell(before, 'medications_list', 0, 'dose', '5 мг')).toBe(before);
  });

  it('returns the SAME document when writing the empty string over an empty cell', () => {
    // Focus and blur on the empty dosage cell that a defect is pointing at. If this
    // produced a new document, merely *looking* at the flagged cell would kick off a
    // save and a re-analysis.
    const before = makeValues();
    expect(setTableCell(before, 'medications_list', 1, 'dose', '')).toBe(before);
  });

  it('returns the SAME document for a row or column that does not exist', () => {
    const before = makeValues();

    expect(setTableCell(before, 'medications_list', 9, 'dose', '5 мг')).toBe(before);
    expect(setTableCell(before, 'medications_list', -1, 'dose', '5 мг')).toBe(before);
    expect(setTableCell(before, 'no_such_table', 0, 'dose', '5 мг')).toBe(before);
  });

  it('writes a column the row has never carried', () => {
    // Table rows are sparse: a row created before the user filled in "duration" simply
    // has no such key, and typing into it must add one rather than be discarded.
    const before = makeValues();
    const after = setTableCell(before, 'medications_list', 0, 'duration', '3 месяца');

    expect((after.medications_list as Array<Record<string, string>>)[0].duration).toBe(
      '3 месяца',
    );
  });

  it('leaves untouched rows at the same reference', () => {
    const before = makeValues();
    const after = setTableCell(before, 'medications_list', 1, 'dose', '2.5 мг');

    const beforeRows = before.medications_list as Array<Record<string, string>>;
    const afterRows = after.medications_list as Array<Record<string, string>>;

    expect(afterRows[0]).toBe(beforeRows[0]);
    expect(afterRows[1]).not.toBe(beforeRows[1]);
  });

  it('appends a row', () => {
    const before = makeValues();
    const after = addTableRow(before, 'medications_list', {
      drug: 'Аторвастатин',
      dose: '20 мг',
    });

    expect(after.medications_list).toHaveLength(3);
    expect((after.medications_list as Array<Record<string, string>>)[2].drug).toBe(
      'Аторвастатин',
    );
  });

  it('appends an empty row when none is supplied', () => {
    const before = makeValues();
    const after = addTableRow(before, 'medications_list');

    expect(after.medications_list).toHaveLength(3);
    expect((after.medications_list as Array<Record<string, string>>)[2]).toEqual({});
  });

  it('creates the table when the field has never been filled in', () => {
    const after = addTableRow({}, 'vitals', { indicator: 'АД', value: '162/98' });
    expect(after.vitals).toEqual([{ indicator: 'АД', value: '162/98' }]);
  });

  it('removes a row by index', () => {
    const before = makeValues();
    const after = removeTableRow(before, 'medications_list', 0);

    expect(after.medications_list).toHaveLength(1);
    expect((after.medications_list as Array<Record<string, string>>)[0].drug).toBe(
      'Индапамид',
    );
  });

  it('returns the SAME document when removing a row that is not there', () => {
    const before = makeValues();

    expect(removeTableRow(before, 'medications_list', 9)).toBe(before);
    expect(removeTableRow(before, 'medications_list', -1)).toBe(before);
    expect(removeTableRow(before, 'no_such_table', 0)).toBe(before);
  });

  it('never mutates its input', () => {
    const before = makeValues();
    const snapshot = JSON.parse(JSON.stringify(before)) as Values;

    setTableCell(before, 'medications_list', 0, 'dose', '10 мг');
    addTableRow(before, 'medications_list');
    removeTableRow(before, 'medications_list', 0);

    expect(before).toEqual(snapshot);
  });
});

describe('sequences of edits', () => {
  it('composes without losing earlier edits', () => {
    let values: Values = {};

    values = setFieldValue(values, 'icd10_code', 'I10');
    values = addListItem(values, 'allergies', 'Пенициллин — крапивница');
    values = addTableRow(values, 'medications_list', { drug: 'Периндоприл' });
    values = setTableCell(values, 'medications_list', 0, 'dose', '5 мг');

    expect(values).toEqual({
      icd10_code: 'I10',
      allergies: ['Пенициллин — крапивница'],
      medications_list: [{ drug: 'Периндоприл', dose: '5 мг' }],
    });
  });

  it('is stable under a replayed no-op', () => {
    // Undo followed by redo, or a controlled input echoing its own value back. Neither
    // should register as a change once the document has settled.
    const start = makeValues();
    const edited = setFieldValue(start, 'icd10_code', 'I11');

    expect(setFieldValue(edited, 'icd10_code', 'I11')).toBe(edited);
    expect(setFieldValue(edited, 'icd10_code', 'I10')).not.toBe(edited);
  });
});
