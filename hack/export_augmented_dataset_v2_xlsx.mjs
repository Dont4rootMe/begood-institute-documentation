import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

function usage() {
  return [
    "Usage:",
    "  node export_augmented_dataset_v2_xlsx.mjs <input-json> <output-xlsx> [preview-png]",
    "",
    "The input JSON shape is:",
    '  {"columns": ["A", "B"], "rows": [[1, "text"]]}',
  ].join("\n");
}

const [inputJson, outputXlsx, previewPng] = process.argv.slice(2);
if (!inputJson || !outputXlsx) {
  console.error(usage());
  process.exit(2);
}

const payload = JSON.parse(await fs.readFile(inputJson, "utf8"));
if (!Array.isArray(payload.columns) || !Array.isArray(payload.rows)) {
  throw new Error("Input JSON must contain array fields: columns, rows");
}

const columns = payload.columns;
const rows = payload.rows;
const workbook = Workbook.create();
const sheet = workbook.worksheets.add("Датасет");

sheet.getRangeByIndexes(0, 0, 1, columns.length).values = [columns];
if (rows.length) {
  sheet.getRangeByIndexes(1, 0, rows.length, columns.length).values = rows;
}

const usedRows = rows.length + 1;
const columnWidths = [
  8, 12, 10, 14, 20, 8, 9, 34, 46, 64, 68, 52, 44, 46, 70, 70, 46, 10,
];

try {
  const usedRange = sheet.getRangeByIndexes(0, 0, usedRows, columns.length);
  usedRange.format.wrapText = true;
  sheet.getRangeByIndexes(0, 0, 1, columns.length).format.rowHeight = 26;
  if (rows.length) {
    sheet.getRangeByIndexes(1, 0, rows.length, columns.length).format.rowHeight = 96;
  }
  for (const [index, width] of columnWidths.entries()) {
    sheet.getRangeByIndexes(0, index, usedRows, 1).format.columnWidth = width;
  }
} catch (error) {
  console.warn(`Basic formatting skipped: ${error.message}`);
}

try {
  sheet.freezePanes.freezeRows(1);
} catch (error) {
  console.warn(`Freeze panes skipped: ${error.message}`);
}

console.log(
  JSON.stringify({
    sheet: "Датасет",
    range: `A1:R${usedRows}`,
    rows: usedRows,
    cols: columns.length,
  }),
);

if (previewPng) {
  try {
    const preview = await workbook.render({
      sheetName: "Датасет",
      range: "A1:R20",
      autoCrop: "all",
      scale: 1,
      format: "png",
    });
    await fs.writeFile(previewPng, new Uint8Array(await preview.arrayBuffer()));
    console.log(`Preview written: ${previewPng}`);
  } catch (error) {
    console.warn(`Preview render skipped: ${error.message}`);
  }
}

await fs.mkdir(path.dirname(outputXlsx), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputXlsx);
console.log(`Workbook written: ${outputXlsx}`);
