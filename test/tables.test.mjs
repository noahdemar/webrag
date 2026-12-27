import test from "node:test";
import assert from "node:assert/strict";
import { gridByPlace } from "../src/order_layout.js";
import { compact } from "../src/analyse.js";
import { runsToLines } from "../src/pdf-extract.js";
import { Tables, headRows, figureColumns, toCsv, toTsv } from "../src/tables.js";

const cell = (t, span = 1, lines = []) => [t, span, lines];
const rows = [[cell("Tier"), cell("Buys"), cell("Off")], [cell("A, small"), cell("1,000"), cell("2%")], [cell('B "big"'), cell("20,000"), cell("5%")]];

test("rows and columns from positions, with the line behind each cell", () => {
  const at = (x, y, w) => [x, y, x + w, y + 10], lines = [["Tier", at(0, 0, 30)], ["Buys", at(100, 0, 30)], ["A", at(0, 20, 10)], ["1,000", at(100, 20, 40)], ["B", at(0, 40, 10)], ["9", at(100, 40, 30)]];
  const g = gridByPlace(Float32Array.from(lines.flatMap((l) => l[1])), lines.map((l) => l[0]));
  assert.deepEqual(g.rows.map((r) => r.map((c) => c[0])), [["Tier", "Buys"], ["A", "1,000"], ["B", "9"]]);
  assert.deepEqual(g.rows[1].map((c) => c[2]), [[2], [3]]);
});

test("headings, figure columns, CSV and tab-separated text", () => {
  assert.equal(headRows(rows), 1);
  assert.equal(headRows([[cell("", 1), cell("BLEU", 2)], [cell("Model"), cell("DE"), cell("FR")], [cell("ByteNet"), cell("23.75"), cell("39.2")]]), 2);
  assert.deepEqual(figureColumns(rows), [false, true, true]);
  assert.equal(toCsv({ rows }), 'Tier,Buys,Off\r\n"A, small","1,000",2%\r\n"B ""big""","20,000",5%\r\n');
  assert.equal(toTsv({ rows: [[cell("wide", 2), cell("x")]] }), "wide\t\tx");
});

test("dropping blank lines keeps cells pointing at the right line", () => {
  const { blocks } = compact([{ text: "a" }, { text: " " }, { text: "b" }], [{ label: "Table", n: 3, table: { rows: [[cell("a", 1, [0]), cell("", 1, [1]), cell("b", 1, [2])]] } }]);
  assert.deepEqual(blocks[0].table.rows[0].map((c) => c[2]), [[0], [], [1]]);
});

const page = (blocks, texts) => {
  const docs = texts.map((text, lineIdx) => ({ text, lineIdx, box: [0, 0, 1, 1] }));
  return new Tables({ pageBlocks: new Map([["f:0", blocks]]), pageDocIdxs: () => docs.map((_, i) => i), docs });
};
const table = { label: "Table", n: 9, table: { rows } }, nine = Array(9).fill("x");

test("a table takes the caption that names it, even in pieces; figures are left out", () => {
  const named = page([{ label: "Caption", n: 1 }, { label: "Caption", n: 1 }, table], ["Table 4: Results on Section 23", "of WSJ", ...nine]).of("f", 0);
  assert.equal(named[0].title, "Table 4: Results on Section 23 of WSJ");
  assert.equal(named[0].from, 2);
  assert.equal(page([table, { label: "Caption", n: 1 }], [...nine, "Figure 1: The model"]).of("f", 0).length, 0);
  assert.equal(page([{ label: "Table", n: 2, table: { rows: [[cell("(")], [cell(",-")]] } }], ["(", ",-"]).of("f", 0).length, 0);
});

const run = (text, x0, x1, i) => ({ text, box: [x0, 0, x1, 10], contentIdx: i });
test("pieces of a word join, columns part, loosely set prose stays whole", () => {
  assert.deepEqual(runsToLines([run("Q", 0, 7, 0), run("uite", 7, 25, 1), run("good", 28, 50, 2), run("13", 70, 80, 3)]).texts, ["Quite good", "13"]);
  const cells = runsToLines([run("A", 0, 7, 0), run("5", 14, 20, 1), run("9", 27, 33, 2)]);
  assert.deepEqual(cells.cells(0, 0.5).map((c) => c.text), ["A", "5", "9"]);
  const prose = runsToLines([run("somely", 0, 30, 0), run("before", 37, 60, 1), run("and", 67, 80, 2), run("upon", 87, 100, 3)]);
  assert.equal(prose.cells(0, 0.5).length, 1);
});
