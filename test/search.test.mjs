import test from "node:test"; import assert from "node:assert/strict";
import { searchAll, encodeLine, CAP } from "../src/search.js";
import { compileFuzzy, fuzzyAll } from "../src/fuzzy.js";
import { compilePattern } from "../src/regex.js";
const docs = ["Invoice 2041 from Hasbro", "", "nothing here", "INVOICE and invoice", "😀 invoice"].map((text) => ({ text }));
test("regex over lines", () => {
  const go = (re, f = "") => searchAll(compilePattern(re, f).tables, docs);
  assert.deepEqual(go("invoice", "i"), [[[0, 7]], null, null, [[0, 7], [12, 19]], [[2, 9]]]);
  assert.deepEqual(go("\\d+")[0], [[8, 12]]);
});
test("groups and emoji", () => {
  const go = (re, text) => searchAll(compilePattern(re, "").tables, [{ text }])[0];
  assert.deepEqual(go("(?:foo|ba)r", "foor bar"), [[0, 4], [5, 8]]);
  assert.deepEqual(go("😀 \\w+", "a 😀 invoice"), [[2, 11]]);
  assert.deepEqual(go("[a😀]", "x😀a"), [[1, 2], [2, 3]]);
  assert.deepEqual(go("[😀-😂]x", "😁x"), [[0, 2]]);
  assert.deepEqual(go("$4", "is $4.50"), [[3, 5]]);
});
test("fuzzy over lines", () => assert.deepEqual(fuzzyAll(compileFuzzy("invoce"), docs).map(Boolean), [true, false, false, true, true]));
test("lines are cut at the cap, counting code points", () => {
  const out = new Uint32Array(CAP + 4);
  assert.equal(encodeLine("😀".repeat(CAP + 9), out, 2), CAP); assert.equal(out[2], 0x1f600); assert.equal(out[CAP + 2], 0);
});
