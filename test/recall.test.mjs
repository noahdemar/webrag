import test from "node:test";
import assert from "node:assert/strict";
import { NameBook } from "../src/recall.js";

const book = (...xs) => { const b = new NameBook(); for (const [t, l = "organization"] of xs) b.add(t, l); return b; };
const got = (b, t, taken) => b.find(t, taken).map((s) => t.slice(s.start, s.end));

test("other spellings of a known name are found, with their legal form", () => {
  const b = book(["Toys R Us"]);
  assert.deepEqual(got(b, 'by and between Toys "R" Us, Inc., a Delaware corporation, and ToysRUs.'), ['Toys "R" Us, Inc.', "ToysRUs"]);
});
test("longest name wins; spans the model already has are left alone", () => {
  const b = book(["Morgan Stanley"], ["Morgan"], ["Stanley", "person"]);
  assert.deepEqual(got(b, "Analysts at Morgan Stanley agreed."), ["Morgan Stanley"]);
  assert.deepEqual(got(b, "Analysts at Morgan Stanley agreed.", [[12, 26]]), []);
});
test("cautious: no short, lower-case or cross-sentence matches", () => {
  const b = book(["Duke"], ["encoder", "product"], ["Apple Pay", "product"]);
  assert.deepEqual(got(b, "The Duke met the encoder. I like an Apple. Pay later."), []);
});
test("majority label", () => {
  const b = book(["Adagrad", "product"], ["Adagrad", "product"], ["AdaGrad", "person"]);
  assert.equal(b.find("We use Adagrad here.")[0].label, "product");
});
test("fast: 50k words", () => {
  const b = book(...Array.from({ length: 5000 }, (_, i) => ["Company" + i]));
  const t = "The Company17 and Company4999 agreed with Acme Widgets on terms. ".repeat(5000), t0 = performance.now();
  assert.equal(b.find(t).length, 10000); const ms = performance.now() - t0; console.log(`# 50k words: ${ms.toFixed(0)} ms`);
});
