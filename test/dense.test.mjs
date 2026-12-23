import test from "node:test";
import assert from "node:assert/strict";
import { buildPassages, toLineRanges } from "../src/passages.js";
import { findPatterns } from "../src/patterns.js";
import { findDense, sentences, density } from "../src/dense.js";

const one = (text, label = "Text") => findDense([{ label, text, segs: [] }]);
const kind = (t, l) => { const r = one(t, l); return r.length ? `${r[0].kind}:${r[0].type}` : "none"; };

for (const [t, want] of [
  ["Buyer shall pay each undisputed invoice within forty-five (45) days of receipt.", "rule:obligation"],
  ["Buyer must not withhold payment for disputed amounts below $2,500.", "rule:prohibition"],
  ["Supplier shall not ship any Hazardous Product.", "rule:prohibition"],
  ["ToysRUs may audit the calculation once per calendar year.", "rule:permission"],
  ["“Hazardous Product” means any product that fails to meet the standard ASTM F963-23.", "rule:definition"],
  ["If payment is not received within 45 days, interest accrues at 1.5% per month on the unpaid balance.", "rule:condition"],
  ["Volume rebates apply only when annual purchases exceed $4,000,000.", "rule:condition"],
  ["All cartons must weigh no more than 18 kg.", "rule:obligation"],
  ["Employees are required to wear eye protection in the laboratory.", "rule:obligation"],
  ["Smoking is prohibited in all areas of the facility.", "rule:prohibition"],
  // ordinary prose must be left alone
  ["The parties enjoy a long and friendly relationship.", "none"],
  ["The weather is usually cold and the coffee is generally good.", "none"],
  ["It may be that the results were better than we had hoped.", "none"],
  ["We must admit that the ending of the story was a surprise to us.", "none"],
  ["Geoffrey Whitman enjoyed the ceremony.", "none"],
  ["The meeting in May was held at the house by the water.", "none"],
  // formulas
  ["Late Fee = Balance × 0.015 × (Days Late / 30)", "formula:display"],
  ["Rebate = max(0, (Annual Purchases – 4,000,000) × 0.03)", "formula:display"],
  ["EOQ = sqrt(2 × D × S / H)", "formula:display"],
  ["E = mc^2", "formula:display"],
  ["\\hat{m}_t = m_t/(1-\\beta_1^t)", "formula:display"],
]) test(`${want} ← ${t}`, () => assert.equal(kind(t), want));

test("inline formula is cut out of its sentence; URLs are not formulas", () => {
  const inl = one("Good default settings for the tested machine learning problems are \\alpha = 0.001, and we keep it there.").filter((x) => x.kind === "formula");
  assert.equal(inl[0]?.text, "\\alpha = 0.001");
  assert.ok(!kind("See https://example.com/a?b=c+d for the full list of supported items.").startsWith("formula"));
});

test("typed patterns normalise to the same value", () => {
  const v = (t) => findPatterns(t).map((p) => `${p.label}=${p.value}`).join("|");
  assert.equal(v("$4 million"), v("$4,000,000"));
  for (const d of ["March 14, 2024", "14 March 2024", "2024-03-14"]) assert.equal(v(d), "date=2024-03-14");
  for (const d of ["forty-five (45) days", "45 days"]) assert.equal(v(d), "duration=45 days");
  assert.equal(v("legal@hasbro.example or (401) 555-0142"), "email=legal@hasbro.example|phone=4015550142");
  assert.equal(v("90 ppm"), "quantity=90 ppm");
  assert.equal(v("You may 5 times"), "");
});

test("sentence splitting survives abbreviations", () => {
  const n = (t) => sentences(t).length;
  assert.equal(n("Maria Delgado-Reyes signed for Hasbro Inc. The agreement replaces an earlier contract."), 2);
  assert.equal(n("Dr. Alan Okafor leads planning. Mr. Whitman agreed."), 2);
  assert.equal(n('Toys "R" Us, Inc., a Delaware corporation, and Mattel, Inc. in Chicago.'), 1);
});

test("passages map back to lines, across hyphenation", () => {
  const lines = [{ text: "a noisy objec-" }, { text: "tive function by M. Delgado-" }, { text: "Reyes" }];
  const [p] = buildPassages(lines, [{ label: "Text", n: 3 }]);
  assert.equal(p.text, "a noisy objective function by M. Delgado-Reyes");
  const at = p.text.indexOf("objective");
  assert.deepEqual(toLineRanges(p, at, at + 9), [[0, 8, 13], [1, 0, 4]]);
  assert.equal(lines[2].text.slice(...toLineRanges(p, p.text.length - 5, p.text.length)[0].slice(1)), "Reyes");
});

test("density ranks hard facts above chatter", () => {
  const d = (t) => density(t, findPatterns(t));
  assert.ok(d("Revenue rose 14% to $3.2 billion in Q3 2023, led by Asia.") > d("The coffee is generally good and the weather is usually cold.") + 40);
});
