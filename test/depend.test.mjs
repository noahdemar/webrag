// Which rules and formulas rely on which: small documents with known answers.
import test from "node:test"; import assert from "node:assert/strict";
import { analysePage } from "../src/analyse.js"; import { connect } from "../src/depend.js";
const page = (n, text, label = "Text") => { const lines = text.split("\n").map((s) => s.trim()).filter(Boolean); return { page: n, ...analysePage(lines.map((t) => ({ text: t })), lines.map((t) => ({ label: /^#/.test(t) ? "Section-Header" : label, n: 1 }))) }; };
/** ["start of item > how > via > start of target,…"] */
const links = (...pages) => { const r = connect(pages.map((t, i) => (typeof t === "string" ? page(i, t) : t))), name = (n) => r.items[n].d.text.slice(0, 12).trim();
  return r.needs.flatMap((l, n) => l.map((e) => `${name(n)} > ${e.how} > ${e.via} > ${e.missing ? "missing" : e.to.map(name).join(",")}`)); };
const CONTRACT = [`1. Definitions
  “Late Fee” means the charge calculated under Section 4.2.
  “Hazardous Product” means any product that fails to meet the standard ASTM F963-23.
  2. Shipping. Supplier shall not ship any Hazardous Product.
  2.1 Supplier shall notify Buyer within 5 days of any recall. Such notice must list each affected lot.
  4. Payment
  4.1 Subject to Section 4.2, Buyer shall pay each invoice within 45 days of receipt.
  4.2 If payment is not received within 45 days, Buyer shall pay the Late Fee.`,
`4.3 Notwithstanding Sections 4.1 and 4.2, the charge must not exceed $5,000.
  4.4 Either party may terminate on 30 days notice, except as provided in Section 9.1.`];
test("citations, defined terms and follow-on sentences, across pages in any order", () => {
  const want = ["“Late Fee” m > calculated with > Section 4.2 > 4.2 If payme", "Supplier sha > uses the term > Hazardous Product > “Hazardous P", "Such notice > carries on from > the rule before it > 2.1 Supplier",
    "4.1 Subject > subject to > Section 4.2 > 4.2 If payme", "4.2 If payme > uses the term > Late Fee > “Late Fee” m", "4.3 Notwiths > overrides > Section 4.1 > 4.1 Subject", "4.3 Notwiths > overrides > Section 4.2 > 4.2 If payme", "4.4 Either p > exception in > Section 9.1 > missing"];
  assert.deepEqual(links(...CONTRACT), want);
  assert.deepEqual(links(page(1, CONTRACT[1]), page(0, CONTRACT[0])), want);
});
test("formulas: variables, equation numbers, meanings", () => {
  const t = `Late Fee = Balance × Monthly Rate × (Days Late / 30) (1)
    where Balance is the unpaid amount and Days Late is the number of days after the due date.
    Monthly Rate = Annual Rate / 12 (2)
    The total must be computed using Eqs. (1)–(2) for every overdue invoice.`;
  assert.deepEqual(links(t), ["Late Fee = B > calculated with > Monthly Rate > Monthly Rate", "The total mu > calculated with > Eq. 1 > Late Fee = B", "The total mu > calculated with > Eq. 2 > Monthly Rate"]);
  const f = page(0, t).dense.find((d) => d.eq === "1"); assert.deepEqual(f.where, [["Balance", "the unpaid amount"], ["Days Late", "the number of days after the due date"]]);
});
test("meanings given just before the formula", () => {
  const f = page(0, "Reorder quantity follows the model, where D is annual demand, S is the cost per order, and H is the holding cost per unit:\nEOQ = sqrt(2 × D × S / H)").dense.find((d) => d.kind === "formula");
  assert.deepEqual(f.where, [["D", "annual demand"], ["S", "the cost per order"], ["H", "the holding cost per unit"]]);
});
test("symbols set apart by the PDF; the nearest earlier definition wins; no link to itself", () => {
  assert.deepEqual(links("g t = a + b\nm t = β 1 · m t + (1 − β 1 ) · g t", "g t = c · d\nv t = g t · g t"), ["m t = β 1 · > uses > gt > g t = a + b", "v t = g t · > uses > gt > g t = c · d"]);
  assert.deepEqual(links("y = x^2 + 1\nx = 0.2"), []);
});
test("what is not a link", () => {
  assert.deepEqual(links("3. Law\n3.1 Buyer must comply with Section 5 of the Exchange Act and 42 U.S.C. § 1983.\n3.2 The product shall be shipped within 5 days."), []);
  assert.deepEqual(links("The tablets shall be read with Theologie § 141 of 1905 in hand."), []);
  assert.deepEqual(links("45 days after delivery Buyer shall inspect the goods."), []);
  const party = "This agreement binds Acme Inc. (the “Supplier”) and it shall apply for 5 years.\n" + Array.from({ length: 30 }, (_, i) => `The Supplier shall deliver lot ${i + 1} within ${i + 2} days.`).join("\n");
  assert.deepEqual(links(party), []);
});
test("a numbered list inside a section is not the next section", () => {
  const p = page(0, "4. Payment\n1. Buyer shall send the invoice number within 5 days.\n5. Term\nEither party may leave after 30 days as set out in Section 4."); assert.deepEqual(connect([p]).items.map((x) => x.sec), ["4", "5"]);
});
test("a long document takes a moment, not a minute", () => {
  const pages = Array.from({ length: 800 }, (_, i) => page(i, `${i + 1}.1 Subject to Section ${i}.1, Buyer shall pay Fee ${i} within ${i} days.\nx${i} = a · x${Math.max(0, i - 1)} + b`)); const t = performance.now(), r = connect(pages);
  assert.ok(performance.now() - t < 1500); assert.ok(r.needs.flat().length > 1500);
});
