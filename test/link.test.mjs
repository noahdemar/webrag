import test from "node:test";
import assert from "node:assert/strict";
import { linkEntities, editDistance } from "../src/link.js";

const ms = (label, ...items) => items.map((x) => (typeof x === "string" ? { text: x, label, doc: "a" } : { text: x[0], label, doc: x[1] }));
const groups = (m) => linkEntities(m).map((c) => [c.name, ...c.aliases.map((a) => a.text)].sort());
const together = (m, ...names) => assert.ok(groups(m).some((g) => names.every((n) => g.includes(n))), `${names.join(" + ")} should link: ${JSON.stringify(groups(m))}`);
const apart = (m, a, b) => assert.ok(!groups(m).some((g) => g.includes(a) && g.includes(b)), `${a} / ${b} must stay apart`);

const O = "organization", P = "person", L = "location";
test("Toys R Us in all its spellings", () => {
  const v = ["Toys “R” Us, Inc.", 'Toys "R" Us', "Toys R Us", "ToysRUs", "Toys are Us", "TOYS R US", "Toys-R-Us"];
  const g = linkEntities(ms(O, ...v, "Hasbro", "Mattel"));
  assert.equal(g.length, 3);
  assert.equal(g.find((c) => c.aliases.some((a) => a.text === "Toys are Us")).aliases.find((a) => a.text === "Toys are Us").why, "sounds the same");
});
test("works across documents", () => together(ms(O, ["Toys R Us", "a"], ["Toys are Us", "b"], ["ToysRUs Inc", "c"]), "Toys R Us", "Toys are Us", "ToysRUs Inc"));
test("legal forms, articles, accents", () => {
  together(ms(O, "Hasbro, Inc.", "Hasbro", "HASBRO INC", "The Hasbro Company"), "Hasbro, Inc.", "Hasbro", "HASBRO INC", "The Hasbro Company");
  together(ms(O, "Nestlé S.A.", "Nestle"), "Nestlé S.A.", "Nestle");
  together(ms(O, "AT&T", "AT and T"), "AT&T", "AT and T");
});
test("acronyms", () => {
  together(ms(O, "Consumer Product Safety Commission", "CPSC"), "Consumer Product Safety Commission", "CPSC");
  apart(ms(O, "American Bar Association", "American Basketball Association", "ABA"), "American Bar Association", "ABA");
});
test("people: titles, initials, surnames", () => {
  const m = ms(P, "Geoffrey Whitman", "Mr. Whitman", "Whitman", "Maria Delgado-Reyes", "M. Delgado-Reyes", "Maria Delgado Reyes");
  together(m, "Geoffrey Whitman", "Mr. Whitman", "Whitman");
  together(m, "Maria Delgado-Reyes", "M. Delgado-Reyes", "Maria Delgado Reyes");
});
test("ambiguous or cross-document surnames are not guessed", () => {
  const m = ms(P, "Geoffrey Whitman", "Susan Whitman", "Mr. Whitman");
  apart(m, "Geoffrey Whitman", "Susan Whitman"); apart(m, "Geoffrey Whitman", "Mr. Whitman");
  apart(ms(P, ["John Smith", "a"], ["Smith", "b"]), "John Smith", "Smith");
});
test("OCR slips and typos", () => {
  together(ms(O, "Hasbro", "Hasbro", "Hasbr0"), "Hasbro", "Hasbr0");
  together(ms(O, "Brightwater Property Management", "Brightwater Property Management", "Brightwater Propery Management"), "Brightwater Property Management", "Brightwater Propery Management");
  together(ms(O, "Morgan Stanley", "Morgan Stanley", "Morgan Stan1ey"), "Morgan Stanley", "Morgan Stan1ey");
});
test("near-identical but different names stay apart", () => {
  apart(ms(L, "North Carolina", "South Carolina"), "North Carolina", "South Carolina");
  apart(ms("product", "Windows 11", "Windows 12"), "Windows 11", "Windows 12");
  apart(ms(P, "Karen Liu", "Karen Lin"), "Karen Liu", "Karen Lin");
  apart(ms(O, "University of Zurich", "University of Toronto"), "University of Zurich", "University of Toronto");
  apart(ms(O, "Bank of America", "Bank of England"), "Bank of America", "Bank of England");
  apart(ms("law or standard", "Section 1", "Section 2"), "Section 1", "Section 2");
  apart([...ms(L, "Paris", "Paris"), ...ms(P, "Paris", "Paris")].map((x, i) => ({ ...x, doc: "d" + i })), "Austria", "Australia");
  apart(ms(L, "Austria", "Australia"), "Austria", "Australia");
});
test("shortened organisation names", () => {
  together(ms(O, "Duke Energy", "Duke"), "Duke Energy", "Duke");
  apart(ms(O, "Google Research", "Google Research University of Toronto"), "Google Research", "Google Research University of Toronto");
  apart(ms(O, "University of Zurich", "University"), "University of Zurich", "University");
});
test("typed values link by value; the display name is the full one", () => {
  const g = linkEntities([{ text: "$4 million", label: "money", value: "USD 4,000,000", doc: "a" }, { text: "$4,000,000", label: "money", value: "USD 4,000,000", doc: "b" }]);
  assert.equal(g.length, 1); assert.equal(g[0].docs, 2);
  assert.equal(linkEntities(ms(P, "Whitman", "Whitman", "Whitman", "Geoffrey Whitman"))[0].name, "Geoffrey Whitman");
  assert.equal(linkEntities(ms(O, "CPSC", "CPSC", "Consumer Product Safety Commission"))[0].name, "Consumer Product Safety Commission");
});
test("one stray label follows the majority", () => {
  assert.equal(linkEntities([...ms(O, "Hasbro", "Hasbro", "Hasbro", "Hasbro"), ...ms(P, "Hasbro")]).length, 1);
});
test("a close vote inside one document still gives one label", () => {
  const rep = (l, x, n, doc = "a") => Array.from({ length: n }, () => ({ text: x, label: l, doc }));
  const g = linkEntities([...rep("product", "AdaGrad", 22), ...rep(P, "Adagrad", 18)]);
  assert.equal(g.length, 1); assert.equal(g[0].label, "product"); assert.equal(g[0].count, 40);
  // ...but namesakes, and different documents, keep their own
  assert.equal(linkEntities([...rep(L, "Washington", 5), ...rep(P, "Washington", 4)]).length, 2);
  assert.equal(linkEntities([...rep("product", "Mercury", 4), ...rep(L, "Mercury", 4, "b")]).length, 2);
});
test("edit distance matches the textbook version up to its limit", () => {
  const plain = (a, b) => {
    const d = Array.from({ length: a.length + 1 }, (_, i) => Array.from({ length: b.length + 1 }, (_, j) => i || j));
    for (let i = 0; i <= a.length; i++) d[i][0] = i;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
    }
    return d[a.length][b.length];
  };
  let s = 5; const r = (n) => (s = (s * 1103515245 + 12345) % 2147483648) % n, w = () => Array.from({ length: r(9) }, () => "abc"[r(3)]).join("");
  for (let k = 0; k < 20000; k++) { const a = w(), b = w(), max = 1 + r(3); assert.equal(editDistance(a, b, max), Math.min(plain(a, b), max + 1), `${a} ${b} ${max}`); }
});
test("linking again gives the same answer", () => {
  const m = [...ms(O, "Hasbro", "Hasbro, Inc.", "Hasbr0"), ...ms(P, "Hasbro", "Mr. Whitman", "Geoffrey Whitman")], first = JSON.stringify(linkEntities(m));
  linkEntities(ms(L, "Hasbro", "Whitman")); assert.equal(JSON.stringify(linkEntities(m)), first);
});
test("scales: 200k mentions, 40k distinct names", () => {
  const syl = "ka lo mi ren tas vor bel dun fri gar hol jin kel lum nor pex qui ros sta tur".split(" ");
  let s = 7; const r = (n) => (s = (s * 1103515245 + 12345) % 2147483648) % n;
  const names = Array.from({ length: 40000 }, () => { const w = () => { const x = syl[r(20)] + syl[r(20)] + syl[r(20)]; return x[0].toUpperCase() + x.slice(1); }; return w() + " " + w(); });
  const m = Array.from({ length: 200000 }, () => ({ text: names[r(40000)], label: O, doc: "d" + r(5000) }));
  const t = performance.now(); linkEntities(m); const ms_ = performance.now() - t;
  console.log(`# link 200k mentions: ${ms_.toFixed(0)} ms`);
  assert.ok(ms_ < 15000, ms_ + "ms");
});
