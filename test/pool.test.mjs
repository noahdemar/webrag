// The page scheduler with stand-in workers: crashes, retries, closing.
import test from "node:test"; import assert from "node:assert/strict";
Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 10, deviceMemory: 8, gpu: {} }, configurable: true });
globalThis.fetch = async () => new Response(new Uint8Array(4));
const log = { most: 0, crashes: 0, closedInUse: 0, retriesShared: 0 }; let seenPages = new Map();
globalThis.Worker = class {
  constructor() { this.now = new Set(); this.alive = true; }
  terminate() { this.alive = false; }
  postMessage(d) {
    const answer = (x) => { if (this.alive) this.onmessage({ data: { id: d.id, ok: true, ...x } }); };
    if (d.cmd === "init") return void setTimeout(answer, 2);
    if (d.cmd === "close") { for (const k of this.now) if (k.startsWith(d.docId + ":")) log.closedInUse++; return; }
    const key = `${d.docId}:${d.cmd === "open" ? "open" : d.page}`;
    const again = seenPages.has(key); seenPages.set(key, (seenPages.get(key) || 0) + 1);
    this.now.add(key); log.most = Math.max(log.most, this.now.size);
    if (again && this.now.size > 1) log.retriesShared++;
    setTimeout(() => {
      this.now.delete(key);
      if (!this.alive) return;
      if (d.file.poison?.includes(d.cmd === "open" ? "open" : d.page)) { log.crashes++; this.alive = false; return this.onerror({ message: "boom" }); }
      if (d.file.bad) return this.onmessage({ data: { id: d.id, ok: false, error: "not a PDF" } });
      answer(d.cmd === "open" ? { pages: d.file.n } : { lines: [] });
    }, 1 + ((d.page ?? 0) * 7 + d.docId.length) % 5);
  }
};
const { PagePool } = await import("../src/pool.js");
const run = async (docs, plan = { gpu: 3, total: 3 }) => {
  seenPages = new Map(); Object.assign(log, { most: 0, crashes: 0, closedInUse: 0, retriesShared: 0 });
  const pool = new PagePool({ base: "http://x/", ...plan }); await pool.start(); await pool.all;
  const out = await Promise.all(Object.entries(docs).map(async ([docId, file]) => {
    const got = [];
    try { const r = await pool.add({ docId, file, skip: file.skip, onPage: (p) => got.push(p) }); return [docId, { got: got.sort((a, b) => a - b), failed: r.failed.map((f) => f.page).sort((a, b) => a - b) }]; }
    catch (e) { return [docId, { error: e.message }]; }
  }));
  const busy = pool.workers.map((w) => w.busy); pool.stop();
  return { ...Object.fromEntries(out), busy };
};
const upTo = (n, not = []) => Array.from({ length: n }, (_, i) => i).filter((i) => !not.includes(i));
test("every page once, one at a time per worker", async () => {
  const r = await run({ a: { n: 40 }, bb: { n: 1 }, ccc: { n: 7, skip: new Set([0, 3]) } });
  assert.deepEqual(r.a, { got: upTo(40), failed: [] }); assert.deepEqual(r.bb.got, [0]); assert.deepEqual(r.ccc.got, [1, 2, 4, 5, 6]);
  assert.equal(log.most, 1); assert.equal(log.closedInUse, 0); assert.deepEqual(r.busy, [false, false, false]);
  assert.ok([...seenPages.values()].every((n) => n === 1));
});
test("only the pages that crash are reported; their neighbours survive", async () => {
  const r = await run({ a: { n: 30, poison: [4, 17] }, bb: { n: 20 }, ccc: { n: 9, poison: [0] } });
  assert.deepEqual(r.a, { got: upTo(30, [4, 17]), failed: [4, 17] }); assert.deepEqual(r.bb, { got: upTo(20), failed: [] });
  assert.deepEqual(r.ccc, { got: upTo(9, [0]), failed: [0] }); assert.equal(log.crashes, 6); assert.equal(log.retriesShared, 0);
});
test("a document that cannot be opened is refused and holds nothing else up", async () => {
  const docs = { bad: { bad: true }, killer: { poison: ["open"] }, a: { n: 12, poison: [1, 2, 3] } };
  for (let i = 0; i < 25; i++) docs["d" + i] = { n: 1 + (i % 3) };
  const r = await run(docs);
  assert.equal(r.bad.error, "not a PDF"); assert.equal(seenPages.get("bad:open"), 1); assert.match(r.killer.error, /boom/);
  for (let i = 0; i < 25; i++) assert.deepEqual(r["d" + i], { got: upTo(1 + (i % 3)), failed: [] });
  assert.deepEqual(r.a.failed, [1, 2, 3]); assert.equal(log.retriesShared, 0);
});
