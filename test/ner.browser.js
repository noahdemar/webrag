// Browser parity test for the entity model: token ids, word masks and spans must
// match the Python reference. Open bench/bench.html and run:
//   const t = await import("/test/ner.browser.js"); await t.default({webgpu:true}); await t.accuracy()
export default async function ({ webgpu = false, tput = 0 } = {}) {
  const ref = await (await fetch(new URL("ner-reference.json", import.meta.url))).json();
  const w = new Worker(new URL("../src/ner.worker.js", import.meta.url), { type: "module" }), pend = new Map(); let seq = 0;
  w.onmessage = ({ data: d }) => { const [a, b] = pend.get(d.id); d.ok ? a(d) : b(new Error(d.error)); };
  const call = (cmd, o) => new Promise((a, b) => { pend.set(++seq, [a, b]); w.postMessage({ cmd, id: seq, ...o }); });
  const t0 = performance.now();
  const { eps } = await call("init", { base: new URL("../", import.meta.url).href, webgpu });
  const initMs = performance.now() - t0;
  let tokOk = 0; const diffs = [];
  for (const c of ref.cases) {
    const e = await call("encode", { text: c.text, labels: ref.labels });
    if (String(e.ids) === String(c.ids) && String(e.mask) === String(c.words) && e.words.length === c.nwords) tokOk++;
  }
  const key = (s) => `${s[0]}-${s[1]}-${s[2]}`;
  for (const batched of [false, true]) {
    const got = batched ? (await call("ner", { texts: ref.cases.map((c) => c.text), labels: ref.labels })).spans
      : await ref.cases.reduce(async (p, c) => [...(await p), (await call("ner", { texts: [c.text], labels: ref.labels })).spans[0]], Promise.resolve([]));
    ref.cases.forEach((c, i) => {
      const a = new Set(c.ents.map(key)), b = new Set(got[i].map((s) => key([s.start, s.end, s.label])));
      for (const k of a) if (!b.has(k)) diffs.push(`${batched ? "batch" : "single"} missing ${k} "${c.text.slice(...k.split("-").slice(0, 2).map(Number))}"`);
      for (const k of b) if (!a.has(k)) diffs.push(`${batched ? "batch" : "single"} extra ${k} "${c.text.slice(...k.split("-").slice(0, 2).map(Number))}"`);
    });
  }
  let speed = null;
  if (tput) {
    const texts = Array.from({ length: tput }, (_, i) => Array.from({ length: 4 }, (_, k) => ref.cases[(i + k) % ref.cases.length].text).join(" "));
    await call("ner", { texts: texts.slice(0, 16), labels: ref.labels });
    const r = await call("ner", { texts, labels: ref.labels });
    speed = { wordsPerSec: Math.round(texts.join(" ").split(" ").length / (r.ms / 1000)), ms: Math.round(r.ms) };
  }
  w.terminate();
  return { eps, initMs: Math.round(initMs), tokens: `${tokOk}/${ref.cases.length}`, refSpans: ref.cases.reduce((s, c) => s + c.ents.length, 0), diffs, speed };
}

/** Accuracy on hand-labelled passages: a prediction counts when it overlaps a
 *  gold span with the same label; `exact` also needs the same boundaries. */
export async function accuracy({ webgpu = true, thresholds = [0.3, 0.4, 0.5, 0.6] } = {}) {
  const { labels, docs } = await (await fetch(new URL("ner-gold.json", import.meta.url))).json();
  const w = new Worker(new URL("../src/ner.worker.js", import.meta.url), { type: "module" }), pend = new Map(); let seq = 0;
  w.onmessage = ({ data: d }) => { const [a, b] = pend.get(d.id); d.ok ? a(d) : b(new Error(d.error)); };
  const call = (cmd, o) => new Promise((a, b) => { pend.set(++seq, [a, b]); w.postMessage({ cmd, id: seq, ...o }); });
  const { eps } = await call("init", { base: new URL("../", import.meta.url).href, webgpu });
  const out = {};
  for (const threshold of thresholds) {
    const { spans } = await call("ner", { texts: docs.map((d) => d.text), labels, threshold });
    let hit = 0, exact = 0, pred = 0, gold = 0;
    docs.forEach((d, i) => {
      const used = new Set(); pred += spans[i].length; gold += d.gold.length;
      for (const s of spans[i]) {
        const k = d.gold.findIndex(([a, b, l], j) => !used.has(j) && l === s.label && s.start < b && a < s.end);
        if (k >= 0) { used.add(k); hit++; if (d.gold[k][0] === s.start && d.gold[k][1] === s.end) exact++; }
      }
    });
    out[threshold] = { f1: +((2 * hit) / (pred + gold)).toFixed(3), exact: +((2 * exact) / (pred + gold)).toFixed(3), pred, gold };
  }
  w.terminate();
  return { eps, ...out };
}
