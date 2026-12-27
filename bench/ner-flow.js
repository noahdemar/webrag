// Dev-only: the entity model as the app drives it (48 passages per request), alone and
// while pages are being read.  await nerFlow({n: 480})   await nerFlow({ocr: true})
import { texts, LABELS } from "./ner-compare.js";
export async function open(url = "../src/ner.worker.js", o = {}) {
  const w = new Worker(new URL(url, location.href), { type: "module" }), wait = new Map(); let id = 0;
  w.onmessage = ({ data: d }) => { const p = wait.get(d.id); wait.delete(d.id); d.ok ? p[0](d) : p[1](new Error(d.error)); };
  const call = (cmd, a) => new Promise((...p) => { wait.set(++id, p); w.postMessage({ cmd, id, ...a }); });
  const base = new URL("../", new URL(url, location.href)).href;
  await call("init", { base, webgpu: true, ...o }); return { call, stop: () => w.terminate() };
}
const count = (xs) => xs.reduce((s, x) => s + x.split(/\s+/).length, 0);
/** `ahead`: requests in flight at once. */
export async function flow(w, xs, ahead = 1, size = 48) {
  const parts = []; for (let i = 0; i < xs.length; i += size) parts.push(xs.slice(i, i + size));
  const out = [], prof = {}; let next = 0; const t = performance.now();
  const lane = async () => { while (next < parts.length) { const k = next++, r = await w.call("ner", { texts: parts[k], labels: LABELS, threshold: 0.5 }); out[k] = r.spans; for (const n in r.prof) prof[n] = (prof[n] || 0) + r.prof[n]; } };
  await Promise.all(Array.from({ length: ahead }, lane));
  const ms = performance.now() - t; for (const n in prof) prof[n] = Math.round(prof[n]);
  return { ms: Math.round(ms), wps: Math.round(count(xs) / ms * 1000), prof, spans: out.flat() };
}
window.nerFlow = async ({ a, b = "../src/ner.worker.js", n = 480, rounds = 4, aheadA = 1, aheadB = 1 } = {}) => {
  const xs = await texts(n), ws = []; for (const u of a ? [a, b] : [b]) ws.push(await open(u));
  const res = ws.map(() => []), first = []; const go = (i) => flow(ws[i], xs, i === 0 && a ? aheadA : aheadB);
  for (let i = 0; i < ws.length; i++) first.push((await go(i)).spans);
  for (let k = 0; k < rounds; k++) for (let i = 0; i < ws.length; i++) res[i].push(await go(i));
  ws.forEach((w) => w.stop());
  const key = (s) => s.map((x) => `${x.start}-${x.end}${x.label}`).sort().join();
  return { passages: xs.length, words: count(xs), runs: res.map((r) => r.map((x) => [x.wps, x.prof])), ...(a ? { names: first[0].flat().length, passagesDiffering: first[0].filter((s, i) => key(s) !== key(first[1][i])).length } : {}) };
};
window.nerSweep = async (configs, { n = 480, rounds = 3 } = {}) => {
  const xs = await texts(n), out = configs.map(() => []), ws = []; for (const c of configs) { const w = await open(c.url, c); await flow(w, xs, c.requests); ws.push(w); }
  for (let k = 0; k < rounds; k++) for (let i = 0; i < ws.length; i++) out[i].push((await flow(ws[i], xs, configs[i].requests)).wps);
  ws.forEach((w) => w.stop());
  const mid = (v) => v.sort((a, b) => a - b)[v.length >> 1];                     // each round is scored against the first setting's speed in that round
  return configs.map((c, i) => [JSON.stringify(c), "x" + mid(out[i].map((v, k) => v / out[0][k])).toFixed(2), "best " + Math.max(...out[i]), "median " + mid([...out[i]])]);
};
