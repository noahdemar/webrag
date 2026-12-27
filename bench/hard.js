// Hard-document benchmark: olmOCR-bench pages through the real page pool, OCR
// forced, scored with a JavaScript port of the benchmark's own rules
// (github.com/allenai/olmocr, Apache-2.0). Maths checks need rendered equations;
// here they are a looser LaTeX string match, so totals are for comparing our own
// runs, not for the public leaderboard. Data: tools/get_hard_pdfs.py.
import { PagePool } from "../src/pool.js";

const FOLD = { "‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"', "＿": "_", "–": "-", "—": "-", "‑": "-", "‒": "-", "−": "-", "…": "..." };
export const normText = (s) => s.replace(/<br\/?>/g, " ").replace(/\s+/g, " ").replace(/\*\*(.*?)\*\*/g, "$1").replace(/__(.*?)__/g, "$1").replace(/\*(.*?)\*/g, "$1").normalize("NFC").replace(/[‘’‚“”„＿–—‑‒−…]/g, (c) => FOLD[c]);

/** Start positions where q occurs in t with at most k edits. */
export function findNear(t, q, k) {
  const out = [];
  for (let i = t.indexOf(q); i >= 0; i = t.indexOf(q, i + 1)) out.push(i);
  if (out.length || !k) return out;
  const m = q.length; let p = Array.from({ length: m + 1 }, (_, i) => i), c = new Array(m + 1);
  for (let j = 1; j <= t.length; j++) {
    c[0] = 0;
    for (let i = 1; i <= m; i++) c[i] = Math.min(p[i] + 1, c[i - 1] + 1, p[i - 1] + (q[i - 1] === t[j - 1] ? 0 : 1));
    if (c[m] <= k) out.push(j - m);
    [p, c] = [c, p];
  }
  return out;
}
function ratio(a, b) {                       // 1 - indel distance / total length
  const m = a.length, n = b.length;
  if (!m && !n) return 1;
  let p = new Uint16Array(n + 1), c = new Uint16Array(n + 1);
  for (let i = 1; i <= m; i++) { for (let j = 1; j <= n; j++) c[j] = a[i - 1] === b[j - 1] ? p[j - 1] + 1 : Math.max(p[j], c[j - 1]); [p, c] = [c, p]; }
  return (2 * p[n]) / (m + n);
}

function grids(md) {
  const doc = new DOMParser().parseFromString(md, "text/html");
  return [...doc.querySelectorAll("table")].map((tb) => {
    const g = [], head = new Set();
    [...tb.rows].forEach((tr, r) => {
      g[r] ||= []; let c = 0;
      if (tr.closest("thead") || [...tr.cells].every((x) => x.tagName === "TH")) head.add(r);
      for (const cell of tr.cells) {
        while (g[r][c]) c++;
        const x = { t: normText(cell.textContent).trim() };
        for (let a = 0; a < (cell.rowSpan || 1) && r + a < tb.rows.length; a++) for (let b = 0; b < (cell.colSpan || 1); b++) (g[r + a] ||= [])[c + b] = x;
        c += cell.colSpan || 1;
      }
    });
    return { g, head };
  });
}
function tableTest(t, tables) {
  const near = (x, y) => x !== undefined && ratio(x, y) >= Math.max(0.5, 1 - (t.max_diffs || 0) / Math.max(1, y.length));
  const want = Object.fromEntries(["cell", "up", "down", "left", "right", "top_heading", "left_heading"].filter((k) => t[k]).map((k) => [k, normText(t[k]).trim()]));
  for (const { g } of tables) for (let r = 0; r < g.length; r++) for (let c = 0; c < g[r].length; c++) {
    const me = g[r][c];
    if (!me || !near(me.t, want.cell)) continue;
    const step = (dr, dc) => { let a = r + dr, b = c + dc; while (g[a]?.[b] === me) { a += dr; b += dc; } return g[a]?.[b]?.t; };
    const any = (list, w) => list.some((x) => x && x !== me && near(x.t, w));
    if (want.up && !near(step(-1, 0), want.up)) continue;
    if (want.down && !near(step(1, 0), want.down)) continue;
    if (want.left && !near(step(0, -1), want.left)) continue;
    if (want.right && !near(step(0, 1), want.right)) continue;
    if (want.top_heading && !any(g.slice(0, r).map((row) => row?.[c]), want.top_heading)) continue;
    if (want.left_heading && !any(g[r].slice(0, c), want.left_heading)) continue;
    return true;
  }
  return false;
}
const tex = (s) => s.replace(/\\(?:left|right|displaystyle|mathrm|mathbf|text|operatorname|,|;|!|quad)(?![a-z])/g, "").replace(/[\s{}$]/g, "");

export function check(t, md, cache) {
  if (t.type === "baseline") return md.trim().length > 0;
  if (t.type === "table") return tableTest(t, (cache.tables ||= grids(md)));
  if (t.type === "math") { const q = tex(t.math); return findNear((cache.tex ||= tex(md)), q, Math.floor(q.length * 0.1)).length > 0; }
  let text = (cache.text ||= normText(md)), f = (s) => normText(s);
  if (t.case_sensitive === false) { text = text.toLowerCase(); f = (s) => normText(s).toLowerCase(); }
  if (t.type === "order") {
    const a = findNear(text, f(t.before), t.max_diffs || 0), b = findNear(text, f(t.after), t.max_diffs || 0);
    return a.length > 0 && b.length > 0 && Math.min(...a) < Math.max(...b);
  }
  if (t.first_n && t.last_n) text = text.slice(0, t.first_n) + text.slice(-t.last_n);
  else if (t.first_n) text = text.slice(0, t.first_n);
  else if (t.last_n) text = text.slice(-t.last_n);
  const found = findNear(text, f(t.text), t.max_diffs || 0).length > 0;
  return t.type === "present" ? found : !found;
}

/** Two versions side by side (URLs of their pool.js), both warm, in short alternating
 *  bursts, because a laptop's speed drifts by the minute. */
export async function versus({ a: A, b: B = "../src/pool.js", limit = 52, rounds = 5, plan = {}, planA = plan, planB = plan } = {}) {
  const xs = await load("held", null, limit), pools = [];
  for (const [u, p] of [[A, planA], [B, planB]]) { const P = (await import(new URL(u, location.href).href)).PagePool, x = new P(p); await x.start(); await x.all; pools.push(x); }
  const go = async (i, tag) => { const out = new Map(), t = performance.now(); await Promise.all(xs.map((x) => pools[i].add({ docId: x.pdf + tag, file: new File([blobs.get(x.pdf)], "p.pdf", { type: "application/pdf" }), force: "ocr", onPage: (_, r) => out.set(x.pdf, JSON.stringify([r.lines, r.blocks])) }))); return [xs.length / ((performance.now() - t) / 1000), out]; };
  const first = [(await go(0, "w"))[1], (await go(1, "w"))[1]], pps = [[], []];
  for (let k = 0; k < rounds; k++) for (const i of k % 2 ? [1, 0] : [0, 1]) pps[i].push(+(await go(i, "#" + k))[0].toFixed(1));
  pools.forEach((p) => p.stop());
  const gain = pps[1].map((v, i) => v / pps[0][i]).sort((x, y) => x - y);
  return { a: pps[0], b: pps[1], gain: gain.map((g) => +g.toFixed(2)), median: +gain[gain.length >> 1].toFixed(2), pages: xs.length, different: xs.filter((x) => first[0].get(x.pdf) !== first[1].get(x.pdf)).length };
}
window.versus = versus;

let index = null; const blobs = new Map();
async function load(set, only, limit) {
  index ||= await (await fetch("_hard/olmocr/index.json")).json();
  let xs = index.filter((x) => (set === "all" || x.tune === (set === "tune")) && (!only || x.pdf.startsWith(only)));
  if (limit) xs = xs.filter((_, i) => i % Math.ceil(xs.length / limit) === 0);
  for (let i = 0; i < xs.length; i += 24) await Promise.all(xs.slice(i, i + 24).map(async (x) => blobs.has(x.pdf) || blobs.set(x.pdf, await (await fetch("_hard/olmocr/pdfs/" + x.pdf)).blob())));
  return xs;
}

/** set: "tune" | "held" | "all". Reports pages/s and the share of checks passed. */
export async function hard({ set = "tune", only, limit, repeat = 1, keep = false, force = "ocr", pool: from, ...plan } = {}) {
  const Pool = from ? (await import(new URL(from, location.href).href)).PagePool : PagePool;
  const xs = await load(set, only, limit), pool = new Pool(plan), size = await pool.start();
  await (pool.all || Promise.all(pool.workers.map((w) => w.ready)));      // older pools have no .all
  const one = (x, tag, sink) => pool.add({ docId: x.pdf + tag, file: new File([blobs.get(x.pdf)], "p.pdf", { type: "application/pdf" }), force, markdown: true, onPage: (_, r) => sink?.(x, r) })
    .then((r) => r.failed.map((f) => x.pdf + ": " + f.error), (e) => [x.pdf + ": " + String(e.message || e).slice(0, 200)]);
  // every worker compiles its kernels before the clock starts
  await Promise.all(xs.filter((_, i) => i % Math.ceil(xs.length / (3 * size.total)) === 0).map((x) => one(x, "warm")));
  const pps = [], out = new Map(), by = { gpu: 0, cpu: 0 }, ms = {}; let failed = [];
  for (let k = 0; k < repeat; k++) {
    const t = performance.now();
    failed = (await Promise.all(xs.map((x) => one(x, "#" + k, (x, r) => { out.set(x.pdf, r); by[r.worker]++; for (const n in r.timings) if (typeof r.timings[n] === "number") (ms[r.worker] ||= {})[n] = (ms[r.worker][n] || 0) + r.timings[n]; })))).flat();
    pps.push(+(xs.length / ((performance.now() - t) / 1000)).toFixed(2));
  }
  pool.stop();
  for (const w in ms) for (const n in ms[w]) ms[w][n] = Math.round(ms[w][n] / by[w]);
  const cat = {}; let pass = 0, total = 0; const fails = [];
  for (const x of xs) {
    const md = out.get(x.pdf)?.markdown || "", cache = {}, c = (cat[x.pdf.split("/")[0]] ||= { pass: 0, n: 0, pages: 0 }); c.pages++;
    for (const t of x.tests) { const ok = check(t, md, cache); c.n++; total++; if (ok) { c.pass++; pass++; } else if (keep) fails.push([x.pdf, t]); }
  }
  for (const c of Object.values(cat)) c.pct = +((100 * c.pass) / c.n).toFixed(1);
  const mean = Object.values(cat).reduce((s, c) => s + c.pct, 0) / Object.keys(cat).length;
  return { size, pages: xs.length, pps, best: Math.max(...pps), pass: +((100 * pass) / total).toFixed(2), mean: +mean.toFixed(2), checks: total, cat, by, ms, nFailed: failed.length, failed: failed.slice(0, 4), ...(keep ? { out, fails } : {}) };
}
window.hard = hard;
/** Start a run without blocking the console; poll window.R. */
window.go = (o) => { window.R = "running"; hard(o).then((r) => (window.R = r), (e) => (window.R = String(e.stack || e))); return "started"; };
/** Compare plans fairly on a busy machine: ABAB order, medians. */
window.sweep = (plans, { rounds = 2, ...o } = {}) => {
  window.R = "running"; window.S = [];
  (async () => {
    for (let k = 0; k < rounds; k++) for (const p of plans) { const r = await hard({ ...o, ...p }); window.S.push({ plan: JSON.stringify(p), pps: r.best, pass: r.pass, by: r.by, ms: r.ms, nFailed: r.nFailed }); }
    window.R = plans.map((p) => { const x = window.S.filter((s) => s.plan === JSON.stringify(p)); return { plan: x[0].plan, pps: x.map((s) => s.pps), pass: x.map((s) => s.pass), by: x[0].by, failed: x.map((s) => s.nFailed) }; });
  })().catch((e) => (window.R = String(e.stack || e)));
  return "started";
};
window.wait = async (s = 42) => { const t = performance.now(); while (window.R === "running" && performance.now() - t < s * 1000) await new Promise((r) => setTimeout(r, 250)); return window.R === "running" ? "running " + (window.S?.length ?? "") : JSON.stringify(window.R, (k, v) => (k === "out" || k === "fails" ? undefined : v)); };

