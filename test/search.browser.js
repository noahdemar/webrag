// WebGPU search against the JavaScript version, below and above the size where a
// single GPU buffer stops working (65,536 lines). In the console of any page here:
//   await (await import("/test/search.browser.js")).default()
import { searchAll } from "../src/search.js";
import { GpuSearch } from "../src/gpu-search.js";
import { compileFuzzy, fuzzyAll } from "../src/fuzzy.js";
import { compilePattern } from "../src/regex.js";
export const lines = (n) => { const W = "invoice payment agreement supplier Müller terms notice schedule 😀 liability warranty product custom-er annual report section value 2041".split(" "); let s = 3; const r = (k) => (s = (s * 1103515245 + 12345) % 2147483648) % k; return Array.from({ length: n }, (_, i) => ({ text: i % 997 === 5 ? "" : (i % 8192 === 8191 || i % 8192 === 0 ? "zebrafish " : "") + Array.from({ length: i % 500 === 9 ? 120 : 2 + r(9) }, () => W[r(W.length)]).join(" ") })); };
export default async function ({ sizes = [1, 8192, 8193, 70000, 150000] } = {}) {
  const g = await GpuSearch.create(), all = lines(Math.max(...sizes)), out = [];
  const cut = (a) => a.map((x) => x && x.slice(0, 32));
  for (const n of sizes) {
    const docs = all.slice(0, n), same = {}, ms = {};
    let t = performance.now(); await g.sync(docs, 0); ms.upload = Math.round(performance.now() - t);
    for (const [q, f] of [["zebrafish", ""], ["\\binvoice\\b|\\d{4}", "i"], ["m.ller", "i"], ["😀 \\w+", ""]]) {
      const tab = compilePattern(q, f).tables; g.setPattern(tab); t = performance.now(); const a = await g.run(); ms[q] = [Math.round(performance.now() - t)]; t = performance.now(); const b = searchAll(tab, docs); ms[q].push(Math.round(performance.now() - t));
      same[q] = JSON.stringify(a) === JSON.stringify(cut(b)) && a.filter(Boolean).length;
    }
    for (const q of ["zebrafsh", "custmer anual"]) { const f = compileFuzzy(q); t = performance.now(); const a = await g.runFuzzy(f); ms[q] = [Math.round(performance.now() - t)]; t = performance.now(); const b = fuzzyAll(f, docs); ms[q].push(Math.round(performance.now() - t)); same[q] = JSON.stringify(a) === JSON.stringify(b) && a.filter(Boolean).length; }
    out.push({ n, blocks: g.blocks.length, same, ms });
  }
  await g.sync(all.slice(100, 300), 1);                      // after a delete: renumbered, fewer lines
  const tab = compilePattern("invoice", "").tables; g.setPattern(tab);
  out.push({ afterDelete: JSON.stringify(await g.run()) === JSON.stringify(cut(searchAll(tab, all.slice(100, 300)))), blocks: g.blocks.length });
  g.device.destroy(); let threw = false; try { await g.run(); } catch { threw = true; }
  return [...out, { lostDeviceIsAnError: threw }];
}
