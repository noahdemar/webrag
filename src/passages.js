// Page lines -> paragraph text, keeping a map back to (line, character) so any
// span found in the text can be highlighted on the page.

/** lines [{text}] in reading order, blocks [{label, n}] covering them in order. */
export function buildPassages(lines, blocks) {
  if (!blocks?.length) blocks = [{ label: "Text", n: lines.length }];
  const out = [];
  let li = 0;
  for (const b of blocks) {
    let text = "";
    const segs = [];                       // [textStart, lineIdx, lineCharStart, length]
    for (let k = 0; k < b.n && li < lines.length; k++, li++) {
      const raw = lines[li].text || "", t = raw.trim();
      if (!t) continue;
      if (b.label === "Table") text += text ? "\n" : "";
      else if (/\p{L}-$/u.test(text) && /^\p{Ll}/u.test(t)) {   // objec- / tive
        text = text.slice(0, -1);
        segs[segs.length - 1][3]--;
      } else if (/[\p{L}\d]-$/u.test(text)) ;                    // Delgado- / Reyes
      else if (text) text += " ";
      segs.push([text.length, li, raw.indexOf(t), t.length]);
      text += t;
    }
    if (text) out.push({ label: b.label, text, segs });
  }
  return out;
}

/** Text span -> [[lineIdx, a, b], ...] in line coordinates. */
export function toLineRanges(passage, start, end) {
  const out = [];
  for (const [t0, line, c0, len] of passage.segs) {
    const a = Math.max(start, t0), b = Math.min(end, t0 + len);
    if (a < b) out.push([line, c0 + a - t0, c0 + b - t0]);
  }
  return out;
}
