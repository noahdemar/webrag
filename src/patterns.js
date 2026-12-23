// Entities with a fixed shape — money, dates, percentages, contacts… — found by
// pattern rather than by the model: instant, exact, and each carries a
// normalised value, so "$4 million" and "$4,000,000" link to the same thing.

const MONTHS = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";
const MON = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const NUM = String.raw`\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?`;
const SCALE = { thousand: 1e3, k: 1e3, million: 1e6, mn: 1e6, m: 1e6, billion: 1e9, bn: 1e9, b: 1e9, trillion: 1e12 };
const CUR = { $: "USD", "us$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR", dollars: "USD", usd: "USD", eur: "EUR", euros: "EUR", gbp: "GBP", pounds: "GBP" };
const num = (s) => parseFloat(s.replace(/,/g, ""));
const fmt = (n) => (Number.isInteger(n) ? n.toLocaleString("en-US") : String(+n.toPrecision(12)));
const pad = (n) => String(n).padStart(2, "0");
const month = (s) => MON.indexOf(s.slice(0, 3).toLowerCase()) + 1;
const date = (y, m, d) => (m < 1 || m > 12 || d > 31 ? null : [y, m && pad(m), d && pad(d)].filter(Boolean).join("-"));
const UNIT = "business days?|calendar days?|working days?|days?|hours?|hrs?|minutes?|seconds?|weeks?|months?|years?";
const MEASURE = "ppm|ppb|kg|mg|µg|μg|g|lbs?|oz|km|cm|mm|nm|µm|μm|miles?|feet|ft|inches|ms|ns|kHz|MHz|GHz|Hz|kW|MW|GW|kWh|MWh|°C|°F|mL|ml|L|GB|MB|TB|KB|dB|psi|kPa|MPa|mph|km/h|dpi|tokens?|epochs?|GPUs?";

const RULES = [
  ["email", /[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g, (m) => m[0].toLowerCase()],
  ["url", /\bhttps?:\/\/[^\s<>()"']+[^\s<>()"'.,;:]|\bwww\.[^\s<>()"']+[^\s<>()"'.,;:]/gi, (m) => m[0].toLowerCase().replace(/^https?:\/\/(www\.)?|^www\./, "").replace(/\/$/, "")],
  ["phone", /(?<![\d.])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)/g, (m) => m[0].replace(/\D/g, "").replace(/^1(?=\d{10}$)/, "")],
  ["money", new RegExp(String.raw`(us\$|[$€£¥₹])\s?(${NUM})(?:\s?(thousand|million|billion|trillion|bn|mn|[kmb])\b)?`, "gi"),
    (m) => `${CUR[m[1].toLowerCase()]} ${fmt(num(m[2]) * (SCALE[m[3]?.toLowerCase()] || 1))}`],
  ["money", new RegExp(String.raw`(?<![\d$€£.,])(${NUM})\s?(thousand|million|billion|trillion)?\s?(dollars|usd|euros?|eur|gbp|pounds)\b`, "gi"),
    (m) => `${CUR[m[3].toLowerCase()] || "EUR"} ${fmt(num(m[1]) * (SCALE[m[2]?.toLowerCase()] || 1))}`],
  ["percent", new RegExp(String.raw`(?<![\d.,])(${NUM})\s?(?:%|percent\b|per cent\b)`, "gi"), (m) => `${fmt(num(m[1]))}%`],
  ["date", new RegExp(String.raw`\b(${MONTHS})\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?!\d)`, "gi"),
    (m) => (m[3] || /^\p{Lu}/u.test(m[1]) ? date(m[3], month(m[1]), +m[2]) : null)],   // "you may 5 …" is not May 5th
  ["date", new RegExp(String.raw`(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(${MONTHS})\.?,?\s+(\d{4})\b`, "gi"), (m) => date(m[3], month(m[2]), +m[1])],
  ["date", new RegExp(String.raw`\b(${MONTHS})\.?,?\s+(\d{4})\b`, "gi"), (m) => date(m[2], month(m[1]))],
  ["date", /(?<![\d-])((?:19|20)\d\d)-(\d\d)-(\d\d)(?![\d-])/g, (m) => date(m[1], +m[2], +m[3])],
  // 03/04/2024 is ambiguous across locales, so its value stays as written
  ["date", /(?<![\d/])\d{1,2}\/\d{1,2}\/(?:\d{4}|\d{2})(?![\d/])/g, (m) => m[0]],
  ["duration", new RegExp(String.raw`(?:\b[a-z]+(?:-[a-z]+)?\s\((\d+)\)|(?<![\d.,$])(\d+(?:\.\d+)?))[\s-](${UNIT})\b`, "gi"),
    (m) => `${m[1] || m[2]} ${m[3].toLowerCase().replace(/s$/, "")}${+(m[1] || m[2]) === 1 ? "" : "s"}`],
  ["quantity", new RegExp(String.raw`(?<![\d.,$])(${NUM})\s?(${MEASURE})(?![\p{L}\d])`, "gu"), (m) => `${fmt(num(m[1]))} ${m[2]}`],
];
export const PATTERN_LABELS = [...new Set(RULES.map((r) => r[0]))];

/** -> [{start,end,label,value,score:1}] in order, non-overlapping (earlier rules win). */
export function findPatterns(text) {
  const out = [];
  if (!/[\d@]|www\./i.test(text)) return out;
  for (const [label, re, value] of RULES) {
    for (const m of text.matchAll(re)) {
      const start = m.index, end = start + m[0].length;
      if (out.some((o) => o.start < end && start < o.end)) continue;
      const v = value(m);
      if (v) out.push({ start, end, label, value: v, score: 1 });
    }
  }
  return out.sort((a, b) => a.start - b.start);
}

/** Pattern hits beat overlapping model spans. */
export function mergeEntities(patterns, spans) {
  const keep = spans.filter((s) => !patterns.some((p) => p.start < s.end && s.start < p.end));
  return [...patterns, ...keep].sort((a, b) => a.start - b.start);
}
