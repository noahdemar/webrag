# Webrag (we brag)

Private, in-browser reading and search for PDFs and scanned images. Drop in files or whole folders. Webrag reads every page in parallel, picks out names, rules and formulas, links different spellings of the same name, and lets you search it all and jump to the highlighted source page. Nothing is uploaded and no API is called: OCR, entity recognition, indexing and search all run on your machine.

## Features

- **Text extraction with OCR fallback.** Uses the PDF text layer when it's trustworthy and falls back to on-device OCR (ONNX models in `models/`) when it isn't. Lines are put into reading order by a small layout model.
- **Parallel, bulk extraction.** Each page goes to a pool of workers that own it end to end: render, OCR, reading order, rules. Many documents share the pool, a failed page is retried once and then reported, and a job cut short by a reload picks up where it stopped. See [Speed](#speed).
- **Entities.** A compact [GLiNER](https://github.com/urchade/GLiNER) model (48 MB, in `models/ner/`) finds people, organizations, places, products and laws. The labels are plain words, so you can ask for "drug, court case, chemical" instead. Dates, money, percentages, durations and contact details come from patterns and are normalised.
- **Entity linking.** `Toys "R" Us, Inc.`, `ToysRUs` and `Toys are Us` become one entity across all documents. Links come from legal forms, sound-alike letters, acronyms, short forms, typos and OCR slips, and each alias says why it was linked. It is cautious: Windows 11 and Windows 12 stay apart.
- **Rules, formulas and dense facts.** Obligations, prohibitions, permissions, conditions, limits, definitions and formulas are pulled out with their subject and values. Formulas are shown as a crop of the page, because line OCR can garble stacked maths.
- **Tables.** Tables in PDFs and scans are rebuilt as rows and columns. Read them in Insights, copy them into a spreadsheet, save them as CSV, or find them in search, where matching rows show under their headings.
- **How rules connect.** Each rule and formula shows what it relies on and what relies on it: citations ("subject to Section 4.2", "using Eq. 3"), defined terms, formula variables, calculated values and sentences that carry on from the one before. References to sections that aren't in the document are pointed out. The JSON export has the same links.
- **Exact / regex search on WebGPU.** A table-driven NFA kernel runs one GPU thread per line. It mirrors a JS implementation that's used when WebGPU isn't available. Lines are stored in blocks, so the library can grow past the GPU's limit for one buffer.
- **Fuzzy search on WebGPU.** Bit-parallel approximate matching (Wu–Manber bitap, up to 3 edits) with an anchored backward pass to recover where each match starts. It ignores case, spaces and hyphens, so `important` finds the OCR-split `im portant` and `villagisation` finds `Villagization`. About 5–15 ms over 18.7k lines, against 70–370 ms for the JS fallback.
- **Semantic search (opt-in, under Advanced).** Off by default. Nothing is shown, downloaded or run until you switch it on. [EmbeddingGemma-300M](https://huggingface.co/google/embeddinggemma-300m) (q4 ONNX) runs on WebGPU via onnxruntime-web. Pages are split into passages of about 80 words, embedded at 256 dimensions (Matryoshka truncation) and kept in IndexedDB. The model (≈200 MB) downloads once from Hugging Face the first time you turn semantic search on, and is then cached by the browser.
- **Highlights on the source page.** The viewer re-reads the page's text runs, rebuilds the matched line, and measures glyph advances in the PDF's own font. This gives word-level boxes on the rendered original, including scanned books with an invisible OCR text layer. Pages that only have OCR text fall back to estimated positions inside the line box.
- **Page map.** A grid of every page, coloured where results land. Click a page to open it, use ← / → to step between result pages, and press Enter in the search box to jump to the next one.
- **Library and exports.** Everything persists in the browser: extracted text in IndexedDB, original files in OPFS so previews survive reloads. Export a `.jsonl` dump (re-importable) or a **Parquet** file with one row per line (`file, page, line, text, x0, y0, x1, y1`; boxes in PDF points, top-left origin), ready for DuckDB, pandas or Polars.

## Run it

It's a static site, but multithreaded WASM needs cross-origin isolation headers, so use the bundled server:

```bash
python3 serve.py 8000
```

Then open <http://localhost:8000>. You'll want a browser with WebGPU (recent Chrome, Edge or Safari) for the fast paths. Everything also works without it, just more slowly.

Keyboard: `/` focuses search, `Enter` opens the next result page, `←` / `→` step through result pages, `Esc` closes the viewer.

## Speed

Measured on an M1 Max in Chromium with WebGPU, OCR forced on every page, on held-out pages of [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench): old scans, tiny print, multi-column layouts, tables and old maths.

| | Pages/s | Checks passed |
| --- | ---: | ---: |
| Eight GPU workers (default on 10+ cores) | 11.4 | 58.1% |
| Same, before tuning | 6.8 | 58.1% |

These are medians of three alternating runs over 104 pages while the machine was also doing other work. The checks are a port of the benchmark's own rules, except that maths is a looser text match, so don't compare the percentage with the public leaderboard. By category, on 181 held-out pages: headers and footers 92%, tables 72%, multi-column order 72%, tiny print 70%, old scans (mostly handwriting) 16%, old maths 10%.

The text recogniser has since been rewritten as WebGPU shaders. In alternating runs on a busier machine that took the same pages from 7.1 to 9.2 pages/s (medians), with the same checks passed. Moving the CPU's pixel loops (grey conversion, shrinking, skew) to WebAssembly SIMD made it another 1.2 to 1.4 times faster, with identical output.

Expect about 6 GB of GPU memory with eight workers and 4 GB with four. Entity recognition, also written as shaders, shares the GPU and reads about 20,000 words/s of real pages on a busy machine and 28,000 on a quiet one. Linking 200,000 mentions takes about 0.1 s. Without WebGPU everything still runs on the CPU, several times slower.

To reproduce: `python3 tools/get_hard_pdfs.py` (262 MB), then open `/bench/bench.html` and follow the page.

## Tests

```bash
node --test test/*.test.mjs
```

`test/ner.browser.js` checks the entity model against its Python reference and scores it on nine hand-labelled passages (F1 0.94). Run it from the browser console; the file says how. `test/search.browser.js` checks GPU search against the JavaScript version on up to 150,000 lines.

## Layout

```
index.html, styles.css    UI
src/main.js               app wiring: ingest queue, search modes, viewer, exports
src/pdf-extract.js        pdf.js text layer -> runs -> lines; page rendering
src/pool.js               page scheduler: many documents, many workers
src/page.worker.js        one page end to end: read or render, OCR, analyse
src/ocr.js, image.js      OCR + reading-order pipeline (onnxruntime-web)
src/rec-gpu.js            the text recogniser written directly for WebGPU
src/setup.js              first-visit setup panel
src/tables.js             tables as rows and columns: display, copy, CSV
src/doc-grid.js           every document with its grid of pages
src/onnx-weights.js       reads weights out of .onnx files for the *-gpu.js models
src/analyse.js            lines -> passages (passages.js), typed values
                          (patterns.js), rules and formulas (dense.js)
src/depend.js             which rules and formulas rely on which
src/pixels.c, pixels.js   pixel loops in WebAssembly (build: tools/build_pixels.sh)
src/ner.js, ner.worker.js entity model: input building, decoding, inference
src/ner-gpu.js            the entity model written directly for WebGPU
src/link.js, recall.js    entity linking; second look for names already found
src/insights.js, insights-ui.js   the Insights tab
src/regex.js, search.js   regex -> NFA tables; JS matcher
src/gpu-search.js         WebGPU kernels (regex + fuzzy) and buffers
src/fuzzy.js              fuzzy matcher: normalization, JS reference, WGSL
src/highlight.js          match -> glyph-accurate rects on the source page
src/semantic.js           passage chunking, vector store, ranking
src/embed.worker.js       EmbeddingGemma download/cache + inference
src/store.js              line store, IndexedDB, OPFS, dumps
tools/                    rebuild models/ner, fetch the benchmark pages
bench/, test/             benchmark and tests
vendor/                   pdf.js, onnxruntime-web, hyparquet-writer, tokenizers.js
```

## Publishing

Run `python3 tools/stamp.py` before committing a release. It marks the page with an id for the current files, so browsers that still hold older ones fetch them all again. A test fails if you forget.

## Licence

[MIT](LICENSE). Bundled libraries and the entity model keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
