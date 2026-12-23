# Third-party components

The MIT licence in `LICENSE` covers this project's own code. These parts keep their own terms:

| Component | Where | Licence |
| --- | --- | --- |
| [pdf.js](https://github.com/mozilla/pdf.js) 6.4 | `vendor/pdfjs/` | Apache-2.0 |
| [onnxruntime-web](https://github.com/microsoft/onnxruntime) 1.30 | `vendor/ort/` | MIT |
| [hyparquet-writer](https://github.com/hyparam/hyparquet-writer) | `vendor/hyparquet-writer.min.mjs` | MIT (`vendor/hyparquet-writer.LICENSE`) |
| [tokenizers.js](https://github.com/huggingface/tokenizers.js) | `vendor/tokenizers.min.mjs` | Apache-2.0 (`vendor/tokenizers.LICENSE`) |
| [gliner-pii-edge-v1.0](https://huggingface.co/knowledgator/gliner-pii-edge-v1.0) by Knowledgator | `models/ner/` | Apache-2.0 (`models/ner/LICENSE`) |
| Scoring rules ported from [olmocr](https://github.com/allenai/olmocr) by Ai2 | `bench/hard.js` | Apache-2.0 |

`models/ner/` is a **modified** version of the published model: split into encoder, LSTM and scoring head, with the first scoring layer refactored and the weights stored as int8. `tools/build_ner.py` makes those changes.

The Apache-2.0 text is in `models/ner/LICENSE`.

Not included in this repository:

- [EmbeddingGemma](https://ai.google.dev/gemma/docs/embeddinggemma), downloaded only if you turn on semantic search, under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) test pages (ODC-BY-1.0), downloaded by `tools/get_hard_pdfs.py` for benchmarking. The pages themselves belong to their publishers, so don't commit them.
