#!/usr/bin/env python3
"""Download the hard-page benchmark (olmOCR-bench, ODC-BY-1.0, about 262 MB) into
bench/_hard/, which git ignores. Skips the arXiv maths pages: they are clean
renders. Safe to re-run; finished files are kept.

    python3 tools/get_hard_pdfs.py
"""
import concurrent.futures as cf, glob, hashlib, json, os, re, time, urllib.parse, urllib.request

DATA = "allenai/olmOCR-bench"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "_hard", "olmocr")


def listing():
    url = f"https://huggingface.co/api/datasets/{DATA}/tree/main?recursive=true&limit=1000"
    while url:
        r = urllib.request.urlopen(url, timeout=30)
        yield from (f for f in json.load(r) if f["type"] == "file")
        m = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
        url = m and m.group(1)


def get(f):
    path = os.path.normpath(os.path.join(OUT, f["path"].replace("bench_data/", "", 1)))
    if not path.startswith(os.path.normpath(OUT) + os.sep):
        raise ValueError(f"unexpected path {f['path']}")
    if os.path.exists(path) and os.path.getsize(path) == f["size"]:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(5):
        try:
            url = f"https://huggingface.co/datasets/{DATA}/resolve/main/" + urllib.parse.quote(f["path"])
            body = urllib.request.urlopen(url, timeout=60).read()
            if len(body) != f["size"]:
                raise IOError("short read")
            with open(path, "wb") as fh:
                fh.write(body)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1 + 2 * attempt)


files = [f for f in listing() if f["path"].endswith((".pdf", ".jsonl")) and "arxiv_math" not in f["path"]]
with cf.ThreadPoolExecutor(16) as ex:
    list(ex.map(get, files))

checks = {}
for name in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
    for line in open(name, encoding="utf-8"):
        t = json.loads(line)
        checks.setdefault(t["pdf"], []).append({k: v for k, v in t.items() if v is not None and k not in ("url", "checked", "pdf", "page")})
# One page in six (by hash) is for tuning; report results on the held-out rest.
index = [dict(pdf=p, tune=int(hashlib.md5(p.encode()).hexdigest(), 16) % 6 == 0, tests=t)
         for p, t in sorted(checks.items()) if os.path.exists(os.path.join(OUT, "pdfs", p))]
with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as fh:
    json.dump(index, fh)
print(f"{len(index)} pages, {sum(p['tune'] for p in index)} for tuning, {sum(len(p['tests']) for p in index)} checks")
