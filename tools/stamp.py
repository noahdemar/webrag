#!/usr/bin/env python3
"""Mark a release: run before every publish.

Browsers may keep files from GitHub Pages for ten minutes, so just after an update
someone could get the new page with old code. index.html carries the release id,
version.json carries the live one with the list of files, and the loader in
index.html fetches everything afresh when they differ.

    python3 tools/stamp.py           # write the id
    python3 tools/stamp.py --check   # fail if it is out of date
"""
import hashlib, json, pathlib, re, sys

root = pathlib.Path(__file__).resolve().parent.parent
page, live = root / "index.html", root / "version.json"
mark = re.compile(r'data-version="[^"]*"')
files = ["styles.css"] + sorted(p.relative_to(root).as_posix() for p in (root / "src").glob("*.js"))
html = page.read_text()
h = hashlib.sha256(mark.sub('data-version=""', html).encode())
for f in files:
    h.update(f.encode() + (root / f).read_bytes())
version = h.hexdigest()[:12]
new_html, new_live = mark.sub(f'data-version="{version}"', html), json.dumps({"id": version, "files": files}, indent=0) + "\n"
if "--check" in sys.argv:
    ok = html == new_html and live.exists() and live.read_text() == new_live
    sys.exit(0 if ok else "out of date: run python3 tools/stamp.py")
page.write_text(new_html); live.write_text(new_live)
print(version)
