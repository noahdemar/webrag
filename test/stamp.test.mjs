// The release id must match the files, or browsers can mix old and new code after an update.
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";

test("index.html and version.json carry the id of the current files", () => {
  const r = spawnSync("python3", ["tools/stamp.py", "--check"], { cwd: new URL("..", import.meta.url), encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr);
});
