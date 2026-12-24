import test from "node:test"; import assert from "node:assert/strict"; import fs from "node:fs";
import { readOnnx } from "../src/onnx-weights.js";
for (const [file, classes] of [["rec", 1678], ["rec_cjk", 9968]]) test(`reads the weights rec-gpu.js needs from ${file}.onnx`, () => {
  const { tensors, nodes } = readOnnx(new Uint8Array(fs.readFileSync(new URL(`../models/${file}.onnx`, import.meta.url))));
  assert.deepEqual(tensors.get("rec.head.weight").dims, [classes, 128, 1]);
  assert.deepEqual(tensors.get("rec.stem.weight").dims, [128, 1, 32, 4]);
  for (let i = 0; i < 10; i++) {
    const [, w, b] = nodes.get(`/rec/blocks.${i}/dw/Conv`).inputs;
    assert.equal(tensors.get(w).data.length, 128 * 9); assert.equal(tensors.get(b).data.length, 128);
    for (const k of ["expand", "se.fc1", "se.fc2", "project"]) assert.ok(tensors.get(`rec.blocks.${i}.${k}.weight`).data.every(Number.isFinite));
  }
});
test("reads int8 weights, and nodes by output name, for ner-gpu.js", () => {
  const { tensors, nodes } = readOnnx(new Uint8Array(fs.readFileSync(new URL("../models/ner/head.onnx", import.meta.url))));
  const [q, scale] = nodes.get("w_c").inputs;
  assert.deepEqual(tensors.get(q).dims, [768, 3072]);
  assert.ok(tensors.get(q).data instanceof Int8Array); assert.equal(tensors.get(q).data.length, 768 * 3072);
  assert.equal(tensors.get(scale).data.length, 3072);
});
