#!/usr/bin/env python3
"""Rebuild models/ner/ from the published GLiNER checkpoint.

The published ONNX graph runs badly in a browser: WebGPU has no LSTM kernel, so
the single LSTM layer (and the NonZero/ScatterND word gathering around it) drags
every batch back to the CPU half way through. This splits the model into

    encoder.onnx   tokens -> word and label vectors   (word positions come in as
                                                        indices; JS knows them)
    lstm           wx.onnx + lstm.bin for WebGPU, lstm.onnx for the CPU
    head.onnx      vectors -> logits

and stores weights as int8, one scale per row, expanded to float while loading.
On WebGPU, src/ner-gpu.js reads the weights out of these files and does not use
onnxruntime at all; the graphs themselves run only on the CPU.
Checks the result against the original graph before writing anything.

    pip install onnx onnxslim onnxruntime numpy
    curl -L -o model.onnx https://huggingface.co/knowledgator/gliner-pii-edge-v1.0/resolve/main/onnx/model.onnx
    python tools/build_ner.py model.onnx models/ner
"""
import os, sys
import numpy as np, onnx, onnxslim, onnxruntime as ort
from onnx import TensorProto as T, helper as H, numpy_helper as nh
from onnx.utils import Extractor

src, out = sys.argv[1], sys.argv[2]
REPS = "/core/token_rep_layer/projection/Add_output_0"      # [B, L, 768]
LABELS, RNN = "/core/ScatterND_output_0", "/core/rnn/Gather_2_output_0"
D, HID = 768, 384
model = onnxslim.slim(onnx.load(src))
init = {i.name: nh.to_array(i) for i in model.graph.initializer}
lstm = next(n for n in model.graph.node if n.op_type == "LSTM")
W, R, B = (init[n] for n in lstm.input[1:4])
bias = B[:, : 4 * HID] + B[:, 4 * HID :]


def info(name, ty, shape):
    return H.make_tensor_value_info(name, ty, shape)


def finish(graph_nodes, inits, ins, outs, name):
    g = H.make_graph(graph_nodes, name, ins, outs, [nh.from_array(v, k) for k, v in inits.items()])
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 20)], ir_version=9)
    onnx.checker.check_model(m)
    return m


def sub(inputs, outputs):
    """Sub-graph between tensors, as (nodes, initializers)."""
    typed = onnx.ModelProto.FromString(model.SerializeToString())
    have = {v.name for v in [*typed.graph.value_info, *typed.graph.input, *typed.graph.output]}
    typed.graph.value_info.extend(info(n, T.FLOAT, None) for n in [*inputs, *outputs] if n not in have)
    g = Extractor(typed).extract_model(inputs, outputs).graph
    return list(g.node), {i.name: nh.to_array(i) for i in g.initializer}


# --- encoder: ... -> reps -> flatten -> gather words / labels by index
nodes, inits = sub(["input_ids", "attention_mask"], [REPS])
inits["flat"] = np.array([-1, D], np.int64)
nodes += [H.make_node("Reshape", [REPS, "flat"], ["reps"]),
          H.make_node("Gather", ["reps", "word_idx"], ["words"], axis=0),
          H.make_node("Gather", ["reps", "label_idx"], ["labels"], axis=0)]
enc = finish(nodes, inits, [info(n, T.INT64, s) for n, s in [("input_ids", ["B", "L"]), ("attention_mask", ["B", "L"]), ("word_idx", ["B", "W"]), ("label_idx", ["B", "C"])]],
             [info("words", T.FLOAT, ["B", "W", D]), info("labels", T.FLOAT, ["B", "C", D])], "encoder")

# --- LSTM: input projection for both directions (GPU) / the stock op (CPU)
wx = finish([H.make_node("MatMul", ["words", "w"], ["m"]), H.make_node("Add", ["m", "b"], ["wx"])],
            {"w": np.concatenate([W[0], W[1]]).T.copy(), "b": bias.reshape(-1)},
            [info("words", T.FLOAT, ["B", "W", D])], [info("wx", T.FLOAT, ["B", "W", 8 * HID])], "wx")
cpu = finish([H.make_node("Transpose", ["words"], ["x"], perm=[1, 0, 2]),
              H.make_node("LSTM", ["x", "w", "r", "b", "lens"], ["y"], hidden_size=HID, direction="bidirectional"),
              H.make_node("Transpose", ["y"], ["z"], perm=[2, 0, 1, 3]), H.make_node("Reshape", ["z", "s"], ["rnn"])],
             {"w": W, "r": R, "b": B, "s": np.array([0, 0, D], np.int64)},
             [info("words", T.FLOAT, ["B", "W", D]), info("lens", T.INT32, ["B"])], [info("rnn", T.FLOAT, ["B", "W", D])], "lstm")

# --- head. The original scores every (word, label) pair with
#         mlp([t_a, l_a, t_b * l_b])   where t = rnn @ Wt + bt,  l = labels @ Wl + bl
#     and materialises a [B, W, C, 2304] tensor to do it. The first MLP layer is
#     linear, so its t_a and l_a parts need computing once per word and once per
#     label; only t_b * l_b is per pair. Same numbers, ~2.3x less arithmetic.
P, S_ = "core.scorer.", "/core/scorer/"
mats = {n.name[len(S_):]: init[n.input[1]] for n in model.graph.node if n.op_type == "MatMul" and n.name.startswith(S_)}
wt, wl, w0, w3 = (mats[k] for k in ("proj_token/MatMul", "proj_label/MatMul", "out_mlp/out_mlp.0/MatMul", "out_mlp/out_mlp.3/MatMul"))
bt, bl, b0, b3 = (init[P + k + ".bias"] for k in ("proj_token", "proj_label", "out_mlp.0", "out_mlp.3"))
node = H.make_node
hn = [node("MatMul", ["rnn", "w_ta"], ["ta"]), node("Unsqueeze", ["ta", "two"], ["ta4"]),
      node("MatMul", ["labels", "w_la"], ["la"]), node("Unsqueeze", ["la", "one"], ["la4"]),
      node("MatMul", ["rnn", "w_tb"], ["tb0"]), node("Add", ["tb0", "b_tb"], ["tb"]), node("Unsqueeze", ["tb", "two"], ["tb4"]),
      node("MatMul", ["labels", "w_lb"], ["lb0"]), node("Add", ["lb0", "b_lb"], ["lb"]), node("Unsqueeze", ["lb", "one"], ["lb4"]),
      node("Mul", ["tb4", "lb4"], ["tl"]), node("MatMul", ["tl", "w_c"], ["c"]),
      node("Add", ["c", "ta4"], ["h0"]), node("Add", ["la4", "b_0"], ["lb1"]), node("Add", ["h0", "lb1"], ["h1"]),
      node("Relu", ["h1"], ["h2"]), node("MatMul", ["h2", "w_3"], ["h3"]), node("Add", ["h3", "b_3"], ["logits"])]
head = finish(hn, {"w_ta": wt[:, :D] @ w0[:D], "w_la": wl[:, :D] @ w0[D : 2 * D], "w_tb": wt[:, D:].copy(), "w_lb": wl[:, D:].copy(), "w_c": w0[2 * D :].copy(),
                   "b_tb": bt[D:].copy(), "b_lb": bl[D:].copy(), "b_0": b0 + bt[:D] @ w0[:D] + bl[:D] @ w0[D : 2 * D], "w_3": w3, "b_3": b3,
                   "two": np.array([2], np.int64), "one": np.array([1], np.int64)},
              [info("rnn", T.FLOAT, ["B", "W", D]), info("labels", T.FLOAT, ["B", "C", D])], [info("logits", T.FLOAT, ["B", "W", "C", 3])], "head")


def int8(m):
    """Weights -> int8 with one scale per output (row for lookups and LSTMs)."""
    m = onnx.ModelProto.FromString(m.SerializeToString())
    g, keep, nodes = m.graph, [], []
    for i in g.initializer:
        a = nh.to_array(i)
        if a.dtype != np.float32 or a.size < 4096:
            keep.append(i)
            continue
        op = next(n.op_type for n in g.node if i.name in n.input)
        if a.ndim == 3:  # LSTM W/R: [dir, gates, in]
            a2, shape = a.reshape(-1, a.shape[-1]), a.shape
        else:
            a2, shape = a, None
        ax = 1 if op == "MatMul" else 0
        sc = np.maximum(np.abs(a2).max(axis=1 - ax), 1e-9).astype(np.float32) / 127
        q = np.clip(np.round(a2 / (sc[None] if ax else sc[:, None])), -127, 127).astype(np.int8)
        keep += [nh.from_array(q, i.name + "_q"), nh.from_array(sc, i.name + "_s")]
        nodes.append(H.make_node("DequantizeLinear", [i.name + "_q", i.name + "_s"], [i.name + ("_f" if shape else "")], axis=ax))
        if shape:
            keep.append(nh.from_array(np.array(shape, np.int64), i.name + "_shape"))
            nodes.append(H.make_node("Reshape", [i.name + "_f", i.name + "_shape"], [i.name]))
    old = list(g.node)
    del g.initializer[:], g.node[:]
    g.initializer.extend(keep)
    g.node.extend(nodes + old)
    return m


def rec_bin():
    """Recurrent weights for the shader: per-row scales (float32) then int8 rows."""
    a = R.reshape(-1, HID)
    sc = np.maximum(np.abs(a).max(axis=1), 1e-9).astype(np.float32) / 127
    return sc.tobytes() + np.clip(np.round(a / sc[:, None]), -127, 127).astype(np.int8).tobytes()


parts = {"encoder.onnx": enc, "wx.onnx": wx, "lstm.onnx": cpu, "head.onnx": head}

# --- check against the original on random padded input
rng = np.random.default_rng(0)
Bn, Wn, C, L = 3, 40, 5, 70
ids = rng.integers(100, 40000, (Bn, L)); att = np.zeros((Bn, L), np.int64); wm = np.zeros((Bn, L), np.int64)
ids[:, 1 : 1 + 2 * C : 2] = 50368; ids[:, 1 + 2 * C] = 50369
lens = np.array([40, 31, 12])
widx = np.zeros((Bn, Wn), np.int64); lidx = np.arange(1, 1 + 2 * C, 2)[None] + np.arange(Bn)[:, None] * L
for b, n in enumerate(lens):
    p = 2 + 2 * C + np.arange(n)
    wm[b, p] = np.arange(1, n + 1); att[b, : p[-1] + 2] = 1; widx[b, :n] = b * L + p
S = lambda m: ort.InferenceSession(m if isinstance(m, str) else m.SerializeToString(), providers=["CPUExecutionProvider"])
want = S(model).run(None, dict(input_ids=ids, attention_mask=att, words_mask=wm, text_lengths=lens[:, None]))[0]


def run(ms):
    words, labels = S(ms["encoder.onnx"]).run(None, dict(input_ids=ids, attention_mask=att, word_idx=widx, label_idx=lidx))
    rnn = S(ms["lstm.onnx"]).run(None, dict(words=words, lens=lens.astype(np.int32)))[0]
    return S(ms["head.onnx"]).run(None, dict(rnn=rnn, labels=labels))[0], words, rnn


valid = np.arange(Wn)[None] < lens[:, None]
got, words, rnn = run(parts)
err = np.abs(got - want)[valid].max()
print(f"split vs original: max logit error {err:.2e}")
assert err < 5e-3
packed = {k: int8(m) for k, m in parts.items()}
got8, _, _ = run(packed)
print(f"int8  vs original: max logit error {np.abs(got8 - want)[valid].max():.3f}, mean {np.abs(got8 - want)[valid].mean():.4f}")

os.makedirs(out, exist_ok=True)
for k, m in packed.items():
    onnx.save(m, os.path.join(out, k))
open(os.path.join(out, "lstm.bin"), "wb").write(rec_bin())
for f in sorted(os.listdir(out)):
    print(f"  {os.path.getsize(os.path.join(out, f)) / 1e6:7.2f} MB  {f}")
