#!/usr/bin/env python3
"""Qwen4 の n-gram の表（HF の safetensors・bf16・128 枚・計 38.15 GiB）を 1 つの GGUF に詰め直す（量子化して小さくする）。

  テンソルは 1 つ: ple.{il}.table [dim=128][行 160,003,584]（ggml の順。1 行 = 1 つの n-gram の埋め込み）。
  型: q8_0（136 バイト／行・20.27 GiB）・q5_0（88・13.11 GiB）・q4_0（72・10.73 GiB）・bf16（256・38.15 GiB）。
  量子化は llama.cpp の libggml-base.so の ggml_quantize_chunk（imatrix なし＝quantize_row_*_ref と同じ丸め。
  Tachyon の TACHYON_PLE_FAKEQ の試しと同じ数になる）。
  hash の定数（掛け数・頭の頭・頭の大きさ）も metadata に写す（Tachyon は本体の GGUF と同じかを確かめてから使う）。

  使い方（CPU だけ・RAM は 1 枚ずつ＝数 GB）:
    CUDA_VISIBLE_DEVICES="" python3 tools/qwen4_ple_pack.py --src <HF の置き場> --out <x.gguf> [--type q8_0]
    tools/qwen4_ple_pack.py --check <x.gguf> --src <HF の置き場> [--rows 100000]   … 行を抜き出して bf16 と比べる
  Tachyon には --ple-dir <x.gguf>（TACHYON_PLE_DIR）で渡す。
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from qwen4_convert import ST, lib, quantize  # noqa: E402

TYPES = {"bf16": (30, None), "q8_0": (8, 34), "q5_0": (6, 22), "q4_0": (2, 18)}
ALIGN = 32


def wstr(f, s):
    b = s.encode()
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def kv_str(f, k, v):
    wstr(f, k)
    f.write(struct.pack("<I", 8))
    wstr(f, v)


def kv_u32(f, k, v):
    wstr(f, k)
    f.write(struct.pack("<II", 4, v))


def kv_u64(f, k, v):
    wstr(f, k)
    f.write(struct.pack("<IQ", 10, v))


def pad(f):
    n = (-f.tell()) % ALIGN
    f.write(b"\0" * n)


def table_info(st, cfg):
    tc = cfg.get("text_config", cfg)
    # config の ple_layer_ids は 1 始まり（[2] = 層 1）。表は 1 層ぶんだけ
    assert len(tc["ple_layer_ids"]) == 1, tc["ple_layer_ids"]
    il = tc["ple_layer_ids"][0] - 1
    pre = "model.language_model."
    e = f"{pre}layers.{il}.ple.ple_embedding."
    parts = tc["split_ngram_parts"]
    names = [f"{e}ngram_embedding.shard_{i}.weight" for i in range(parts)]
    shapes = [st.info(n)["shape"] for n in names]
    for n, h in zip(names, (st.info(n) for n in names)):
        assert h["dtype"] == "BF16", (n, h["dtype"])
    return tc, il, e, names, shapes


def bf16_rows(st, name, r0=0, n=None):
    h, mv = st.raw(name)
    rows, dim = h["shape"]
    u = np.frombuffer(mv, dtype=np.uint16).reshape(rows, dim)
    if n is not None:
        u = u[r0:r0 + n]
    return (u.astype(np.uint32) << 16).view(np.float32)


def pack(a):
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    st = ST(a.src)
    tc, il, e, names, shapes = table_info(st, cfg)
    dim = shapes[0][1]
    assert all(sh[1] == dim for sh in shapes), "shard ごとに幅が違う"
    nrows = sum(s[0] for s in shapes)
    gt, bs = TYPES[a.type]
    rb = dim * 2 if gt == 30 else lib().ggml_row_size(gt, dim)
    total = nrows * rb
    print(f"表: {len(names)} 枚・{nrows} 行 × {dim} → {a.type} {rb} バイト／行・{total / 2**30:.2f} GiB（{total} バイト）", flush=True)
    free = os.statvfs(os.path.dirname(os.path.abspath(a.out)))
    avail = free.f_bavail * free.f_frsize
    if avail - total < a.min_free_gib * 2**30:
        sys.exit(f"置き場の空きが {avail / 2**30:.1f} GiB。書くと {a.min_free_gib} GiB を切る。やめる")
    tmp = a.out + ".part"
    t0 = time.time()
    with open(tmp, "wb") as f:
        A = "qwen4moe."
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        meta = [
            ("s", "general.architecture", "qwen4moe"),
            ("s", "general.name", "Qwen4-35B-A3B n-gram embedding table"),
            ("s", "general.license", "apache-2.0"),
            ("s", "general.type", "ple_table"),
            ("u32", "general.alignment", ALIGN),
            ("u32", A + "ple.table_layer", il),
            ("u64", A + f"ple.{il}.table_rows", nrows),
            ("s", A + f"ple.{il}.multipliers", ",".join(map(str, st.i64(e + "layer_multipliers")))),
            ("s", A + f"ple.{il}.head_offsets", ",".join(map(str, st.i64(e + "ngram_heads_offsets")))),
            ("s", A + f"ple.{il}.head_vocab_sizes", ",".join(map(str, st.i64(e + "ngram_heads_vocab_sizes")))),
            ("s", A + f"ple.{il}.source", f"{e}ngram_embedding.shard_{{0..{len(names) - 1}}}.weight (BF16) -> {a.type}"),
        ]
        f.write(struct.pack("<QQ", 1, len(meta)))
        for t, k, v in meta:
            {"s": kv_str, "u32": kv_u32, "u64": kv_u64}[t](f, k, v)
        # テンソルの目次
        wstr(f, f"ple.{il}.table")
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<QQ", dim, nrows))
        f.write(struct.pack("<I", gt))
        f.write(struct.pack("<Q", 0))
        pad(f)
        d0 = f.tell()
        for i, n in enumerate(names):
            x = bf16_rows(st, n)
            if gt == 30:
                b = (x.view(np.uint32) >> 16).astype(np.uint16)
            else:
                b = quantize(x, gt, a.threads)
            assert b.nbytes == x.shape[0] * rb, (n, b.nbytes)
            b.tofile(f)
            del x, b
            if i % 8 == 0 or i == len(names) - 1:
                print(f"[{time.time() - t0:6.1f}s] {i + 1}/{len(names)} → {(f.tell() - d0) / 2**30:.2f} GiB", flush=True)
        assert f.tell() - d0 == total, (f.tell() - d0, total)
    os.replace(tmp, a.out)
    print(f"終わり: {a.out} {os.path.getsize(a.out)} バイト・{time.time() - t0:.0f} 秒", flush=True)


def dequant(gt, b, dim):
    """b: [n][rb] uint8 → f32 [n][dim]（Tachyon の dec_row と同じ式）"""
    n = b.shape[0]
    if gt == 30:
        return (np.ascontiguousarray(b).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, dim)
    nb = dim // 32
    bs = TYPES[{8: "q8_0", 6: "q5_0", 2: "q4_0"}[gt]][1]
    blk = b.reshape(n, nb, bs)
    d = blk[:, :, :2].copy().view(np.float16).astype(np.float32)  # [n][nb][1]
    if gt == 8:
        q = blk[:, :, 2:].view(np.int8).astype(np.float32)
    elif gt == 2:
        qs = blk[:, :, 2:]
        q = np.concatenate([(qs & 15).astype(np.int32) - 8, (qs >> 4).astype(np.int32) - 8], -1).astype(np.float32)
    else:
        qh = blk[:, :, 2:6].copy().view(np.uint32)  # [n][nb][1]
        qs = blk[:, :, 6:]
        j = np.arange(16, dtype=np.uint32)
        h0 = ((qh >> j) << 4) & 0x10
        h1 = (qh >> (j + 12)) & 0x10
        lo = ((qs & 15).astype(np.uint32) | h0).astype(np.int32) - 16
        hi = ((qs >> 4).astype(np.uint32) | h1).astype(np.int32) - 16
        q = np.concatenate([lo, hi], -1).astype(np.float32)
    return (q * d).reshape(n, dim)


def check(a):
    """目次・定数・抜き出した行を HF の bf16 と比べる"""
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    st = ST(a.src)
    tc, il, e, names, shapes = table_info(st, cfg)
    sys.path.insert(0, os.path.join(os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/llama.cpp")), "gguf-py"))
    import gguf
    r = gguf.GGUFReader(a.check)
    kv = {f.name: f for f in r.fields.values()}

    def sv(k):
        f = kv[k]
        return bytes(f.parts[f.data[0]]).decode()
    for k, src in (("multipliers", "layer_multipliers"), ("head_offsets", "ngram_heads_offsets"), ("head_vocab_sizes", "ngram_heads_vocab_sizes")):
        want = ",".join(map(str, st.i64(e + src)))
        got = sv(f"qwen4moe.ple.{il}.{k}")
        assert got == want, (k, got, want)
    t = r.tensors[0]
    gt = int(t.tensor_type)
    dim = shapes[0][1]
    nrows = sum(s[0] for s in shapes)
    assert t.name == f"ple.{il}.table" and list(t.shape) == [dim, nrows], (t.name, t.shape)
    raw = np.asarray(t.data).reshape(nrows, -1)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(nrows, a.rows, replace=False))
    rows = np.concatenate([[0, nrows - 1], rows])
    starts = np.cumsum([0] + [sh[0] for sh in shapes])

    def ref_row(x):
        i = int(np.searchsorted(starts, x, side="right")) - 1
        return bf16_rows(st, names[i], int(x - starts[i]), 1)[0]
    ref = np.stack([ref_row(x) for x in rows])
    got = dequant(gt, raw[rows], dim)
    err = got - ref
    rel = np.sqrt((err ** 2).sum(-1) / np.maximum((ref ** 2).sum(-1), 1e-30))
    print(f"{a.check}: 型 {gt}・{nrows} 行・定数は同じ。抜き出した {len(rows)} 行: 相対誤差（行の L2）平均 {rel.mean():.4f}・最大 {rel.max():.4f}・"
          f"最大の絶対誤差 {np.abs(err).max():.5f}（表の値の最大 {np.abs(ref).max():.4f}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out")
    ap.add_argument("--type", default="q8_0", choices=list(TYPES))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-free-gib", type=float, default=30.0)
    ap.add_argument("--check")
    ap.add_argument("--rows", type=int, default=100000)
    a = ap.parse_args()
    if a.check:
        check(a)
    else:
        assert a.out, "--out が要る"
        pack(a)


if __name__ == "__main__":
    main()
