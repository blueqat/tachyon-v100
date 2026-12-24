#!/usr/bin/env python3
"""llama.cpp 用の Qwen4-35B-A3B の GGUF（arch qwen4exp。公開されている物）→ Tachyon-v100 が読む GGUF（arch qwen4moe）。

  重みの大半（専門家・埋め込み・lm_head・注意）は、量子化したバイトのまま写す（値は変わらない）。
  まとめてあるテンソルは行で切り分ける: attn_qkv_gate → attn_qkv・attn_gate、ssm_beta_alpha → ssm_beta・ssm_alpha、
  hc_*_down_inject → hc_*_down・hc_*_inj。Tachyon の側で型が決まっている小さい物だけ、Q8_0 か F32 に直す。
  MTP（nextn の層）は入れない（tools/qwen4_convert.py --mtp-out で作る）。n-gram の表も入れない（実行時に --ple-dir）。

  使い方（CPU だけ・メモリは 1 GB ほど）:
    python3 tools/qwen4_from_llamacpp.py --src <x-00001-of-0000N.gguf> --out <y.gguf> [--threads 4]
    python3 tools/qwen4_from_llamacpp.py --check <y.gguf> --ref <tools/qwen4_convert.py で作った物.gguf>   … 並びの確かめ（値の近さ）
"""
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_convert import GGML_F32, GGML_Q8_0, QT, gguf, lib, quantize  # noqa: E402

A, B = "qwen4exp.", "qwen4moe."
# 両方で同じ名前の設定
SAME = ["context_length", "embedding_length", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
        "attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.dimension_count", "rope.dimension_sections", "expert_count",
        "expert_used_count", "expert_feed_forward_length", "expert_shared_feed_forward_length", "ssm.conv_kernel", "ssm.state_size",
        "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size", "full_attention_interval", "ple.layers", "ple.ngram_size",
        "ple.heads_per_ngram", "ple.conv_kernel", "ple.eos_token_id"]
RENAME = {"hyper_connection.count": "hc.count", "hyper_connection.low_rank": "hc.lowrank", "attention.indexer.head_count": "indexer.head_count",
          "attention.indexer.key_length": "indexer.key_length", "attention.indexer.top_k": "indexer.budget"}
# バイトのまま写す名前（blk.N. を取った物）
COPY = {f"{n}.weight" for n in ("ffn_gate_exps ffn_up_exps ffn_down_exps ffn_gate_shexp ffn_up_shexp ffn_down_shexp ffn_gate_inp ffn_gate_inp_shexp "
                                "attn_q attn_k attn_v attn_output attn_q_norm attn_k_norm hc_attn_norm hc_ffn_norm ssm_out ssm_norm ssm_conv1d "
                                "ple_norm_key ple_norm_query ple_norm_conv").split()} | {"ssm_a", "ssm_dt.bias"}
NAMES = {"indexer.q_norm.weight": "idx_q_norm.weight", "indexer.k_norm.weight": "idx_k_norm.weight"}
TO_Q8 = {"hc_attn_up.weight": "hc_attn_up.weight", "hc_ffn_up.weight": "hc_ffn_up.weight", "ple_key.weight": "ple_key.weight",
         "ple_value.weight": "ple_value.weight"}
TOP = {"token_embd.weight": "token_embd.weight", "output.weight": "output.weight", "output_hc_norm.weight": "hc_out_norm.weight"}
TOP_Q8 = {"output_hc_down.weight": "hc_out_down.weight", "output_hc_up.weight": "hc_out_up.weight"}


class Src:
    """元の 1 本。行 = 最初の次元 k。形は [行][k] に直して見る"""

    def __init__(self, t):
        self.t, self.k = t, int(t.shape[0])
        self.n = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
        self.type = int(t.tensor_type)
        blk, size = gguf.GGML_QUANT_SIZES[t.tensor_type]
        self.rb = self.k // blk * size

    def raw(self, r0=0, r1=None):
        u = self.t.data.reshape(-1).view(np.uint8)
        return u[r0 * self.rb: (self.n if r1 is None else r1) * self.rb].reshape(-1, self.rb)

    def f32(self, r0=0, r1=None):
        return gguf.quants.dequantize(np.array(self.raw(r0, r1)), self.t.tensor_type).reshape(-1, self.k).astype(np.float32)


def shards(path):
    """分けてあるファイルの組を開く。n-gram の表だけの組（最後の 1 本・テンソル 1 個）は手元に無くてよい"""
    first = gguf.GGUFReader(path)
    kv = {f.name: f.contents() for f in first.fields.values()}
    if kv.get("split.no", 0) != 0:
        raise SystemExit(f"{path}: 分けてある物の 1 本目（00001-of-…）を渡す")
    rs = [first]
    for i in range(2, kv.get("split.count", 1) + 1):
        p = re.sub(r"-00001-of-", f"-{i:05d}-of-", path)
        if p != path and os.path.exists(p):
            rs.append(gguf.GGUFReader(p))
    have = sum(len(r.tensors) for r in rs)
    if have < kv.get("split.tensors.count", have) - 1:
        raise SystemExit(f"テンソルが足りない（{have} / {kv['split.tensors.count']}）。分けてあるファイルを同じ場所に全部置く")
    return kv, [t for r in rs for t in r.tensors]


def convert(a):
    kv, tensors = shards(a.src)
    if kv["general.architecture"] != "qwen4exp":
        raise SystemExit(f"arch が qwen4exp ではない: {kv['general.architecture']}")
    n_layer = kv[A + "block_count"] - kv.get(A + "nextn_predict_layers", 0)
    d, nk, nv = kv[A + "embedding_length"], kv[A + "ssm.group_count"], kv[A + "ssm.time_step_rank"]
    qkv = 2 * kv[A + "ssm.state_size"] * nk + kv[A + "ssm.inner_size"]
    rank = kv[A + "hyper_connection.low_rank"]
    src = {t.name: Src(t) for t in tensors}
    plan = []  # (名前, 型, 形 [n][k] か [k], 値を作る関数)
    used = set()

    def copy(dst, s, r0=0, r1=None):
        n = (s.n if r1 is None else r1) - r0
        plan.append((dst, s.type, [n, s.k] if len(s.t.shape) > 1 else [s.k], lambda: s.raw(r0, r1)))

    def q8(dst, parts, r0=0, r1=None):
        if len(parts) == 1 and parts[0].type == GGML_Q8_0:
            return copy(dst, parts[0], r0, r1)
        n = sum(p.n for p in parts) if r1 is None else r1 - r0
        plan.append((dst, GGML_Q8_0, [n, parts[0].k], lambda: quantize(np.concatenate([p.f32(r0, r1) for p in parts]), GGML_Q8_0, a.threads)))

    def f32(dst, s, r0=0, r1=None, shape=None):
        n = (s.n if r1 is None else r1) - r0
        plan.append((dst, GGML_F32, shape or [n, s.k], lambda: s.f32(r0, r1)))

    for name, s in src.items():
        used.add(name)
        if name in TOP:
            copy(TOP[name], s)
            continue
        if name in TOP_Q8:
            q8(TOP_Q8[name], [s])
            continue
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if m and int(m[1]) >= n_layer:
            continue  # MTP
        if not m:
            if "ngram" in name or name.startswith("ple"):
                continue
            raise SystemExit(f"知らないテンソル: {name}")
        b, p = f"blk.{m[1]}.", m[2]
        if p in COPY or p in NAMES:
            copy(b + NAMES.get(p, p), s)
        elif p in TO_Q8:
            q8(b + TO_Q8[p], [s])
        elif p == "attn_qkv_gate.weight":
            assert s.n == qkv + kv[A + "ssm.inner_size"], (name, s.n)
            copy(b + "attn_qkv.weight", s, 0, qkv)
            copy(b + "attn_gate.weight", s, qkv, s.n)
        elif p == "ssm_beta_alpha.weight":
            assert s.n == 2 * nv, (name, s.n)
            q8(b + "ssm_beta.weight", [s], 0, nv)
            q8(b + "ssm_alpha.weight", [s], nv, s.n)
        elif p in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            g = p.split("_")[1]
            assert s.n == rank + kv[A + "hyper_connection.count"], (name, s.n)
            q8(f"{b}hc_{g}_down.weight", [s], 0, rank)
            f32(f"{b}hc_{g}_inj.weight", s, rank, s.n)
        elif p == "indexer.q_proj.weight":
            q8(b + "idx_qk.weight", [s, src[b + "indexer.k_proj.weight"]])
        elif p == "indexer.k_proj.weight":
            pass
        elif p == "ple_conv1d.weight":
            kc = kv[A + "ple.conv_kernel"]
            assert s.k == kc, (name, s.t.shape)
            f32(b + "ple_conv.weight", s, shape=[s.n, kc])
        elif "ngram" in p or "ple_embd" in p:
            pass
        else:
            raise SystemExit(f"知らないテンソル: {name} {list(s.t.shape)}")

    names = [p[0] for p in plan]
    assert len(set(names)) == len(names), "同じ名前が 2 回"
    # 層の抜け: 同じ種類（GDN／注意）の層はどれも同じ名前を持つはず
    per = {}
    for n in names:
        if n.startswith("blk."):
            _, i, p = n.split(".", 2)
            per.setdefault(int(i), set()).add(p)
    if sorted(per) != list(range(n_layer)) or not {*TOP.values(), *TOP_Q8.values()} <= set(names):
        raise SystemExit("層か、上の段のテンソルが足りない")
    for i, v in per.items():
        same = next(u for u in per.values() if ("ssm_a" in u) == ("ssm_a" in v))
        if {p for p in v ^ same if not p.startswith("ple_")}:
            raise SystemExit(f"層 {i} のテンソルがほかの層と違う: {sorted(v ^ same)}")

    tmp = a.out + ".part"  # 途中で切れた物を a.out の名前で残さない
    w = gguf.GGUFWriter(tmp, "qwen4moe")
    w.add_name("Qwen4-35B-A3B")
    w.add_string("general.license", "apache-2.0")
    w.add_string("general.source.url", "https://huggingface.co/Qwen/Qwen4-35B-A3B")

    def put(key, v):
        if isinstance(v, (list, tuple)):
            w.add_array(key, [int(x) for x in v])
        elif isinstance(v, float):
            w.add_float32(key, v)
        else:
            w.add_uint32(key, int(v))

    put(B + "block_count", n_layer)
    for k in SAME:
        put(B + k, kv[A + k])
    for x, y in RENAME.items():
        put(B + y, kv[A + x])
    ratios = {int(c) for c in kv[A + "attention.compress_ratios"] if int(c) > 1}
    assert len(ratios) == 1, ratios
    put(B + "indexer.compress_ratio", ratios.pop())
    w.add_string(B + "ssm.output_gate", "sigmoid")
    put(B + "ple.embed_dim", kv[A + "embedding_length_per_layer_input"] * len(kv[A + "ple.head_offsets"]))
    put(B + "ple.conv_dilation", kv[A + "ple.ngram_size"])
    put(B + "ple.split_parts", a.ple_shards)
    il, = kv[A + "ple.layers"]
    off, voc = kv[A + "ple.head_offsets"], kv[A + "ple.head_vocab_sizes"]
    w.add_string(f"{B}ple.{il}.multipliers", ",".join(str(int(v)) for v in kv[A + "ple.layer_multipliers"]))
    w.add_string(f"{B}ple.{il}.head_offsets", ",".join(str(int(v)) for v in off))
    w.add_string(f"{B}ple.{il}.head_vocab_sizes", ",".join(str(int(v)) for v in voc))
    pad = 4 * a.ple_shards  # HF の表は shard ごとに 4 行の倍数
    w.add_uint64(f"{B}ple.{il}.table_rows", -(-(int(off[-1]) + int(voc[-1])) // pad) * pad)
    w.add_string(f"{B}ple.{il}.table_prefix", f"model.language_model.layers.{il}.ple.ple_embedding.ngram_embedding.shard_")
    for k in ("quantize.imatrix.file", "quantize.imatrix.dataset", "general.quantized_by"):
        if k in kv:
            w.add_string(k, kv[k])
    w.add_uint32("general.quantization_version", 2)
    if "general.file_type" in kv:
        w.add_uint32("general.file_type", int(kv["general.file_type"]))

    for name, qt, shp, _ in plan:
        if qt == GGML_F32:
            w.add_tensor_info(name, shp, np.dtype(np.float32), 4 * int(np.prod(shp)))
        else:
            rb = lib().ggml_row_size(qt, shp[-1])
            w.add_tensor_info(name, [*shp[:-1], rb], np.dtype(np.uint8), int(np.prod(shp[:-1])) * rb, raw_dtype=gguf.GGMLQuantizationType(qt))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for i, (name, qt, shp, fn) in enumerate(plan):
        x = np.ascontiguousarray(fn())
        rb = 4 * shp[-1] if qt == GGML_F32 else lib().ggml_row_size(qt, shp[-1])
        assert x.nbytes == int(np.prod(shp[:-1])) * rb, (name, x.nbytes, shp)
        w.write_tensor_data(x)
        if i % 100 == 0:
            print(f"{i + 1}/{len(plan)} {name} {shp}", flush=True)
    w.close()
    os.replace(tmp, a.out)
    print(f"終わり: {a.out} {os.path.getsize(a.out) / 2**30:.2f} GiB・テンソル {len(plan)}（元 {len(src)}）", flush=True)


def check(a):
    """同じ名前のテンソルの頭と尻の行を戻して、手本との差（相対の 2 ノルム）を見る。並びが違えば 1.4 ほどになる"""
    x, y = (gguf.GGUFReader(p) for p in (a.check, a.ref))
    X, Y = ({t.name: Src(t) for t in r.tensors} for r in (x, y))
    ok = X.keys() == Y.keys()
    print("無い:", sorted(Y.keys() - X.keys())[:20], "余り:", sorted(X.keys() - Y.keys())[:20])
    kx, ky = ({f.name: f.contents() for f in r.fields.values()} for r in (x, y))
    for k in ky:
        if k.startswith(B) and kx.get(k) != ky[k]:
            ok = False
            print("設定が違う:", k, kx.get(k), ky[k])
    worst = {}
    for n in X.keys() & Y.keys():
        s, t = X[n], Y[n]
        if (s.n, s.k) != (t.n, t.k):
            ok = False
            print("形が違う:", n, (s.n, s.k), (t.n, t.k))
            continue
        for r0 in sorted({0, max(0, s.n // 2 - 32), max(0, s.n - 64)}):
            p, q = s.f32(r0, min(s.n, r0 + 64)), t.f32(r0, min(s.n, r0 + 64))
            e = float(np.linalg.norm(p - q) / (np.linalg.norm(q) + 1e-30))
            key = re.sub(r"blk\.\d+\.", "", n) + " " + s.t.tensor_type.name
            worst[key] = max(worst.get(key, (0, "")), (e, f"{n}@{r0}"))
    for k, (e, n) in sorted(worst.items(), key=lambda v: -v[1][0]):
        print(f"{e:9.2e} {k:32s} {n}")
    print("名前・形・設定は同じ" if ok else "⛔ 違いあり")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--out")
    ap.add_argument("--check")
    ap.add_argument("--ref")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ple-shards", type=int, default=128, help="HF の n-gram の表の分割の数（split_ngram_parts）")
    a = ap.parse_args()
    if bool(a.check) != bool(a.ref) or bool(a.src) != bool(a.out) or not (a.check or a.src):
        ap.error("--src と --out、または --check と --ref を組で")
    if a.check:
        sys.exit(0 if check(a) else 1)
    convert(a)
