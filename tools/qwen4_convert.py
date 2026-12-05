#!/usr/bin/env python3
"""Qwen4-35B-A3B（HF・bf16 の safetensors）→ Tachyon-v100 が読む GGUF（arch qwen4moe・文字だけ）。

  量子化は Qwen3.6-35B-A3B の Q4_K_M（ggml-org の GGUF）と同じ割り振り:
    専門家（gate・up・down）Q4_K / 埋め込み Q4_K / lm_head Q6_K / ほかの行列 Q8_0 / norm・小さい物 F32
  量子化は llama.cpp の libggml-base.so の ggml_quantize_chunk を ctypes で呼ぶ（llama-quantize と同じ式。--imatrix で Q4_K・Q6_K に大事さを渡す）。
  llama.cpp の置き場は環境変数 LLAMA_CPP_DIR（既定 ~/llama.cpp。gguf-py と build/bin/libggml-base.so を使う。GGML_BASE_LIB で .so を直に指せる）。
  n-gram 埋め込みの表（41GB・bf16）は GGUF に入れない: 実行時に HF の safetensors から直に引く（--ple-dir）。
  入れるのは表の形と hash の定数（文字列の metadata。int64 を丸めないため）。
  MTP（mtp.*）・視覚（model.visual.*）は入れない。

  変換（llama.cpp の Qwen3.5 系の変換と同じ。Tachyon の GDN・Attention のカーネルがこの並びを前提にしている）:
    A_log → ssm_a = −exp(A_log)、dt_bias → ssm_dt.bias、conv1d → [ch][4]
    (1+w) の RMSNorm（attn の q/k norm・hc_norm・PLE の norm・索引の q/k norm）は w+1 にして置く（linear_attn.norm はそのまま）
    GDN の V 頭を「k 頭ごとにまとめた並び」から「並べた並び」に（qkv の V 行・z の行・a/b の行・A・dt・conv の V 列・out_proj の列）
    experts.gate_up_proj [E][2F][d] → ffn_gate_exps（前半）・ffn_up_exps（後半）

  使い方（CPU だけ）:
    CUDA_VISIBLE_DEVICES="" python3 tools/qwen4_convert.py --src <HF の置き場> --out <x.gguf> [--threads 16] [--layers N] [--imatrix imatrix.npz]
    MTP: --mtp-out <x.gguf>（tools/qwen4_convert.py -h）
"""
import argparse
import ctypes
import json
import math
import mmap
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/llama.cpp"))
sys.path.insert(0, os.path.join(LLAMA_CPP_DIR, "gguf-py"))
import gguf  # noqa: E402

GGML_F32, GGML_Q8_0, GGML_Q4_K, GGML_Q6_K = 0, 8, 12, 14
QT = {GGML_Q8_0: gguf.GGMLQuantizationType.Q8_0, GGML_Q4_K: gguf.GGMLQuantizationType.Q4_K, GGML_Q6_K: gguf.GGMLQuantizationType.Q6_K}

LIB = None


def lib():
    global LIB
    if LIB is None:
        p = os.environ.get("GGML_BASE_LIB", os.path.join(LLAMA_CPP_DIR, "build/bin/libggml-base.so"))
        LIB = ctypes.CDLL(p)
        LIB.ggml_quantize_chunk.restype = ctypes.c_size_t
        LIB.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                            ctypes.c_void_p]
        LIB.ggml_row_size.restype = ctypes.c_size_t
        LIB.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    return LIB


class ST:
    """safetensors を mmap で読む（読み取り専用・写さない）"""

    def __init__(self, d):
        self.d = d
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.where = idx
        self.files = {}

    def _f(self, fn):
        if fn not in self.files:
            fh = open(os.path.join(self.d, fn), "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.files[fn] = (hdr, 8 + n, mm, fh)
        return self.files[fn]

    def info(self, name):
        hdr, base, mm, _ = self._f(self.where[name])
        return hdr[name]

    def raw(self, name):
        hdr, base, mm, _ = self._f(self.where[name])
        h = hdr[name]
        a, b = h["data_offsets"]
        return h, memoryview(mm)[base + a: base + b]

    def f32(self, name):
        h, mv = self.raw(name)
        if h["dtype"] == "BF16":
            u = np.frombuffer(mv, dtype=np.uint16)
            x = (u.astype(np.uint32) << 16).view(np.float32)
        elif h["dtype"] == "F32":
            x = np.frombuffer(mv, dtype=np.float32).copy()
        else:
            raise ValueError(f"{name}: {h['dtype']}")
        return x.reshape(h["shape"])

    def i64(self, name):
        h, mv = self.raw(name)
        assert h["dtype"] == "I64", (name, h["dtype"])
        return [int(v) for v in np.frombuffer(mv, dtype=np.int64)]


def quantize(x, qt, threads, qw=None):
    """f32 [n][k] → 量子化したバイト [n][row_bytes]（行ごとに分けて並べて量子化）。
    qw: 大事さ（imatrix）。None・[k]（全部の行に同じ）・[G][k]（行を G 組に等分＝専門家ごと）"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, k = x.shape
    L = lib()
    rb = L.ggml_row_size(qt, k)
    out = np.empty((n, rb), dtype=np.uint8)
    step = max(1, min(n, (n + threads * 4 - 1) // (threads * 4)))
    xp, op = x.ctypes.data, out.ctypes.data
    if qw is not None:
        qw = np.ascontiguousarray(qw, dtype=np.float32).reshape(-1, k)
        assert n % qw.shape[0] == 0, (n, qw.shape)
        per = n // qw.shape[0]
        step = max(1, min(step, per))
        while per % step:
            step -= 1

    def job(r0):
        nr = min(step, n - r0)
        w = None if qw is None else ctypes.c_void_p(qw[r0 // per].ctypes.data)
        got = L.ggml_quantize_chunk(qt, ctypes.c_void_p(xp), ctypes.c_void_p(op), r0 * k, nr, k, w)
        assert got == nr * rb, (got, nr, rb)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(job, range(0, n, step)))
    return out


class IMatrix:
    """tools/qwen4_imatrix.py の npz → 行列ごとの大事さ（Σx² / 数）。語が min 未満の専門家は、その層の全部の専門家の平均"""

    def __init__(self, path, min_count):
        self.z = np.load(path)
        self.meta = json.loads(str(self.z["meta"]))
        self.min = min_count
        self.n_fill = 0

    def _exp(self, il, kind):
        key = f"l{il}.{kind}_sum"
        if key not in self.z:
            return None
        s, c = self.z[key], self.z[f"l{il}.{kind}_cnt"].astype(np.float64)
        avg = s.sum(0) / max(c.sum(), 1)
        imp = np.where((c >= self.min)[:, None], s / np.maximum(c, 1)[:, None], avg[None, :])
        self.n_fill += int((c < self.min).sum())
        return imp.astype(np.float32)

    def get(self, name):
        if name == "output.weight":
            return (self.z["lm_sum"] / max(int(self.z["lm_cnt"]), 1)).astype(np.float32) if "lm_sum" in self.z else None
        parts = name.split(".")
        if parts[0] == "blk" and parts[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            return self._exp(int(parts[1]), "dn" if parts[2] == "ffn_down_exps" else "gu")
        return None


def reorder_v(t, dim, nk, nvk, hd):
    """V 頭を k 頭ごとにまとめた並び [nk][nvk][hd] → 並べた並び [nvk][nk][hd]（dim の軸で）"""
    sh = list(t.shape)
    if dim < 0:
        dim += len(sh)
    ns = sh[:dim] + [nk, nvk, hd] + sh[dim + 1:]
    t = t.reshape(ns)
    perm = list(range(len(ns)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(t.transpose(perm)).reshape(sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layers", type=int, default=0, help="先頭 N 層だけ（試し。0 = 全部）")
    ap.add_argument("--expert-type", default="Q4_K", choices=["Q4_K", "Q8_0"])
    ap.add_argument("--mtp-out", default=None, help="MTP（mtp.*）だけの GGUF をここに（専門家は Q8_0。本体の --out は作らない）")
    ap.add_argument("--imatrix", default=None, help="tools/qwen4_imatrix.py の npz（Q4_K の専門家・Q6_K の lm_head の量子化に大事さを使う）")
    ap.add_argument("--imatrix-min", type=int, default=32, help="この数より語の少ない専門家は層の平均の大事さで")
    a = ap.parse_args()
    if a.mtp_out:
        return convert_mtp(a)

    cfg = json.load(open(os.path.join(a.src, "config.json")))
    tc = cfg["text_config"]
    st = ST(a.src)
    pre = "model.language_model."
    n_layer = tc["num_hidden_layers"] if a.layers == 0 else a.layers
    d, hc = tc["hidden_size"], tc["hc_count"]
    nk, nv, hk, hv = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
    nvk = nv // nk
    ple_layers = [i - 1 for i in tc["ple_layer_ids"]]
    exp_qt = GGML_Q4_K if a.expert_type == "Q4_K" else GGML_Q8_0
    eos = tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]

    # (GGUF の名前, 作る関数, 型) を並べる。形は先に決めて header に書き、値は後で 1 本ずつ流す
    plan = []

    def add(name, fn, qt):
        plan.append((name, fn, qt))

    f32 = st.f32

    def plus1(n):
        return lambda: f32(n) + 1.0

    add("token_embd.weight", lambda: f32(pre + "embed_tokens.weight"), GGML_Q4_K)
    for il in range(n_layer):
        p = f"{pre}layers.{il}."
        b = f"blk.{il}."
        for kind in ("attn", "mlp"):
            q = f"{p}{kind}_hyper_connection."
            g = "attn" if kind == "attn" else "ffn"
            add(f"{b}hc_{g}_norm.weight", plus1(q + "hc_norm.weight"), GGML_F32)
            add(f"{b}hc_{g}_down.weight", (lambda q=q: f32(q + "input_mix_weight_down.weight")), GGML_Q8_0)
            add(f"{b}hc_{g}_up.weight", (lambda q=q: f32(q + "input_mix_weight_up.weight")), GGML_Q8_0)
            add(f"{b}hc_{g}_inj.weight", (lambda q=q: f32(q + "block_inject_weight.weight")), GGML_F32)
        if tc["layer_types"][il] == "linear_attention":
            la = p + "linear_attn."
            qd = hk * nk

            def qkv(la=la):
                w = f32(la + "in_proj_qkv.weight")
                v = reorder_v(w[2 * qd:], 0, nk, nvk, hv)
                return np.concatenate([w[:2 * qd], v], 0)

            def conv(la=la):
                w = f32(la + "conv1d.weight").reshape(-1, tc["linear_conv_kernel_dim"])
                v = reorder_v(w[2 * qd:], 0, nk, nvk, hv)
                return np.concatenate([w[:2 * qd], v], 0)

            add(b + "attn_qkv.weight", qkv, GGML_Q8_0)
            add(b + "attn_gate.weight", (lambda la=la: reorder_v(f32(la + "in_proj_z.weight"), 0, nk, nvk, hv)), GGML_Q8_0)
            add(b + "ssm_alpha.weight", (lambda la=la: reorder_v(f32(la + "in_proj_a.weight"), 0, nk, nvk, 1)), GGML_Q8_0)
            add(b + "ssm_beta.weight", (lambda la=la: reorder_v(f32(la + "in_proj_b.weight"), 0, nk, nvk, 1)), GGML_Q8_0)
            add(b + "ssm_out.weight", (lambda la=la: reorder_v(f32(la + "out_proj.weight"), 1, nk, nvk, hv)), GGML_Q8_0)
            add(b + "ssm_a", (lambda la=la: -np.exp(reorder_v(f32(la + "A_log").reshape(-1, 1), 0, nk, nvk, 1).reshape(-1))), GGML_F32)
            add(b + "ssm_dt.bias", (lambda la=la: reorder_v(f32(la + "dt_bias").reshape(-1, 1), 0, nk, nvk, 1).reshape(-1)), GGML_F32)
            add(b + "ssm_norm.weight", (lambda la=la: f32(la + "norm.weight")), GGML_F32)
            add(b + "ssm_conv1d.weight", conv, GGML_F32)
        else:
            sa = p + "self_attn."
            add(b + "attn_q.weight", (lambda sa=sa: f32(sa + "q_proj.weight")), GGML_Q8_0)
            add(b + "attn_k.weight", (lambda sa=sa: f32(sa + "k_proj.weight")), GGML_Q8_0)
            add(b + "attn_v.weight", (lambda sa=sa: f32(sa + "v_proj.weight")), GGML_Q8_0)
            add(b + "attn_output.weight", (lambda sa=sa: f32(sa + "o_proj.weight")), GGML_Q8_0)
            add(b + "attn_q_norm.weight", plus1(sa + "q_norm.weight"), GGML_F32)
            add(b + "attn_k_norm.weight", plus1(sa + "k_norm.weight"), GGML_F32)
            add(b + "idx_qk.weight", (lambda sa=sa: f32(sa + "indexer.index_qk_proj.weight")), GGML_Q8_0)
            add(b + "idx_q_norm.weight", plus1(sa + "indexer.q_layernorm.weight"), GGML_F32)
            add(b + "idx_k_norm.weight", plus1(sa + "indexer.k_layernorm.weight"), GGML_F32)
        m = p + "mlp."
        ff = tc["moe_intermediate_size"]
        add(b + "ffn_gate_inp.weight", (lambda m=m: f32(m + "gate.weight")), GGML_F32)
        add(b + "ffn_gate_inp_shexp.weight", (lambda m=m: f32(m + "shared_expert_gate.weight").reshape(-1)), GGML_F32)
        # 専門家を続けて並べた [E·F][d]（gate・up）・[E·d][F]（down）＝ llama.cpp の 3 次元の並びを 2 次元に見た物
        add(b + "ffn_gate_exps.weight", (lambda m=m: f32(m + "experts.gate_up_proj")[:, :ff, :].reshape(-1, d)), exp_qt)
        add(b + "ffn_up_exps.weight", (lambda m=m: f32(m + "experts.gate_up_proj")[:, ff:, :].reshape(-1, d)), exp_qt)
        add(b + "ffn_down_exps.weight", (lambda m=m: f32(m + "experts.down_proj").reshape(-1, ff)), exp_qt)
        add(b + "ffn_gate_shexp.weight", (lambda m=m: f32(m + "shared_expert.gate_proj.weight")), GGML_Q8_0)
        add(b + "ffn_up_shexp.weight", (lambda m=m: f32(m + "shared_expert.up_proj.weight")), GGML_Q8_0)
        add(b + "ffn_down_shexp.weight", (lambda m=m: f32(m + "shared_expert.down_proj.weight")), GGML_Q8_0)
        if il in ple_layers:
            pl = p + "ple."
            add(b + "ple_key.weight", (lambda pl=pl: f32(pl + "key_proj.weight")), GGML_Q8_0)
            add(b + "ple_value.weight", (lambda pl=pl: f32(pl + "value_proj.weight")), GGML_Q8_0)
            add(b + "ple_norm_key.weight", plus1(pl + "norm_key.weight"), GGML_F32)
            add(b + "ple_norm_query.weight", plus1(pl + "norm_query.weight"), GGML_F32)
            add(b + "ple_norm_conv.weight", plus1(pl + "norm_conv.weight"), GGML_F32)
            add(b + "ple_conv.weight", (lambda pl=pl: f32(pl + "conv1d.weight").reshape(-1, tc["ple_conv_kernel_size"])), GGML_F32)
    hm = pre + "hyper_connection_mixer."
    add("hc_out_norm.weight", plus1(hm + "hc_norm.weight"), GGML_F32)
    add("hc_out_down.weight", lambda: f32(hm + "input_mix_weight_down.weight"), GGML_Q8_0)
    add("hc_out_up.weight", lambda: f32(hm + "input_mix_weight_up.weight"), GGML_Q8_0)
    add("output.weight", lambda: f32("lm_head.weight"), GGML_Q6_K)

    # 形（値を作らずに safetensors の header から）
    def shape_of(name, fn):
        # 小さい物は作ってみる。大きい物は名前から決める
        return None

    im = IMatrix(a.imatrix, a.imatrix_min) if a.imatrix else None
    w = gguf.GGUFWriter(a.out, "qwen4moe")
    A = "qwen4moe."
    w.add_name("Qwen4-35B-A3B")
    w.add_string("general.license", "apache-2.0")
    w.add_string("general.source.url", "https://huggingface.co/Qwen/Qwen4-35B-A3B")
    w.add_uint32(A + "block_count", n_layer)
    w.add_uint32(A + "context_length", tc["max_position_embeddings"])
    w.add_uint32(A + "embedding_length", d)
    w.add_uint32(A + "attention.head_count", tc["num_attention_heads"])
    w.add_uint32(A + "attention.head_count_kv", tc["num_key_value_heads"])
    w.add_uint32(A + "attention.key_length", tc["head_dim"])
    w.add_uint32(A + "attention.value_length", tc["head_dim"])
    w.add_float32(A + "attention.layer_norm_rms_epsilon", tc["rms_norm_eps"])
    rp = tc["rope_parameters"]
    w.add_float32(A + "rope.freq_base", rp["rope_theta"])
    w.add_uint32(A + "rope.dimension_count", int(tc["head_dim"] * rp["partial_rotary_factor"]))
    w.add_array(A + "rope.dimension_sections", list(rp.get("mrope_section", [11, 11, 10])) + [0])
    w.add_uint32(A + "expert_count", tc["num_experts"])
    w.add_uint32(A + "expert_used_count", tc["num_experts_per_tok"])
    w.add_uint32(A + "expert_feed_forward_length", tc["moe_intermediate_size"])
    w.add_uint32(A + "expert_shared_feed_forward_length", tc["shared_expert_intermediate_size"])
    w.add_uint32(A + "ssm.conv_kernel", tc["linear_conv_kernel_dim"])
    w.add_uint32(A + "ssm.state_size", hk)
    w.add_uint32(A + "ssm.group_count", nk)
    w.add_uint32(A + "ssm.time_step_rank", nv)
    w.add_uint32(A + "ssm.inner_size", nv * hv)
    w.add_string(A + "ssm.output_gate", tc.get("output_gate_type") or tc["hidden_act"])
    w.add_uint32(A + "full_attention_interval", tc["full_attention_interval"])
    w.add_uint32(A + "hc.count", hc)
    w.add_uint32(A + "hc.lowrank", tc["hc_lowrank"])
    w.add_uint32(A + "indexer.head_count", tc["indexer_n_heads"])
    w.add_uint32(A + "indexer.key_length", tc["indexer_head_dim"])
    w.add_uint32(A + "indexer.budget", tc["indexer_budget"])
    w.add_uint32(A + "indexer.compress_ratio", tc["indexer_compress_ratio"])
    # PLE（層 0 始まり。表は GGUF の外）
    w.add_array(A + "ple.layers", ple_layers)
    w.add_uint32(A + "ple.ngram_size", tc["ngram_size"])
    w.add_uint32(A + "ple.heads_per_ngram", tc["heads_per_ngram"])
    w.add_uint32(A + "ple.embed_dim", tc["ple_embed_dim"])
    w.add_uint32(A + "ple.conv_kernel", tc["ple_conv_kernel_size"])
    w.add_uint32(A + "ple.conv_dilation", tc["ngram_size"])
    w.add_uint32(A + "ple.eos_token_id", eos)
    w.add_uint32(A + "ple.split_parts", tc["split_ngram_parts"])
    for il in ple_layers:
        e = f"{pre}layers.{il}.ple.ple_embedding."
        w.add_string(A + f"ple.{il}.multipliers", ",".join(map(str, st.i64(e + "layer_multipliers"))))
        w.add_string(A + f"ple.{il}.head_offsets", ",".join(map(str, st.i64(e + "ngram_heads_offsets"))))
        w.add_string(A + f"ple.{il}.head_vocab_sizes", ",".join(map(str, st.i64(e + "ngram_heads_vocab_sizes"))))
        rows = sum(st.info(e + f"ngram_embedding.shard_{i}.weight")["shape"][0] for i in range(tc["split_ngram_parts"]))
        w.add_uint64(A + f"ple.{il}.table_rows", rows)
        w.add_string(A + f"ple.{il}.table_prefix", e + "ngram_embedding.shard_")
    if im is not None:
        w.add_string("quantize.imatrix.file", os.path.basename(a.imatrix))
        w.add_string("quantize.imatrix.dataset", os.path.basename(im.meta.get("text", "")))
        w.add_uint32("quantize.imatrix.chunks_count", int(im.meta.get("chunks", 0)))
    w.add_uint32("general.quantization_version", 2)
    w.add_uint32("general.file_type", 15)

    # tensor の情報（形は safetensors の header から: 値を作る前に決める）
    def logical_shape(name, fn, qt):
        # 作らずに分かる物は header から。ここでは 1 回作って形だけ見る（小さい物）か、専門家などは計算する
        return None

    infos = []
    L = lib()
    t0 = time.time()
    # 形を決めるため、全部の関数を「形だけ」で呼べないので、safetensors の header の形から計算する
    for name, fn, qt in plan:
        infos.append((name, fn, qt))

    def hf_shape(name):
        return st.info(name)["shape"]

    def shape_for(name):
        # GGUF の名前 → [n][k]（2 次元）か [n]（1 次元）
        il = int(name.split(".")[1]) if name.startswith("blk.") else -1
        p = f"{pre}layers.{il}."
        s = name.split(".", 2)[-1] if il >= 0 else name
        ff = tc["moe_intermediate_size"]
        E = tc["num_experts"]
        tab = {
            "token_embd.weight": hf_shape(pre + "embed_tokens.weight"),
            "output.weight": hf_shape("lm_head.weight"),
            "hc_out_norm.weight": [hc * d],
            "hc_out_down.weight": hf_shape(pre + "hyper_connection_mixer.input_mix_weight_down.weight"),
            "hc_out_up.weight": hf_shape(pre + "hyper_connection_mixer.input_mix_weight_up.weight"),
        }
        if il < 0:
            return tab[name]
        if s.startswith("hc_"):
            kind = "attn" if s.startswith("hc_attn") else "mlp"
            q = f"{p}{kind}_hyper_connection."
            part = s.split("_")[2].split(".")[0]
            return {"norm": [hc * d], "down": hf_shape(q + "input_mix_weight_down.weight"), "up": hf_shape(q + "input_mix_weight_up.weight"),
                    "inj": hf_shape(q + "block_inject_weight.weight")}[part]
        la, sa, m, pl = p + "linear_attn.", p + "self_attn.", p + "mlp.", p + "ple."
        t2 = {
            "attn_qkv.weight": lambda: hf_shape(la + "in_proj_qkv.weight"),
            "attn_gate.weight": lambda: hf_shape(la + "in_proj_z.weight"),
            "ssm_alpha.weight": lambda: hf_shape(la + "in_proj_a.weight"),
            "ssm_beta.weight": lambda: hf_shape(la + "in_proj_b.weight"),
            "ssm_out.weight": lambda: hf_shape(la + "out_proj.weight"),
            "ssm_a": lambda: [nv],
            "ssm_dt.bias": lambda: [nv],
            "ssm_norm.weight": lambda: [hv],
            "ssm_conv1d.weight": lambda: [hf_shape(la + "conv1d.weight")[0], tc["linear_conv_kernel_dim"]],
            "attn_q.weight": lambda: hf_shape(sa + "q_proj.weight"),
            "attn_k.weight": lambda: hf_shape(sa + "k_proj.weight"),
            "attn_v.weight": lambda: hf_shape(sa + "v_proj.weight"),
            "attn_output.weight": lambda: hf_shape(sa + "o_proj.weight"),
            "attn_q_norm.weight": lambda: [tc["head_dim"]],
            "attn_k_norm.weight": lambda: [tc["head_dim"]],
            "idx_qk.weight": lambda: hf_shape(sa + "indexer.index_qk_proj.weight"),
            "idx_q_norm.weight": lambda: [tc["indexer_head_dim"]],
            "idx_k_norm.weight": lambda: [tc["indexer_head_dim"]],
            "ffn_gate_inp.weight": lambda: [E, d],
            "ffn_gate_inp_shexp.weight": lambda: [d],
            "ffn_gate_exps.weight": lambda: [E * ff, d],
            "ffn_up_exps.weight": lambda: [E * ff, d],
            "ffn_down_exps.weight": lambda: [E * d, ff],
            "ffn_gate_shexp.weight": lambda: hf_shape(m + "shared_expert.gate_proj.weight"),
            "ffn_up_shexp.weight": lambda: hf_shape(m + "shared_expert.up_proj.weight"),
            "ffn_down_shexp.weight": lambda: hf_shape(m + "shared_expert.down_proj.weight"),
            "ple_key.weight": lambda: hf_shape(pl + "key_proj.weight"),
            "ple_value.weight": lambda: hf_shape(pl + "value_proj.weight"),
            "ple_norm_key.weight": lambda: [hc * d],
            "ple_norm_query.weight": lambda: [hc * d],
            "ple_norm_conv.weight": lambda: [hc * d],
            "ple_conv.weight": lambda: [hc * d, tc["ple_conv_kernel_size"]],
        }
        return t2[s]()

    total = 0
    for name, fn, qt in infos:
        shp = shape_for(name)
        if qt == GGML_F32:
            nb = 4 * math.prod(shp)
            w.add_tensor_info(name, shp, np.dtype(np.float32), nb)
        else:
            n, k = shp
            rb = L.ggml_row_size(qt, k)
            w.add_tensor_info(name, [n, rb], np.dtype(np.uint8), n * rb, raw_dtype=QT[qt])
            nb = n * rb
        total += nb
    print(f"tensor {len(infos)} 個・{total / 2**30:.2f} GiB を書く", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    done = 0
    for i, (name, fn, qt) in enumerate(infos):
        x = fn()
        shp = shape_for(name)
        assert list(x.shape) == list(shp), (name, x.shape, shp)
        assert np.isfinite(x).all(), name
        if qt == GGML_F32:
            arr = np.ascontiguousarray(x, dtype=np.float32)
        else:
            qw = im.get(name) if (im is not None and qt in (GGML_Q4_K, GGML_Q6_K)) else None
            arr = quantize(x, qt, a.threads, qw)
        w.write_tensor_data(arr)
        done += arr.nbytes
        if i % 20 == 0 or arr.nbytes > 100 << 20:
            print(f"[{time.time() - t0:7.1f}s] {i + 1}/{len(infos)} {name} {list(shp)} → {done / 2**30:.2f} GiB", flush=True)
        del x, arr
    w.close()
    if im is not None:
        print(f"imatrix: {a.imatrix}（{im.meta.get('tokens')} 語）・層の平均で埋めた専門家 {im.n_fill}", flush=True)
    print(f"終わり: {a.out} {os.path.getsize(a.out) / 2**30:.2f} GiB {time.time() - t0:.0f} 秒", flush=True)


def convert_mtp(a):
    """MTP の 1 層（mtp.*）だけの GGUF。名前は本体と同じ形（blk.0.*）＋ mtp_fc_e・mtp_fc_h・mtp_norm_e・mtp_norm_h・hc_out_*（MTP の混ぜ）。
    専門家は Q8_0（ggml-org の Qwen3.6 の MTP の GGUF と同じ）。埋め込みと lm_head は本体の物を使う（入れない）"""
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    tc = cfg["text_config"]
    st = ST(a.src)
    d, hc, ff = tc["hidden_size"], tc["hc_count"], tc["moe_intermediate_size"]
    f32 = st.f32
    out = []  # (名前, 値 f32, 型)

    def add(name, x, qt):
        out.append((name, np.ascontiguousarray(x, dtype=np.float32), qt))

    add("mtp_fc_e.weight", f32("mtp.fc_embedding.weight"), GGML_Q8_0)
    add("mtp_fc_h.weight", f32("mtp.fc_hidden.weight"), GGML_Q8_0)
    add("mtp_norm_e.weight", f32("mtp.pre_fc_norm_embedding.weight") + 1.0, GGML_F32)
    add("mtp_norm_h.weight", f32("mtp.pre_fc_norm_hidden.weight") + 1.0, GGML_F32)
    p, b = "mtp.layers.0.", "blk.0."
    for kind, g in (("attn", "attn"), ("mlp", "ffn")):
        q = f"{p}{kind}_hyper_connection."
        add(f"{b}hc_{g}_norm.weight", f32(q + "hc_norm.weight") + 1.0, GGML_F32)
        add(f"{b}hc_{g}_down.weight", f32(q + "input_mix_weight_down.weight"), GGML_Q8_0)
        add(f"{b}hc_{g}_up.weight", f32(q + "input_mix_weight_up.weight"), GGML_Q8_0)
        add(f"{b}hc_{g}_inj.weight", f32(q + "block_inject_weight.weight"), GGML_F32)
    sa = p + "self_attn."
    for src, dst in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output"), ("indexer.index_qk_proj", "idx_qk")):
        add(f"{b}{dst}.weight", f32(f"{sa}{src}.weight"), GGML_Q8_0)
    for src, dst in (("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm"), ("indexer.q_layernorm", "idx_q_norm"), ("indexer.k_layernorm", "idx_k_norm")):
        add(f"{b}{dst}.weight", f32(f"{sa}{src}.weight") + 1.0, GGML_F32)
    m = p + "mlp."
    add(b + "ffn_gate_inp.weight", f32(m + "gate.weight"), GGML_F32)
    add(b + "ffn_gate_inp_shexp.weight", f32(m + "shared_expert_gate.weight").reshape(-1), GGML_F32)
    gu = f32(m + "experts.gate_up_proj")
    add(b + "ffn_gate_exps.weight", gu[:, :ff, :].reshape(-1, d), GGML_Q8_0)
    add(b + "ffn_up_exps.weight", gu[:, ff:, :].reshape(-1, d), GGML_Q8_0)
    del gu
    add(b + "ffn_down_exps.weight", f32(m + "experts.down_proj").reshape(-1, ff), GGML_Q8_0)
    for src, dst in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
        add(f"{b}{dst}.weight", f32(f"{m}shared_expert.{src}.weight"), GGML_Q8_0)
    hm = "mtp.hyper_connection_mixer."
    add("hc_out_norm.weight", f32(hm + "hc_norm.weight") + 1.0, GGML_F32)
    add("hc_out_down.weight", f32(hm + "input_mix_weight_down.weight"), GGML_Q8_0)
    add("hc_out_up.weight", f32(hm + "input_mix_weight_up.weight"), GGML_Q8_0)

    w = gguf.GGUFWriter(a.mtp_out, "qwen4moe")
    A = "qwen4moe."
    w.add_name("Qwen4-35B-A3B MTP")
    w.add_string("general.license", "apache-2.0")
    w.add_uint32(A + "block_count", 1)
    w.add_uint32(A + "mtp", 1)
    w.add_uint32(A + "embedding_length", d)
    w.add_uint32(A + "attention.head_count", tc["num_attention_heads"])
    w.add_uint32(A + "attention.head_count_kv", tc["num_key_value_heads"])
    w.add_uint32(A + "attention.key_length", tc["head_dim"])
    w.add_uint32(A + "attention.value_length", tc["head_dim"])
    w.add_float32(A + "attention.layer_norm_rms_epsilon", tc["rms_norm_eps"])
    rp = tc["rope_parameters"]
    w.add_float32(A + "rope.freq_base", tc["mtp"].get("rope_theta", rp["rope_theta"]))
    w.add_uint32(A + "rope.dimension_count", int(tc["head_dim"] * rp["partial_rotary_factor"]))
    w.add_array(A + "rope.dimension_sections", list(rp.get("mrope_section", [11, 11, 10])) + [0])
    w.add_uint32(A + "expert_count", tc["num_experts"])
    w.add_uint32(A + "expert_used_count", tc["num_experts_per_tok"])
    w.add_uint32(A + "expert_feed_forward_length", ff)
    w.add_uint32(A + "expert_shared_feed_forward_length", tc["shared_expert_intermediate_size"])
    w.add_uint32(A + "hc.count", hc)
    w.add_uint32(A + "hc.lowrank", tc["hc_lowrank"])
    w.add_uint32(A + "indexer.head_count", tc["indexer_n_heads"])
    w.add_uint32(A + "indexer.key_length", tc["indexer_head_dim"])
    w.add_uint32(A + "indexer.budget", tc["indexer_budget"])
    w.add_uint32(A + "indexer.compress_ratio", tc["indexer_compress_ratio"])
    t0 = time.time()
    for name, x, qt in out:
        if qt == GGML_F32:
            w.add_tensor(name, x)
        else:
            qb = quantize(x.reshape(x.shape[0], -1), qt, a.threads)
            w.add_tensor(name, qb, raw_shape=qb.shape, raw_dtype=QT[qt])
        print(f"[{time.time() - t0:6.1f}s] {name} {list(x.shape)}", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"終わり: {a.mtp_out} {os.path.getsize(a.mtp_out) / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
