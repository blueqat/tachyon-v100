#!/usr/bin/env python3
"""Qwen4-35B-A3B の手本（CPU・f32）: transformers の qwen4_moe の部品（層・ゲートつき残差・RoPE・QSA の索引）を
そのまま使い、重みは HF の safetensors（bf16）を mmap して層ごとに f32 にして載せる（全部を一度に載せると 100G を越えるため）。

  1 回の forward（キャッシュなし）で文全体を通す。QSA の索引（2,051 語より長い文で効く）も transformers の式のまま。
  n-gram 埋め込みの表（41GB）は 128 枚の shard から要る行だけ引く（nn.Embedding の代わり）。

  使い方（CPU だけ・transformers 5.27 以降（qwen4_moe の入った版）の python）:
    CUDA_VISIBLE_DEVICES="" python3 tools/ref_qwen4.py \
        --src <HF の置き場> --cases <golden の形の JSON（prompt と gen）> --out ref.json [--top 20] [--only 0,2] [--dump d.npz] [--threads 20]
    出力は tachyon generate --json と同じ形（schema m1-golden/1・mode forced）。位置 P−1 … P+G−2 の上位 top 語の logprob
    --gguf <Tachyon の GGUF>: 量子化した行列（Q4_K・Q6_K・Q8_0）を GGUF から戻した値に差し替える（エンジンの誤差だけを量子化の誤差と分けて見る）。
      変換（tools/qwen4_convert.py）の並べ替えを逆にして HF の名前に戻す。norm などの F32 は HF の値のまま（変換は +1 しただけ）
"""
import argparse
import json
import math
import mmap
import os
import struct
import time

import torch
import torch.nn.functional as F
from torch import nn


class ST:
    def __init__(self, d):
        self.d = d
        self.where = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def _f(self, fn):
        if fn not in self.files:
            fh = open(os.path.join(self.d, fn), "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.files[fn] = (hdr, 8 + n, mm, fh)
        return self.files[fn]

    def has(self, name):
        return name in self.where

    def get(self, name, dtype=torch.float32):
        hdr, base, mm, _ = self._f(self.where[name])
        h = hdr[name]
        a, b = h["data_offsets"]
        dt = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[h["dtype"]]
        t = torch.frombuffer(memoryview(mm)[base + a: base + b], dtype=dt).reshape(h["shape"])
        if dt == torch.int64 or dtype is None:
            return t
        return t.to(dtype)


class GG:
    """Tachyon の GGUF（qwen4moe）から量子化した行列を f32 に戻し、HF の名前・並びで返す"""

    def __init__(self, path, tc):
        import sys
        sys.path.insert(0, os.path.join(os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/llama.cpp")), "gguf-py"))
        import gguf
        import numpy as np
        self.np, self.gguf = np, gguf
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        self.tc = tc
        self.nk, nv = tc.linear_num_key_heads, tc.linear_num_value_heads
        self.nvk, self.hk, self.hv = nv // self.nk, tc.linear_key_head_dim, tc.linear_value_head_dim

    def deq(self, name):
        t = self.t[name]
        x = self.gguf.quants.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(self.np.ascontiguousarray(x, dtype=self.np.float32))

    def unv(self, x, dim, hd):
        # tools/qwen4_convert.py の reorder_v の逆（[nvk][nk][hd] → [nk][nvk][hd]）
        sh = list(x.shape)
        dim = dim % len(sh)
        ns = sh[:dim] + [self.nvk, self.nk, hd] + sh[dim + 1:]
        x = x.reshape(ns)
        perm = list(range(len(ns)))
        perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
        return x.permute(perm).contiguous().reshape(sh)

    def get(self, hf):
        """HF の名前 → 戻した f32（GGUF で量子化していない物は None）"""
        import re
        tc = self.tc
        if hf == "model.language_model.embed_tokens.weight":
            return self.deq("token_embd.weight")
        if hf == "lm_head.weight":
            return self.deq("output.weight")
        if hf.startswith("model.language_model.hyper_connection_mixer."):
            k = hf.rsplit(".", 2)[-2]
            return {"input_mix_weight_down": lambda: self.deq("hc_out_down.weight"),
                    "input_mix_weight_up": lambda: self.deq("hc_out_up.weight")}.get(k, lambda: None)()
        m = re.match(r"model\.language_model\.layers\.(\d+)\.(.*)$", hf)
        if not m:
            return None
        b, rest = f"blk.{m.group(1)}.", m.group(2)
        qd = self.hk * self.nk
        F = tc.moe_intermediate_size
        E = tc.num_experts
        d = tc.hidden_size
        for kind, g in (("attn_hyper_connection.", "attn"), ("mlp_hyper_connection.", "ffn")):
            if rest == kind + "input_mix_weight_down.weight":
                return self.deq(f"{b}hc_{g}_down.weight")
            if rest == kind + "input_mix_weight_up.weight":
                return self.deq(f"{b}hc_{g}_up.weight")
        if rest == "linear_attn.in_proj_qkv.weight":
            w = self.deq(b + "attn_qkv.weight")
            return torch.cat([w[:2 * qd], self.unv(w[2 * qd:], 0, self.hv)], 0)
        if rest == "linear_attn.in_proj_z.weight":
            return self.unv(self.deq(b + "attn_gate.weight"), 0, self.hv)
        if rest == "linear_attn.in_proj_a.weight":
            return self.unv(self.deq(b + "ssm_alpha.weight"), 0, 1)
        if rest == "linear_attn.in_proj_b.weight":
            return self.unv(self.deq(b + "ssm_beta.weight"), 0, 1)
        if rest == "linear_attn.out_proj.weight":
            return self.unv(self.deq(b + "ssm_out.weight"), 1, self.hv)
        simple = {"self_attn.q_proj.weight": "attn_q", "self_attn.k_proj.weight": "attn_k", "self_attn.v_proj.weight": "attn_v",
                  "self_attn.o_proj.weight": "attn_output", "self_attn.indexer.index_qk_proj.weight": "idx_qk",
                  "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp", "mlp.shared_expert.up_proj.weight": "ffn_up_shexp",
                  "mlp.shared_expert.down_proj.weight": "ffn_down_shexp", "ple.key_proj.weight": "ple_key", "ple.value_proj.weight": "ple_value"}
        if rest in simple:
            return self.deq(b + simple[rest] + ".weight")
        if rest == "mlp.experts.gate_up_proj":
            g = self.deq(b + "ffn_gate_exps.weight").reshape(E, F, d)
            u = self.deq(b + "ffn_up_exps.weight").reshape(E, F, d)
            return torch.cat([g, u], 1)
        if rest == "mlp.experts.down_proj":
            return self.deq(b + "ffn_down_exps.weight").reshape(E, d, F)
        return None


class ShardEmb(nn.Module):
    """ngram_embedding（[160M][128]）の代わり: 128 枚の shard（行で分けた bf16）から要る行だけ f32 で"""

    def __init__(self, st, prefix, parts):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)  # 置き場の確かめ（.weight.device）用
        self.sh = [st.get(f"{prefix}{i}.weight", dtype=None) for i in range(parts)]
        self.rows = self.sh[0].shape[0]
        assert all(s.shape[0] == self.rows for s in self.sh[:-1])

    def forward(self, ids):
        flat = ids.reshape(-1)
        out = torch.empty(flat.numel(), self.sh[0].shape[1], dtype=torch.float32)
        for j, r in enumerate(flat.tolist()):
            out[j] = self.sh[r // self.rows][r % self.rows].float()
        return out.reshape(*ids.shape, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--only", default=None)
    ap.add_argument("--dump", default=None, help="層ごとの R（4 本の残差）と最後の x を npz に（1 つ目の文だけ）")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--layers", type=int, default=0, help="先頭 N 層だけ（--dump の確かめ用。0 = 全部）")
    ap.add_argument("--no-gen", action="store_true", help="答えの語を足さず、文の最後の位置だけ")
    ap.add_argument("--gguf", default=None, help="量子化した行列を Tachyon の GGUF から戻した値に（エンジンの誤差だけを見る）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)

    from transformers import AutoConfig
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = AutoConfig.from_pretrained(a.src).text_config
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"
    st = ST(a.src)
    pre = "model.language_model."
    n_layer = cfg.num_hidden_layers if a.layers == 0 else a.layers

    cases = json.load(open(a.cases))
    cases = cases.get("prompts", cases) if isinstance(cases, dict) else cases
    keep = None if a.only is None else [int(x) for x in a.only.split(",")]

    rot = M.Qwen4MoeTextRotaryEmbedding(cfg)
    gg = GG(a.gguf, cfg) if a.gguf else None
    emb_w = st.get(pre + "embed_tokens.weight", dtype=None) if gg is None else gg.get(pre + "embed_tokens.weight")
    lm_w = st.get("lm_head.weight", dtype=None) if gg is None else gg.get("lm_head.weight")

    def load_into(mod, prefix):
        sd = {}
        for k, v in mod.state_dict().items():
            if k.endswith("ngram_embedding.weight"):
                continue
            w = gg.get(prefix + k) if gg is not None else None
            if w is not None:
                assert list(w.shape) == list(v.shape), (prefix + k, w.shape, v.shape)
            sd[k] = st.get(prefix + k) if w is None else w
        missing, unexpected = mod.load_state_dict(sd, strict=False, assign=True)
        missing = [m for m in missing if not m.endswith("ngram_embedding.weight")]
        assert not missing and not unexpected, (missing, unexpected)

    # 層ごとに 1 回だけ重みを載せ、全部の文を通す（--gguf の戻しが重いので）
    work = []
    for ci, c in enumerate(cases):
        if keep is not None and ci not in keep:
            continue
        prompt = c.get("prompt") or c["ids"]
        gen = [] if a.no_gen else (c.get("gen") or c.get("fed") or [])
        ids = prompt + gen[:-1] if gen else prompt
        x_ids = torch.tensor([ids], dtype=torch.long)
        h = emb_w[x_ids].float()
        pos = torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = rot(h, pos)
        work.append(dict(ci=ci, c=c, prompt=prompt, gen=gen, ids=ids, x_ids=x_ids, pe=(cos.float(), sin.float()),
                         mask=create_compression_mask(cfg, h, None, cache=None), R=h.repeat(1, 1, cfg.hc_count)))
    t0 = time.time()
    dump = {} if a.dump else None
    for il in range(n_layer):
        with torch.device("meta"):
            layer = M.Qwen4MoeTextDecoderLayer(cfg, il)
        if layer.ple is not None:
            pfx = f"{pre}layers.{il}.ple.ple_embedding.ngram_embedding.shard_"
            layer.ple.ple_embedding.ngram_embedding = ShardEmb(st, pfx, cfg.split_ngram_parts)
        load_into(layer, f"{pre}layers.{il}.")
        layer = layer.float()
        for wk in work:
            wk["R"] = layer(wk["R"], position_embeddings=wk["pe"], attention_mask=wk["mask"], conv_mask=None, cache=None, ple_input_ids=wk["x_ids"])
        if dump is not None:
            dump[f"R{il}"] = work[0]["R"][0].numpy().copy()
        del layer
        print(f"  層 {il} {time.time() - t0:.0f}s", flush=True)
    import numpy as np
    if n_layer < cfg.num_hidden_layers:
        if dump is not None:
            np.savez(a.dump, ids=np.array(work[0]["ids"]), **dump)
        return
    with torch.device("meta"):
        mix = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    load_into(mix, pre + "hyper_connection_mixer.")
    mix = mix.float()
    lmf = lm_w.float()
    out = []
    for wi, wk in enumerate(work):
        xo = mix(wk["R"])[0]
        P, L, gen = len(wk["prompt"]), len(wk["ids"]), wk["gen"]
        rows = list(range(P - 1, L)) if gen else [P - 1]
        lg = xo[rows] @ lmf.T
        lp = torch.log_softmax(lg.double(), -1)
        tv, ti = lp.topk(a.top, dim=-1)
        tops = [[[int(i), float(v)] for i, v in zip(ti[r], tv[r])] for r in range(len(rows))]
        if dump is not None and wi == 0:
            np.savez(a.dump, ids=np.array(wk["ids"]), x_out=xo.numpy(), logits_last=lg[-1].float().numpy(), **dump)
        c = wk["c"]
        out.append({"name": c.get("name", f"p{wk['ci']}"), "prompt": wk["prompt"], "fed": gen, "gen": [t[0][0] for t in tops], "top": tops})
        print(f"[{wk['ci']}] {c.get('name')} 文 {P} 語＋答え {len(gen)} 語・1 位 {[t[0][0] for t in tops[:8]]}", flush=True)
    src = "ref_qwen4.py（transformers qwen4_moe・CPU f32・" + ("重みは GGUF から戻した値" if a.gguf else "重み bf16") + "）"
    json.dump({"schema": "m1-golden/1", "mode": "forced", "source": src, "prompts": out}, open(a.out, "w"))


if __name__ == "__main__":
    main()
