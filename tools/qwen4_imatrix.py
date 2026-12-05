#!/usr/bin/env python3
"""Qwen4-35B-A3B の imatrix（Q4_K・Q6_K で量子化する行列の入口の大事さ）を CPU（f32・transformers の部品）で集める。

  量子化の大事さに使うのは、入口 x の 2 乗の平均（llama.cpp の llama-imatrix と同じ考え: 行列ごと・専門家ごとに Σx² / 数）。
  集めるのは Q4_K・Q6_K で量子化する物だけ（Q8_0 は ggml が大事さを使わない）:
    層ごと・専門家ごとの gate/up の入口（2048）と down の入口（SiLU(gate)·up・512）、lm_head の入口（最後の混ぜの出口・2048）。
  文は --text を語に切って ctx 語ずつの塊にし、頭から --chunks 塊（塊の間は文脈を持ち越さない）。層ごとに重みを 1 回載せて全部の塊を通す
  （tools/ref_qwen4.py と同じ層ごとの回し方。n-gram の表は 128 枚の shard から要る行だけ）。transformers は qwen4_moe の入った版（5.27 以降）。
  文は tools/qwen4_calib_text.py で公開の git の木から作れる。

  CUDA_VISIBLE_DEVICES="" python3 tools/qwen4_imatrix.py \
      --src <HF の置き場> --tokenizer <tokenizer.json のある置き場> --text calib.txt --out imatrix.npz [--ctx 512] [--chunks 96] [--batch 8] [--threads 20] [--layers N]
  出力 npz: l{層}.gu_sum [256][2048]・l{層}.gu_cnt [256]・l{層}.dn_sum [256][512]・l{層}.dn_cnt [256]・lm_sum [2048]・lm_cnt・meta（JSON 文字列）
  使い方: tools/qwen4_convert.py --imatrix imatrix.npz（大事さ = sum / cnt。語が少ない専門家は層の平均）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from ref_qwen4 import ST, ShardEmb  # noqa: E402

STATS = {}
CUR = {"il": -1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json のある置き場（HF の tokenizer-compat/ など）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=96)
    ap.add_argument("--batch", type=int, default=8, help="1 回の forward に入れる塊の数（Attention の作業場の大きさ）")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--layers", type=int, default=0, help="先頭 N 層だけ（試し。0 = 全部）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from tokenizers import Tokenizer
    from transformers import AutoConfig
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = AutoConfig.from_pretrained(a.src).text_config
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"
    E, d, ff = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size

    # 専門家の forward を、入口の 2 乗を数えながら回す物に差し替える（式は transformers の eager と同じ）
    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        st = STATS.setdefault(CUR["il"], {"gu_sum": torch.zeros(E, d, dtype=torch.float64), "gu_cnt": torch.zeros(E, dtype=torch.int64),
                                          "dn_sum": torch.zeros(E, ff, dtype=torch.float64), "dn_cnt": torch.zeros(E, dtype=torch.int64)})
        final = torch.zeros_like(hidden_states)
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = e[0]
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            st["gu_sum"][e] += x.double().pow(2).sum(0)
            st["gu_cnt"][e] += x.shape[0]
            g, u = torch.nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
            h = self.act_fn(g) * u
            st["dn_sum"][e] += h.double().pow(2).sum(0)
            st["dn_cnt"][e] += h.shape[0]
            y = torch.nn.functional.linear(h, self.down_proj[e]) * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, y.to(final.dtype))
        return final

    M.Qwen4MoeTextExperts.forward = experts_forward

    tok = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))
    ids = tok.encode(open(a.text).read(), add_special_tokens=False).ids
    n = min(a.chunks, len(ids) // a.ctx)
    chunks = [ids[i * a.ctx:(i + 1) * a.ctx] for i in range(n)]
    print(f"文 {len(ids)} 語 → {n} 塊 × {a.ctx} 語 = {n * a.ctx} 語", flush=True)

    st = ST(a.src)
    pre = "model.language_model."
    n_layer = cfg.num_hidden_layers if a.layers == 0 else a.layers
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg)
    emb_w = st.get(pre + "embed_tokens.weight", dtype=None)

    def load_into(mod, prefix):
        sd = {k: st.get(prefix + k) for k in mod.state_dict() if not k.endswith("ngram_embedding.weight")}
        missing, unexpected = mod.load_state_dict(sd, strict=False, assign=True)
        missing = [m for m in missing if not m.endswith("ngram_embedding.weight")]
        assert not missing and not unexpected, (missing, unexpected)

    work = []
    for b0 in range(0, n, a.batch):
        x_ids = torch.tensor(chunks[b0:b0 + a.batch], dtype=torch.long)
        h = emb_w[x_ids].float()
        B, L = x_ids.shape
        pos = torch.arange(L).view(1, 1, -1).expand(3, B, -1)
        cos, sin = rot(h, pos)
        work.append(dict(x_ids=x_ids, pe=(cos.float(), sin.float()), mask=create_compression_mask(cfg, h, None, cache=None),
                         R=h.repeat(1, 1, cfg.hc_count)))
    t0 = time.time()
    for il in range(n_layer):
        CUR["il"] = il
        with torch.device("meta"):
            layer = M.Qwen4MoeTextDecoderLayer(cfg, il)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = ShardEmb(st, f"{pre}layers.{il}.ple.ple_embedding.ngram_embedding.shard_", cfg.split_ngram_parts)
        load_into(layer, f"{pre}layers.{il}.")
        layer = layer.float()
        for wk in work:
            wk["R"] = layer(wk["R"], position_embeddings=wk["pe"], attention_mask=wk["mask"], conv_mask=None, cache=None, ple_input_ids=wk["x_ids"])
        del layer
        s = STATS.get(il)
        used = int((s["gu_cnt"] > 0).sum()) if s else 0
        print(f"  層 {il} {time.time() - t0:.0f}s・語の来た専門家 {used}/{E}・最少 {int(s['gu_cnt'].min()) if s else 0} 語", flush=True)
    out = {}
    if n_layer == cfg.num_hidden_layers:
        with torch.device("meta"):
            mix = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        load_into(mix, pre + "hyper_connection_mixer.")
        mix = mix.float()
        lm_sum, lm_cnt = torch.zeros(d, dtype=torch.float64), 0
        for wk in work:
            xo = mix(wk["R"]).reshape(-1, d)
            lm_sum += xo.double().pow(2).sum(0)
            lm_cnt += xo.shape[0]
        out["lm_sum"], out["lm_cnt"] = lm_sum.numpy(), np.array(lm_cnt)
    for il, s in STATS.items():
        for k, v in s.items():
            out[f"l{il}.{k}"] = v.numpy()
    meta = {"text": os.path.abspath(a.text), "tokens": n * a.ctx, "chunks": n, "ctx": a.ctx, "layers": n_layer, "src": a.src,
            "how": "Σx² of the input of each Q4_K/Q6_K matrix (per expert for MoE), CPU f32 transformers qwen4_moe"}
    np.savez(a.out, meta=np.array(json.dumps(meta)), **out)
    print(f"終わり: {a.out}・{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
