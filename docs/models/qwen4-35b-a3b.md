# Qwen4-35B-A3B on Tachyon-v100

Run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE: 256 experts, top-8 + a shared expert, about 3B active parameters, Gated DeltaNet with a sigmoid output gate, Qwen Sparse Attention, hyper-connections with 4 residual streams, a 20B-parameter n-gram embedding at layer 2, and a 2B MTP head)
on a single NVIDIA V100 32 GB with [Tachyon-v100](https://github.com/blueqat/tachyon-v100).
This page contains **no model weights**; it tells you which files to use and what to expect.

## Weights

The GGUF files are converted by blueqat from the upstream bf16 safetensors and published on Hugging Face.
They use Tachyon's own tensor layout (architecture `qwen4moe`), so llama.cpp cannot load them; Tachyon in turn does not read llama.cpp's `qwen4exp` GGUF directly; `tools/qwen4_from_llamacpp.py` converts it (see [Low-bit files](#low-bit-files)).
The Q4_K and Q6_K tensors use an importance matrix collected with `tools/qwen4_imatrix.py`; the calibration text was 65,536 tokens from the public [blueqat-tutorials](https://github.com/blueqat/blueqat-tutorials) repository (Japanese and English quantum-computing tutorials and their code).

| File | Bytes | sha256 | Use |
|---|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M-imatrix-ja.gguf` | 20,818,538,880 | `15b92d6378a24bc90bc7f47519fc966318dcad2bcc971bf58df71460e32088ee` | main model (`--gguf`); experts and token embedding Q4_K, lm_head Q6_K, other matrices Q8_0, norms, hyper-connection weights and SSM parameters F32; no n-gram table, MTP or vision tower |
| `Qwen4-35B-A3B-MTP-Q8_0.gguf` | 914,134,976 | `baddf7938edf9e50e9e3189cd6adf849f7b19c20f4c258b060de0949a25a81cc` | MTP draft head (`--mtp-gguf`): one QSA + MoE layer with hyper-connections, Q8_0; uses the main model's embedding and lm_head |
| `Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,488,448 | `102e0f77a5cab41db84dd5fc9035957c3de5fad95a29a1f24ed44afa8202bbd5` | n-gram embedding table (`--ple-dir`): 160,003,584 rows × 128, Q8_0; read on the host through the page cache, never on the GPU |
| `draft_vocab_q38.txt` | 363,077 | — | reduced vocabulary for the MTP lm_head (`--draft-vocab`); same file as `data/draft_vocab_q38.txt` in this repository |

The tokenizer and chat template come from the upstream repository's `tokenizer-compat/` folder.
`--hf` is a directory with `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `vocab.json` and `merges.txt`; the commands below assemble it.
`--ple-dir` accepts either the table GGUF above or the upstream model directory (the bf16 table is spread over 11 of the 33 safetensors files, 42 GB).

```sh
huggingface-cli download blueqat/Qwen4-35B-A3B-Tachyon-V100 --local-dir weights/qwen4
huggingface-cli download Qwen/Qwen4-35B-A3B config.json generation_config.json tokenizer-compat/tokenizer.json \
  tokenizer-compat/tokenizer_config.json tokenizer-compat/chat_template.jinja tokenizer-compat/vocab.json tokenizer-compat/merges.txt \
  --local-dir weights/qwen4/upstream
mkdir -p weights/qwen4/hf
cp weights/qwen4/upstream/config.json weights/qwen4/upstream/generation_config.json weights/qwen4/upstream/tokenizer-compat/* weights/qwen4/hf/
```

## Serve

```sh
CUDA_VISIBLE_DEVICES=0 TACHYON_PLE_READ=pread target/release/tachyon serve --gguf weights/qwen4/Qwen4-35B-A3B-Q4_K_M-imatrix-ja.gguf --hf weights/qwen4/hf \
  --ple-dir weights/qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mtp-gguf weights/qwen4/Qwen4-35B-A3B-MTP-Q8_0.gguf --draft-vocab weights/qwen4/draft_vocab_q38.txt --mtp-k 3 --draft-min-p 0.3 \
  --keys keys.json --host 127.0.0.1 --port 8080 --ctx 98304 --max-seqs 4 --max-running 4 --thinking-default on
```

- `--ple-dir <path>`: the n-gram table, either the table GGUF or the upstream model directory. Required for Qwen4.
- `TACHYON_PLE_READ=pread`: read table rows with `pread` instead of `mmap` (the table then does not count toward process RSS); optional. `TACHYON_PLE_PREFETCH=0` turns off the startup prefetch.
- `--mtp-k 3 --draft-min-p 0.3`: MTP draft length and minimum draft probability. `--mtp-k` 3 to 5 with `--draft-min-p` 0.15 or 0.3 all gave the same speed within 2%; `--draft-min-p 0` was slower.
- `reasoning_effort`: Qwen4's template accepts `xhigh`, `high` (default), `low` and `off`; `medium` is treated as `high`. `off` = no thinking.
- `--kv8`: 8-bit KV cache (one f32 scale per 32 values; about 62% of the 16-bit size per token including the indexer).
- `--qsa-maxctx N`: the longest context the QSA indexer scratch is sized for (default: `--ctx`).
- `--ikr-ring N` / `--mtp-window N`: keep only the last raw indexer keys in a per-sequence ring and the MTP KV for the last 32,768 tokens; `--ikr-ring 0 --mtp-window 0` turns both off (outputs were bit-identical with and without on our tests). Together they lower GPU memory per token from 25.1 KiB to 20.6 KiB with the 16-bit KV cache.
- `TACHYON_MTP_TAIL` (default 32,768): how many tokens of the MTP window are saved with a prefix-cache entry; lower it to save memory (only the draft acceptance on a restored conversation changes, not the output).

`keys.json` holds the API keys (see [Quick start](../../README.md#quick-start)). The speed numbers below used larger KV and prefix-cache settings than this example (`--kv-tokens 131072 --host-cache-gib 24`).

## Converting the weights yourself

The published files were made with the tools below (CPU only). `tools/qwen4_imatrix.py` and `tools/ref_qwen4.py` import the `qwen4_moe` modules of transformers (5.27 or later);
`tools/qwen4_convert.py` and `tools/qwen4_ple_pack.py` use llama.cpp's `gguf-py` and `libggml-base.so` (set `LLAMA_CPP_DIR`, default `~/llama.cpp`).
`<upstream>` is a full download of `Qwen/Qwen4-35B-A3B` (bf16 safetensors).

```sh
# calibration text from a public git tree (Japanese-heavy files first); the published files used the first 65,536 tokens
git clone https://github.com/blueqat/blueqat-tutorials
python3 tools/qwen4_calib_text.py --repo blueqat-tutorials --ref origin/main --out calib.txt --ja-first
# importance matrix for the Q4_K / Q6_K tensors: 128 chunks x 512 tokens
CUDA_VISIBLE_DEVICES= python3 tools/qwen4_imatrix.py --src <upstream> --tokenizer <upstream>/tokenizer-compat \
  --text calib.txt --chunks 128 --ctx 512 --out imatrix.npz
# main model, then the MTP head
python3 tools/qwen4_convert.py --src <upstream> --imatrix imatrix.npz --out Qwen4-35B-A3B-Q4_K_M-imatrix-ja.gguf
python3 tools/qwen4_convert.py --src <upstream> --mtp-out Qwen4-35B-A3B-MTP-Q8_0.gguf
# n-gram table -> one Q8_0 GGUF (38.15 GiB bf16 -> 20.27 GiB), then compare sampled rows with the bf16 table
python3 tools/qwen4_ple_pack.py --src <upstream> --out Qwen4-35B-A3B-ngram-Q8_0.gguf --type q8_0
python3 tools/qwen4_ple_pack.py --check Qwen4-35B-A3B-ngram-Q8_0.gguf --src <upstream>
# CPU f32 reference: teacher-forced top-20 logprobs in the same JSON format as `tachyon generate --json`
# (--gguf replaces the quantized matrices with the dequantized GGUF values, to separate engine error from quantization error)
CUDA_VISIBLE_DEVICES= python3 tools/ref_qwen4.py --src <upstream> --cases golden.json --out ref.json [--gguf Qwen4-35B-A3B-Q4_K_M-imatrix-ja.gguf]
```

Run each tool with `-h` for all options.

## Low-bit files

`tools/qwen4_from_llamacpp.py` turns a public llama.cpp GGUF of Qwen4-35B-A3B into Tachyon's layout (CPU only, about one minute).
The experts, embedding, lm_head and attention matrices are copied byte for byte; only some small matrices are rewritten as Q8_0 or F32.
The n-gram table, the MTP head and the tokenizer files are the ones from [Weights](#weights).

```sh
huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --local-dir weights/qwen4-unsloth
python3 tools/qwen4_from_llamacpp.py --src weights/qwen4-unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --out weights/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS.gguf
```

The second part of the split file is the n-gram table and is not needed.

Measured with our own small auto-graded set (55 questions in Japanese: arithmetic, quantum computing, logic, instruction following; thinking off, 3 runs each).
It is a rough guide, not a standard benchmark:

| | UD-IQ1_S | UD-IQ2_XXS | Q4_K_M (published file) |
|---|---|---|---|
| Converted main file | 8.67 GiB | 10.65 GiB | 19.39 GiB |
| Correct answers | 122 / 165 | 133 / 165 | 151 / 165 |
| GPU memory of the process (32K-token KV cache, 4 sequences, MTP) | 13.8 GiB | 15.8 GiB | not measured with these settings |

The low-bit files save memory and lose accuracy, most visibly on multi-step calculation. Single-user decode speed is in the same range as Q4_K_M.

Changes from the upstream weights: conversion to GGUF, quantization, reordering of the Gated DeltaNet value heads, `(1 + w)` RMSNorm weights stored as `w + 1`, and the fused expert `gate_up_proj` split into gate and up.

## Verified on V100

Accuracy against the upstream weights run in transformers (fp16 on a V100), 11 prompts (Japanese, English, code), 607 teacher-forced positions:

| Setup | Top-1 agreement | Mean KL (top 100) |
|---|---|---|
| Published files (imatrix GGUF, Q8_0 n-gram table) | 95.2% | 0.039 |
| imatrix GGUF, upstream bf16 n-gram table | 94.2% | 0.034 |
| Earlier conversion without imatrix | 94.1% | 0.043 |

Engine alone vs a CPU f32 reference on the same dequantized weights (earlier conversion, 768 positions): 97.3% top-1 agreement, mean KL 0.010.

The MTP verify path agreed with one-token greedy decoding at 459 of 460 positions; the one difference was a near tie (top two logits 0.08 apart).

Speed (1 user, temperature 0, 400 output tokens, thinking off; server `--ctx 98304 --max-seqs 4 --max-running 4 --kv-tokens 131072 --host-cache-gib 24`, `TACHYON_PLE_READ=pread`):

| | No MTP | MTP k=3, `--draft-min-p 0.3` |
|---|---|---|
| Japanese prose (tok/s) | 114.5 | 140.7 |
| Japanese chat (tok/s) | 114.6 | 124.1 |
| Code (tok/s) | 114.7 | 171.5 |
| Time to first token, 1K / 8K prompt | 0.31 s / 2.12 s | 0.33 s / 2.25 s |
| GPU memory (device total) | 26.7 GB | 28.2 GB |

MTP acceptance per draft position (chain): 0.71, 0.35, 0.26, 0.12, so deeper drafts do not pay off for this model.

Needle test (passphrase hidden at 10%, 50% and 90% depth of a long Japanese text, no thinking, temperature 0), published files:

| Context | Result |
|---|---|
| 32K, 128K, 256K tokens | 3/3 at each length (prefill 103 s at 256K) |

Earlier conversion: 3/3 at 512K (16-bit KV, prefill 274 s), 1/1 at 896K with `--kv8` (prefill about 12 min). 1,048,576 tokens do not fit on one 32 GB V100 yet.

Memory:

- GPU: weights 19.39 GiB; 26.7 GB total without MTP, 28.2 GB with MTP under the speed-test settings.
- Host RSS 23.8 GiB after 179K prompt tokens with `--host-cache-gib 24` and `pread`; nearly all of it is the RAM prefix cache.
- The Q8_0 n-gram table (20.27 GiB) is in the page cache and shared by processes.
- Peak RSS during loading 43 GiB (the main GGUF is memory-mapped while copied to the GPU).

## Limitations

- The GGUF layout is Tachyon-specific; llama.cpp cannot load these files, and Tachyon does not read llama.cpp's `qwen4exp` GGUF.
- Long context was checked by needle tests only (256K tokens with the published files, 896K with the earlier conversion).
- Prefill of very long prompts is slow (about 4.6 minutes for 512K tokens).
- On the same engine, Qwen4 is slower than Qwen3.6 (first token of long prompts, MTP on code).
- Japanese answers sometimes contain English words or Simplified Chinese characters mid-sentence; this also happens with the upstream fp16 weights and is somewhat more frequent after quantization.
- The vision tower is not supported for Qwen4 in this release.

## License

- Tachyon-v100 and the small files here (`draft_vocab_q38.txt`, examples): Apache-2.0, Copyright 2026 blueqat Inc.
- Qwen4-35B-A3B: Apache-2.0, by the Qwen team, Copyright 2026 Alibaba Cloud (see the [LICENSE](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE) of the upstream repository). The GGUF files on [blueqat/Qwen4-35B-A3B-Tachyon-V100](https://huggingface.co/blueqat/Qwen4-35B-A3B-Tachyon-V100) are modified versions (conversion, quantization, reordering of GDN value heads, `(1 + w)` RMSNorm weights stored as `w + 1`, fused `gate_up` split) under the same license.
- This is not an official Qwen release.
