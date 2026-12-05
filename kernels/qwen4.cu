// Qwen4（arch qwen4moe）だけが使う小さなカーネル: hyper-connections（ゲートつき残差・残差 4 本）と PLE（n-gram 埋め込み）。
// 式は notes/qwen4.md・transformers の modeling_qwen4_moe.py（Qwen4MoeTextGatedResidual・Qwen4MoeTextPLELayer）。
//   R [T][G][D] f32（G = 4 本・D = 2048）。norm の重みは変換で (1 + w) にしてある（そのまま掛ける）
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include "g3.cuh"

namespace {

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// ブロックの和（blockDim = 256）
__device__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    if (threadIdx.x < 32) {
        r = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffff, r, o);
        if (threadIdx.x == 0) sh[0] = r;
    }
    __syncthreads();
    r = sh[0];
    __syncthreads();
    return r;
}

// 群ごとの RMSNorm: 行 (t, g) = x[t·ldx + g·D ..] の D 個 → y[t·ldy + g·D ..] = x·rsqrt(mean x² + eps)·w[g·D ..]（y16 があれば f16 も）
__global__ void gnorm_kernel(const float* __restrict__ x, int64_t ldx, const float* __restrict__ w, int G, int D, float eps, float* __restrict__ y,
                             int64_t ldy, __half* __restrict__ y16) {
    __shared__ float sh[32];
    const int t = blockIdx.x / G, g = blockIdx.x % G;
    const float* xr = x + t * ldx + int64_t(g) * D;
    float ss = 0.f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) ss += xr[j] * xr[j];
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / D + eps);
    float* yr = y + t * ldy + int64_t(g) * D;
    const float* wr = w + int64_t(g) * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        const float v = xr[j] * r * wr[j];
        yr[j] = v;
        if (y16) y16[t * ldy + int64_t(g) * D + j] = __float2half(v);
    }
}

// x = silu(x·s)（in place）。y16 があれば f16 にも
__global__ void silu_scale_kernel(float* __restrict__ x, int64_t n, float s, __half* __restrict__ y16) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const float v = silu(x[i] * s);
    x[i] = v;
    if (y16) y16[i] = __float2half(v);
}

// ゲートつき残差の「混ぜ」: grid (T, ceil(D/256))。
//   x[t][j] = (1/G) Σ_s σ(m[t][s][j]) · n[t][s][j]   （xa・x16 に）
//   inj[t][s] = 2 σ( injraw[t][s] / G )           （injraw = W_inj·n。null なら書かない）
__global__ void hc_mix_kernel(const float* __restrict__ n, const float* __restrict__ m, const float* __restrict__ injraw, int G, int D,
                              float* __restrict__ x, int64_t ldx, __half* __restrict__ x16, float* __restrict__ inj) {
    const int t = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    const float ig = 1.f / G;
    if (j < D) {
        const float* nt = n + int64_t(t) * G * D;
        const float* mt = m + int64_t(t) * G * D;
        float acc = 0.f;
        for (int s = 0; s < G; ++s) acc += sigm(mt[s * D + j]) * nt[s * D + j];
        acc *= ig;
        x[t * ldx + j] = acc;
        if (x16) x16[t * ldx + j] = __float2half(acc);
    }
    if (injraw && blockIdx.y == 0 && threadIdx.x < G) inj[t * G + threadIdx.x] = 2.f * sigm(injraw[t * G + threadIdx.x] * ig);
}

// R[t][s][j] += o[t][j] · inj[t][s]
__global__ void hc_post_kernel(float* __restrict__ R, const float* __restrict__ o, int64_t ldo, const float* __restrict__ inj, int G, int D,
                               int64_t total) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / (int64_t(G) * D);
    const int r = int(i % (int64_t(G) * D));
    const int s = r / D, j = r % D;
    R[i] += o[t * ldo + j] * inj[t * G + s];
}

// R[t][s][j] = h[t][j]（埋め込みを 4 本に写す）
__global__ void repeat_kernel(const float* __restrict__ h, int64_t ldh, int G, int D, int64_t total, float* __restrict__ R) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / (int64_t(G) * D);
    const int j = int(i % D);
    R[i] = h[t * ldh + j];
}

// PLE のゲート: 1 ブロック = 1 語。g_s = Σ_j kn[s][j]·qn[s][j] / √D → sign·√max(|g|, 1e-6) → gv[s][j] = σ(g_s)·v[j]
// gv は kn と同じ置き場でもよい（行 t の kn を読み終えてから同じ行に書く）
__global__ void ple_gate_kernel(const float* kn, const float* __restrict__ qn, const float* __restrict__ v, int G, int D, float* gv) {
    __shared__ float sh[32];
    __shared__ float gs[8];
    const int t = blockIdx.x;
    const float* k = kn + int64_t(t) * G * D;
    const float* q = qn + int64_t(t) * G * D;
    for (int s = 0; s < G; ++s) {
        float a = 0.f;
        for (int j = threadIdx.x; j < D; j += blockDim.x) a += k[s * D + j] * q[s * D + j];
        a = block_sum(a, sh);
        if (threadIdx.x == 0) {
            float g = a / sqrtf(float(D));
            const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            g = g > 0.f ? mag : (g < 0.f ? -mag : 0.f);
            gs[s] = sigm(g);
        }
    }
    __syncthreads();
    const float* vt = v + int64_t(t) * D;
    float* o = gv + int64_t(t) * G * D;
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) o[i] = gs[i / D] * vt[i % D];
}

// PLE の深さ方向の因果畳み込み（幅 K・間 dil）＋ silu を足して R に: R[t][c] += gv[t][c] + silu(Σ_k w[c][k]·xn[t − (K−1−k)·dil][c])。
// xn の負の位置は状態 st[c][S]（S = (K−1)·dil・古い順）から。1 糸 = 1 チャンネル、語は頭から順に。終わりに st を新しい最後の S 語に
__global__ void ple_conv_kernel(const float* __restrict__ gv, const float* __restrict__ xn, const float* __restrict__ w, float* __restrict__ st,
                                int C, int K, int dil, int T, float* __restrict__ R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int S = (K - 1) * dil;
    float* sc = st + int64_t(c) * S;
    float wk[8];
    for (int k = 0; k < K; ++k) wk[k] = w[int64_t(c) * K + k];
    for (int t = 0; t < T; ++t) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            const int tt = t - (K - 1 - k) * dil;
            const float xv = tt >= 0 ? xn[int64_t(tt) * C + c] : sc[S + tt];
            acc += wk[k] * xv;
        }
        R[int64_t(t) * C + c] += gv[int64_t(t) * C + c] + silu(acc);
    }
    // 状態: 古い S 語 ＋ 新しい T 語の最後の S 語
    float tmp[32];
    for (int i = 0; i < S; ++i) {
        const int src = T - S + i;  // 新しい列の中の位置（負なら前の状態）
        tmp[i] = src >= 0 ? xn[int64_t(src) * C + c] : sc[S + src];
    }
    for (int i = 0; i < S; ++i) sc[i] = tmp[i];
}

// MTP: 行 b の本体の隠れ（番地の表 hp[b]。null なら 0）を out [b][w] へ
__global__ void mtp_gather_kernel(const unsigned long long* __restrict__ hp, int w, float* __restrict__ out) {
    const float* src = reinterpret_cast<const float*>(hp[blockIdx.x]);
    float* dst = out + int64_t(blockIdx.x) * w;
    for (int i = threadIdx.x; i < w; i += blockDim.x) dst[i] = src ? src[i] : 0.f;
}

// MTP: R[b][s][j] = H[b][s][j] + e[b][j]（前のブロックの出口 e を 4 本に重み 1 で足す）
__global__ void mtp_addrep_kernel(const float* __restrict__ H, const float* __restrict__ e, int G, int D, int64_t total, float* __restrict__ R) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    const int64_t b = i / (int64_t(G) * D);
    R[i] = H[i] + e[b * D + i % D];
}

// 何列かを 1 語ずつ（デコード）: 行 b は列 slots[b] の 1 語。状態は st + slots[b]·st_len（[C][S]）
__global__ void ple_conv_b_kernel(const float* __restrict__ gv, const float* __restrict__ xn, const float* __restrict__ w, float* __restrict__ st,
                                  int64_t st_len, const int* __restrict__ slots, int C, int K, int dil, float* __restrict__ R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;
    const int S = (K - 1) * dil;
    float* sc = st + slots[b] * st_len + int64_t(c) * S;
    const float x = xn[int64_t(b) * C + c];
    float acc = w[int64_t(c) * K + K - 1] * x;
    for (int k = 0; k < K - 1; ++k) acc += w[int64_t(c) * K + k] * sc[S - (K - 1 - k) * dil];
    R[int64_t(b) * C + c] += gv[int64_t(b) * C + c] + silu(acc);
    for (int i = 0; i < S - 1; ++i) sc[i] = sc[i + 1];
    sc[S - 1] = x;
}

// 確かめ（nb 列 × tq 語）: 列 b の行 b·tq.. を状態 st + slots[b]·st_len から順に。状態は書き換えない（受け取った分は ple_commit で）
__global__ void ple_conv_v_kernel(const float* __restrict__ gv, const float* __restrict__ xn, const float* __restrict__ w, const float* __restrict__ st,
                                  int64_t st_len, const int* __restrict__ slots, int C, int K, int dil, int tq, float* __restrict__ R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;
    const int S = (K - 1) * dil;
    const float* sc = st + slots[b] * st_len + int64_t(c) * S;
    float wk[8];
    for (int k = 0; k < K; ++k) wk[k] = w[int64_t(c) * K + k];
    const int64_t r0 = int64_t(b) * tq;
    for (int t = 0; t < tq; ++t) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            const int tt = t - (K - 1 - k) * dil;
            acc += wk[k] * (tt >= 0 ? xn[(r0 + tt) * C + c] : sc[S + tt]);
        }
        R[(r0 + t) * C + c] += gv[(r0 + t) * C + c] + silu(acc);
    }
}

// 確定: 列 b の状態を、元の状態＋控え（xn の行 b·tq..）の前 keep[b] 語の、最後の S 語に
__global__ void ple_commit_kernel(const float* __restrict__ hist, float* __restrict__ st, int64_t st_len, const int* __restrict__ slots,
                                  const int* __restrict__ keep, int C, int S, int tq) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;
    float* sc = st + slots[b] * st_len + int64_t(c) * S;
    const int n = keep[b];
    float tmp[32];
    for (int i = 0; i < S; ++i) {
        const int src = n - S + i;
        tmp[i] = src >= 0 ? hist[(int64_t(b) * tq + src) * C + c] : sc[S + src];
    }
    for (int i = 0; i < S; ++i) sc[i] = tmp[i];
}

// MoE の仕事を専門家ごとにまとめる（GPU の上で・グラフに取れる）: 行 a = 語·kk + 枠 の専門家 ids[a] → 専門家の順に並べた行。
// 仕事 j = (専門家 je[j]・行の頭 jr0[j]・数 jcnt[j])、使わない仕事は数 0。xidx[行] = 語、rowmap[a] = 行。1 ブロック・数える所は 1 糸（R ≤ 256）
__global__ void moe_jobs_kernel(const int* __restrict__ ids, int R, int kk, int ne, int* __restrict__ je, int* __restrict__ jr0, int* __restrict__ jcnt,
                                int* __restrict__ xidx, int* __restrict__ rowmap) {
    __shared__ int cnt[1024];
    __shared__ int st[1024];
    for (int e = threadIdx.x; e < ne; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int a = 0; a < R; ++a) cnt[ids[a]]++;
        int row = 0, j = 0;
        for (int e = 0; e < ne; ++e) {
            st[e] = row;
            if (cnt[e] > 0) {
                je[j] = e, jr0[j] = row, jcnt[j] = cnt[e];
                ++j;
            }
            row += cnt[e];
        }
        for (; j < R; ++j) je[j] = 0, jr0[j] = 0, jcnt[j] = 0;
        for (int a = 0; a < R; ++a) {
            const int r = st[ids[a]]++;
            xidx[r] = a / kk;
            rowmap[a] = r;
        }
    }
}

// ---------------------------------------------------------------- デコード（B 本・1 語ずつ）の融かした道
// 前の後半（R += o ⊗ inj。o が null なら無し）→ 群ごとの RMSNorm → hn（f32）と down の x の下ごしらえ（k = G·D）。
// hd・injraw を 0 に（down・inj の GEMV は足し込みの道）。grid = B·G、block = D/8（1 糸 8 要素）
__global__ void postpre_kernel(float* __restrict__ R, const float* __restrict__ o, int64_t ldo, const float* __restrict__ inj,
                               const float* __restrict__ w, int G, int D, float eps, float* __restrict__ hn, __half* __restrict__ xhl,
                               float2* __restrict__ xsi, float* __restrict__ hd, int lr, float* __restrict__ injraw) {
    __shared__ float sh[32];
    const int b = blockIdx.x / G, g = blockIdx.x % G;
    const int K = G * D, e0 = g * D + threadIdx.x * 8;
    float* rr = R + int64_t(b) * K + e0;
    float v[8];
    const float iv = o ? inj[b * G + g] : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = rr[i];
        if (o) {
            x += o[b * ldo + threadIdx.x * 8 + i] * iv;
            rr[i] = x;
        }
        v[i] = x;
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / D + eps);
    float* hr = hn + int64_t(b) * K + e0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = v[i] * r * w[e0 + i];
        hr[i] = v[i];
    }
    if (xhl) {
        __half* hi = xhl + int64_t(b) * 2 * K + e0;
        g3::prep8(v, hi, hi + K, xsi + int64_t(b) * (K / 32) + e0 / 32, true, (threadIdx.x & 3) == 0);
    }
    if (g == 0) {
        for (int i = threadIdx.x; i < lr; i += blockDim.x) hd[b * lr + i] = 0.f;
        if (injraw && threadIdx.x < G) injraw[b * G + threadIdx.x] = 0.f;
    }
}

// postpre の x の下ごしらえなしの道（デコード）: 1 ブロック = 1 本（D 要素）、D/4 スレッド × 4 要素（前は D/8 × 8）
__global__ void postpre4_kernel(float* __restrict__ R, const float* __restrict__ o, int64_t ldo, const float* __restrict__ inj,
                                const float* __restrict__ w, int G, int D, float eps, float* __restrict__ hn, float* __restrict__ hd, int lr,
                                float* __restrict__ injraw) {
    __shared__ float sh[32];
    const int b = blockIdx.x / G, g = blockIdx.x % G;
    const int K = G * D, e0 = g * D + threadIdx.x * 4;
    float4* rr = reinterpret_cast<float4*>(R + int64_t(b) * K + e0);
    float4 v = *rr;
    if (o) {
        const float iv = inj[b * G + g];
        const float4 ov = *reinterpret_cast<const float4*>(o + b * ldo + threadIdx.x * 4);
        v.x += ov.x * iv, v.y += ov.y * iv, v.z += ov.z * iv, v.w += ov.w * iv;
        *rr = v;
    }
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / D + eps);
    const float4 wv = *reinterpret_cast<const float4*>(w + e0);
    *reinterpret_cast<float4*>(hn + int64_t(b) * K + e0) = make_float4(v.x * r * wv.x, v.y * r * wv.y, v.z * r * wv.z, v.w * r * wv.w);
    if (g == 0) {
        for (int i = threadIdx.x; i < lr; i += blockDim.x) hd[b * lr + i] = 0.f;
        if (injraw && threadIdx.x < G) injraw[b * G + threadIdx.x] = 0.f;
    }
}

// silu(hd·s) → up の x の下ごしらえ（k = lr）。grid = B、block = lr/8
__global__ void pre2_kernel(const float* __restrict__ hd, int lr, float sc, __half* __restrict__ xhl, float2* __restrict__ xsi) {
    const int b = blockIdx.x, e0 = threadIdx.x * 8;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = silu(hd[b * lr + e0 + i] * sc);
    __half* hi = xhl + int64_t(b) * 2 * lr + e0;
    g3::prep8(v, hi, hi + lr, xsi + int64_t(b) * (lr / 32) + e0 / 32, true, (threadIdx.x & 3) == 0);
}

// 混ぜ: x = mean_s σ(m_s)·n_s → xa（f32）と x の下ごしらえ（k = D）。h（ブロックの出口）を 0 に。inj = 2σ(injraw/G)。grid = B、block = D/8
__global__ void mix_xp_kernel(const float* __restrict__ n, const float* __restrict__ m, const float* __restrict__ injraw, int G, int D,
                              float* __restrict__ x, __half* __restrict__ xhl, float2* __restrict__ xsi, float* __restrict__ h, float* __restrict__ inj) {
    const int b = blockIdx.x, e0 = threadIdx.x * 8;
    const float* nt = n + int64_t(b) * G * D;
    const float* mt = m + int64_t(b) * G * D;
    const float ig = 1.f / G;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = 0.f;
        for (int s = 0; s < G; ++s) acc += sigm(mt[s * D + e0 + i]) * nt[s * D + e0 + i];
        v[i] = acc * ig;
        x[int64_t(b) * D + e0 + i] = v[i];
        if (h) h[int64_t(b) * D + e0 + i] = 0.f;
    }
    __half* hi = xhl + int64_t(b) * 2 * D + e0;
    g3::prep8(v, hi, hi + D, xsi + int64_t(b) * (D / 32) + e0 / 32, true, (threadIdx.x & 3) == 0);
    if (injraw && threadIdx.x < G) inj[b * G + threadIdx.x] = 2.f * sigm(injraw[b * G + threadIdx.x] * ig);
}

// ---------------------------------------------------------------- Q8_0 を分けた並び（Q8S）の細い GEMV
// W [n][k] は qs [n][k] int8（16 バイト揃え）と、続けて d [n][k/32] f16（かたまり 32 要素ごとの倍率）。x は f32 [B][k]
__device__ __forceinline__ float q8s_dot32(const int8_t* __restrict__ q, const float* __restrict__ x) {
    const int4 a = *reinterpret_cast<const int4*>(q), c = *reinterpret_cast<const int4*>(q + 16);
    const int w[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x) + i);
        const int v = w[i];
        acc += float(int8_t(v & 0xff)) * xv.x + float(int8_t((v >> 8) & 0xff)) * xv.y + float(int8_t((v >> 16) & 0xff)) * xv.z +
               float(int8_t(v >> 24)) * xv.w;
    }
    return acc;
}

__device__ __forceinline__ float q8s_dot32s(const int8_t* __restrict__ q, const float* x) {
    const int4 a = *reinterpret_cast<const int4*>(q), c = *reinterpret_cast<const int4*>(q + 16);
    const int w[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 xv = *reinterpret_cast<const float4*>(x + 4 * i);
        const int v = w[i];
        acc += float(int8_t(v & 0xff)) * xv.x + float(int8_t((v >> 8) & 0xff)) * xv.y + float(int8_t((v >> 16) & 0xff)) * xv.z + float(int8_t(v >> 24)) * xv.w;
    }
    return acc;
}

// 1 warp = 1 行（k ≥ 1024）。lane がかたまりを順に受け持つ。行 r < n1 は W1、その先は W2
template <int BM>
__global__ void q8s_row_kernel(const int8_t* __restrict__ q1, const __half* __restrict__ d1, int n1, const int8_t* __restrict__ q2,
                               const __half* __restrict__ d2, int n2, int k, const float* __restrict__ x, int B, int oact, float os,
                               float* __restrict__ y1, float* __restrict__ y2) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n1 + n2) return;
    const int kb = k / 32;
    const bool first = r < n1;
    const int rr = first ? r : r - n1;
    float acc[BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) acc[b] = 0.f;
    if (!first && !d2) {
        const float* wr = reinterpret_cast<const float*>(q2) + int64_t(rr) * k;
        for (int i = lane * 4; i < k; i += 128) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + i));
#pragma unroll
            for (int b = 0; b < BM; ++b)
                if (b < B) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(x + int64_t(b) * k + i));
                    acc[b] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
        }
#pragma unroll
        for (int b = 0; b < BM; ++b) {
            if (b >= B) break;
            float v = acc[b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y2[int64_t(b) * n2 + rr] = v;
        }
        return;
    }
    const int8_t* qr = (first ? q1 : q2) + int64_t(rr) * k;
    const __half* dr = (first ? d1 : d2) + int64_t(rr) * kb;
    for (int j = lane; j < kb; j += 32) {
        const float dj = __half2float(dr[j]);
#pragma unroll
        for (int b = 0; b < BM; ++b)
            if (b < B) acc[b] += dj * q8s_dot32(qr + j * 32, x + int64_t(b) * k + j * 32);
    }
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b >= B) break;
        float v = acc[b];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
            if (first) y1[int64_t(b) * n1 + rr] = oact ? silu(v * os) : v;
            else y2[int64_t(b) * n2 + rr] = v;
        }
    }
}

// B = 1・k ≤ 8192: x を共有メモリに置く（x の読みが重みの 4 倍になるため）。1 warp = 1 行
__global__ void __launch_bounds__(256) q8s_row1_kernel(const int8_t* __restrict__ q1, const __half* __restrict__ d1, int n1, const int8_t* __restrict__ q2,
                                                     const __half* __restrict__ d2, int n2, int k, const float* __restrict__ x, int oact, float os,
                                                     float* __restrict__ y1, float* __restrict__ y2) {
    __shared__ __align__(16) float xs[8192];
    for (int i = threadIdx.x * 4; i < k; i += blockDim.x * 4) *reinterpret_cast<float4*>(xs + i) = __ldg(reinterpret_cast<const float4*>(x + i));
    __syncthreads();
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n1 + n2) return;
    const int kb = k / 32;
    const bool first = r < n1;
    const int rr = first ? r : r - n1;
    if (!first && !d2) {
        // W2 が f32 [n2][k]（ゲートつき残差の inj。Q8_0 にすると足す重みの誤差が層ごとに 1e-3 ほど出る）
        const float* wr = reinterpret_cast<const float*>(q2) + int64_t(rr) * k;
        float acc = 0.f;
        for (int i = lane * 4; i < k; i += 128) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + i));
            const float4 xv = *reinterpret_cast<const float4*>(xs + i);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) y2[rr] = acc;
        return;
    }
    const int8_t* qr = (first ? q1 : q2) + int64_t(rr) * k;
    const __half* dr = (first ? d1 : d2) + int64_t(rr) * kb;
    float acc = 0.f;
    for (int j = lane; j < kb; j += 32) {
        const int4 a = *reinterpret_cast<const int4*>(qr + j * 32), c = *reinterpret_cast<const int4*>(qr + j * 32 + 16);
        const int w[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        const float* xj = xs + j * 32;
        float s0 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 xv = *reinterpret_cast<const float4*>(xj + 4 * i);
            const int v = w[i];
            s0 += float(int8_t(v & 0xff)) * xv.x + float(int8_t((v >> 8) & 0xff)) * xv.y + float(int8_t((v >> 16) & 0xff)) * xv.z +
                  float(int8_t(v >> 24)) * xv.w;
        }
        acc += __half2float(dr[j]) * s0;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) {
        if (first) y1[rr] = oact ? silu(acc * os) : acc;
        else y2[rr] = acc;
    }
}

// k を 1024 ずつの切れに分けた細い GEMV（B ≤ 8）: grid (k/1024, ceil(n/8))、1 warp = 1 行 × 1 切れ（lane = かたまり 1 つ）。
// x の切れは共有メモリ（33 個おきに 1 つ空けて bank のぶつかりを無くす）。部分和を part [切れ][B][n1+n2] に（down_fin で足す）
template <int BM>
__global__ void __launch_bounds__(256) q8s_part_kernel(const int8_t* __restrict__ q1, const __half* __restrict__ d1, int n1, const float* __restrict__ w2, int n2,
                                                     int k, const float* __restrict__ x, int B, float* __restrict__ part) {
    __shared__ float xs[BM][1024 + 32];
    const int ch = blockIdx.x, k0 = ch * 1024;
    const int r = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int n = n1 + n2;
    // 重み（Q8S の行）を先に読み始める（x を共有メモリに写す間に届くように）
    int4 a = make_int4(0, 0, 0, 0), c = make_int4(0, 0, 0, 0);
    float dj = 0.f;
    const int kb = k / 32, j = ch * 32 + lane;
    if (r < n1) {
        const int8_t* qr = q1 + int64_t(r) * k + j * 32;
        a = *reinterpret_cast<const int4*>(qr), c = *reinterpret_cast<const int4*>(qr + 16);
        dj = __half2float(d1[int64_t(r) * kb + j]);
    }
    for (int i = threadIdx.x; i < BM * 1024; i += blockDim.x) {
        const int b = i / 1024, e = i % 1024;
        xs[b][e + e / 32] = b < B ? x[int64_t(b) * k + k0 + e] : 0.f;
    }
    __syncthreads();
    if (r >= n) return;
    float acc[BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) acc[b] = 0.f;
    if (r < n1) {
        const int wv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = wv[i];
            const float w0 = float(int8_t(v & 0xff)), w1 = float(int8_t((v >> 8) & 0xff)), w2v = float(int8_t((v >> 16) & 0xff)), w3 = float(int8_t(v >> 24));
            const int e = lane * 33 + 4 * i;
#pragma unroll
            for (int b = 0; b < BM; ++b) acc[b] += w0 * xs[b][e] + w1 * xs[b][e + 1] + w2v * xs[b][e + 2] + w3 * xs[b][e + 3];
        }
#pragma unroll
        for (int b = 0; b < BM; ++b) acc[b] *= dj;
    } else {
        const float* wr = w2 + int64_t(r - n1) * k + k0 + lane * 32;
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + i));
            const int e = lane * 33 + i;
#pragma unroll
            for (int b = 0; b < BM; ++b) acc[b] += wv.x * xs[b][e] + wv.y * xs[b][e + 1] + wv.z * xs[b][e + 2] + wv.w * xs[b][e + 3];
        }
    }
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        float v = acc[b];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && b < B) part[(int64_t(ch) * B + b) * n + r] = v;
    }
}

// 部分和を足す: y1[b][r] = act(Σ_ch part)（r < n1）、y2[b][r − n1] = Σ_ch part
__global__ void q8s_fin_kernel(const float* __restrict__ part, int nch, int B, int n1, int n2, int oact, float os, float* __restrict__ y1,
                               float* __restrict__ y2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = n1 + n2;
    if (i >= B * n) return;
    const int b = i / n, r = i % n;
    float v = 0.f;
    for (int c = 0; c < nch; ++c) v += part[(int64_t(c) * B + b) * n + r];
    if (r < n1) y1[int64_t(b) * n1 + r] = oact ? silu(v * os) : v;
    else y2[int64_t(b) * n2 + r - n1] = v;
}

// k が小さい（256）: 1 warp = 32/kb 行（lane の組 kb 個で 1 行）
template <int BM>
__global__ void __launch_bounds__(256) q8s_small_kernel(const int8_t* __restrict__ q, const __half* __restrict__ dd, int n, int k, const float* __restrict__ xg, int B,
                                                      float* __restrict__ y) {
    // x は 32 要素ごとに 4 つ空けて置く（lane の組の 8 本が別の bank を読む）
    __shared__ __align__(16) float x[BM * (256 + 32)];
    const int kp = k + k / 8;
    for (int i = threadIdx.x; i < B * k; i += blockDim.x) {
        const int b = i / k, e = i % k;
        x[b * kp + e + (e / 32) * 4] = xg[i];
    }
    __syncthreads();
    const int kb = k / 32, rpw = 32 / kb;
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * rpw + lane / kb;
    const int j = lane % kb;
    float acc[BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) acc[b] = 0.f;
    if (r < n) {
        const int8_t* qr = q + int64_t(r) * k + j * 32;
        const int4 a = *reinterpret_cast<const int4*>(qr), c = *reinterpret_cast<const int4*>(qr + 16);
        const float dj = __half2float(dd[int64_t(r) * kb + j]);
        const int wv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float w[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = wv[i];
            w[4 * i] = float(int8_t(v & 0xff)), w[4 * i + 1] = float(int8_t((v >> 8) & 0xff));
            w[4 * i + 2] = float(int8_t((v >> 16) & 0xff)), w[4 * i + 3] = float(int8_t(v >> 24));
        }
        const float* xj = x + j * 36;
#pragma unroll
        for (int b = 0; b < BM; ++b) {
            if (b >= B) break;
            float s0 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 xv = *reinterpret_cast<const float4*>(xj + b * kp + 4 * i);
                s0 += w[4 * i] * xv.x + w[4 * i + 1] * xv.y + w[4 * i + 2] * xv.z + w[4 * i + 3] * xv.w;
            }
            acc[b] = s0 * dj;
        }
    }
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b >= B) break;
        float v = acc[b];
        for (int o = kb / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (j == 0 && r < n) y[int64_t(b) * n + r] = v;
    }
}

// injraw[t][s] = W_inj[s]·n[t]（f32。プレフィルの道）。1 ブロック = 16 語（W_inj を 16 語で使い回す）。G ≤ 4
constexpr int INJ_T = 16;
__global__ void __launch_bounds__(256) inj_dot_kernel(const float* __restrict__ n, const float* __restrict__ winj, int G, int D, int T,
                                                      float* __restrict__ injraw) {
    __shared__ float red[8][INJ_T * 4];
    const int t0 = blockIdx.x * INJ_T;
    const int K = G * D;
    float acc[INJ_T][4];
#pragma unroll
    for (int i = 0; i < INJ_T; ++i)
#pragma unroll
        for (int s = 0; s < 4; ++s) acc[i][s] = 0.f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float w[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) w[s] = s < G ? __ldg(winj + int64_t(s) * K + j) : 0.f;
#pragma unroll
        for (int i = 0; i < INJ_T; ++i) {
            const int t = t0 + i;
            const float x = t < T ? __ldg(n + int64_t(t) * K + j) : 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) acc[i][s] += w[s] * x;
        }
    }
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < INJ_T; ++i)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = acc[i][s];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) red[wp][i * 4 + s] = v;
        }
    __syncthreads();
    if (threadIdx.x < INJ_T * 4) {
        const int i = threadIdx.x / 4, s = threadIdx.x % 4;
        float v = 0.f;
        for (int w = 0; w < 8; ++w) v += red[w][threadIdx.x];
        if (t0 + i < T && s < G) injraw[(t0 + i) * G + s] = v;
    }
}

// プレフィルのゲートつき残差の前半を 1 本に（12-04）: 前のブロックの後半 R += o ⊗ inj（o が null でなければ）・群ごとの RMSNorm（hn・h16）・
// injraw = W_inj·hn（winj が null でなければ）。前は hc_post・gnorm・inj_dot の 3 本で [T][G·D] の f32 を 5 回読み書きしていた。
// 1 ブロック = 1 語・G·D/8 スレッド（1 スレッド 8 要素。D は 256 の倍数＝1 warp は 1 本の中）。
// （4 語を 1 ブロックにして W_inj をレジスタで使い回す形も試したが、レジスタが溢れて 1.8 倍遅かった）
__global__ void __launch_bounds__(1024) postnorm_kernel(float* __restrict__ R, const float* __restrict__ o, int64_t ldo, const float* inj,
                                                        const float* __restrict__ w, int G, int D, float eps, float* __restrict__ hn,
                                                        __half* __restrict__ h16, const float* __restrict__ winj, float* __restrict__ injraw,
                                                        float* injn) {
    __shared__ float red[32][4];
    __shared__ float rs[4];
    const int t = blockIdx.x, K = G * D;
    const int e0 = threadIdx.x * 8, sidx = e0 / D;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, wps = D / 256;
    float4* rr = reinterpret_cast<float4*>(R + int64_t(t) * K + e0);
    float4 a0 = rr[0], a1 = rr[1];
    if (o) {
        const float iv = inj[t * G + sidx];
        const float4* orow = reinterpret_cast<const float4*>(o + int64_t(t) * ldo + (e0 - sidx * D));
        const float4 o0 = orow[0], o1 = orow[1];
        a0.x += o0.x * iv, a0.y += o0.y * iv, a0.z += o0.z * iv, a0.w += o0.w * iv;
        a1.x += o1.x * iv, a1.y += o1.y * iv, a1.z += o1.z * iv, a1.w += o1.w * iv;
        rr[0] = a0, rr[1] = a1;
    }
    const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
    for (int of = 16; of > 0; of >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, of);
    if (lane == 0) red[wp][0] = ss;
    __syncthreads();
    if (threadIdx.x < G) {
        float a = 0.f;
        for (int k = 0; k < wps; ++k) a += red[threadIdx.x * wps + k][0];
        rs[threadIdx.x] = rsqrtf(a / D + eps);
    }
    __syncthreads();
    const float r = rs[sidx];
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = v[i] * r * w[e0 + i];
    float4* hr = reinterpret_cast<float4*>(hn + int64_t(t) * K + e0);
    hr[0] = make_float4(hv[0], hv[1], hv[2], hv[3]);
    hr[1] = make_float4(hv[4], hv[5], hv[6], hv[7]);
    if (h16) {
        __align__(16) __half hh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) hh[i] = __float2half(hv[i]);
        *reinterpret_cast<uint4*>(h16 + int64_t(t) * K + e0) = *reinterpret_cast<const uint4*>(hh);
    }
    if (winj) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (s2 >= G) break;
            const float4* wr = reinterpret_cast<const float4*>(winj + int64_t(s2) * K + e0);
            const float4 w0 = __ldg(wr), w1 = __ldg(wr + 1);
            acc[s2] = w0.x * hv[0] + w0.y * hv[1] + w0.z * hv[2] + w0.w * hv[3] + w1.x * hv[4] + w1.y * hv[5] + w1.z * hv[6] + w1.w * hv[7];
        }
        __syncthreads();  // red を使い直す
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            float a = acc[s2];
            for (int of = 16; of > 0; of >>= 1) a += __shfl_xor_sync(0xffffffffu, a, of);
            if (lane == 0) red[wp][s2] = a;
        }
        __syncthreads();
        if (threadIdx.x < G) {
            float a = 0.f;
            for (int k = 0; k < nw; ++k) a += red[k][threadIdx.x];
            injraw[t * G + threadIdx.x] = a;
            // この語の inj も（前の inj は最初に読んである・語ごとの行なのでブロックの間でぶつからない）。injn が null なら書かない
            if (injn) injn[t * G + threadIdx.x] = 2.f * sigm(a * (1.f / G));
        }
    }
}

// Q8S → f16 で、行を s·D + e から e·G + s に並べ替える（ゲートつき残差の up を M_HCMIX の GEMM に）
__global__ void q8s_deq16_perm_kernel(const int8_t* __restrict__ q, const __half* __restrict__ dd, int k, int G, int D, int64_t total,
                                      __half* __restrict__ y) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / k;
    const int col = int(i % k);
    const int sidx = int(row / D), e = int(row % D);
    y[(int64_t(e) * G + sidx) * k + col] = __float2half(float(q[i]) * __half2float(dd[i / 32]));
}

// Q8S → f16 [n][k]
__global__ void q8s_deq16_kernel(const int8_t* __restrict__ q, const __half* __restrict__ dd, int64_t total, __half* __restrict__ y) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    y[i] = __float2half(float(q[i]) * __half2float(dd[i / 32]));
}

// 混ぜ（デコード）を広げた形: grid (B, D/256)・block 32（1 warp = 256 要素）
__global__ void mix_xp2_kernel(const float* __restrict__ n, const float* __restrict__ m, const float* __restrict__ injraw, int G, int D,
                               float* __restrict__ x, __half* __restrict__ xhl, float2* __restrict__ xsi, float* __restrict__ h, float* __restrict__ inj) {
    const int b = blockIdx.x, e0 = blockIdx.y * 256 + threadIdx.x * 8;
    const float* nt = n + int64_t(b) * G * D + e0;
    const float* mt = m + int64_t(b) * G * D + e0;
    const float ig = 1.f / G;
    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < G; ++s) {
        const float4 n0 = __ldg(reinterpret_cast<const float4*>(nt + s * D)), n1 = __ldg(reinterpret_cast<const float4*>(nt + s * D + 4));
        const float4 m0 = __ldg(reinterpret_cast<const float4*>(mt + s * D)), m1 = __ldg(reinterpret_cast<const float4*>(mt + s * D + 4));
        v[0] += sigm(m0.x) * n0.x, v[1] += sigm(m0.y) * n0.y, v[2] += sigm(m0.z) * n0.z, v[3] += sigm(m0.w) * n0.w;
        v[4] += sigm(m1.x) * n1.x, v[5] += sigm(m1.y) * n1.y, v[6] += sigm(m1.z) * n1.z, v[7] += sigm(m1.w) * n1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= ig;
    float* xr = x + int64_t(b) * D + e0;
    *reinterpret_cast<float4*>(xr) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(xr + 4) = make_float4(v[4], v[5], v[6], v[7]);
    if (h) {
        float* hr = h + int64_t(b) * D + e0;
        *reinterpret_cast<float4*>(hr) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(hr + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __half* hi = xhl + int64_t(b) * 2 * D + e0;
    g3::prep8(v, hi, hi + D, xsi + int64_t(b) * (D / 32) + e0 / 32, true, (threadIdx.x & 3) == 0);
    if (injraw && blockIdx.y == 0 && threadIdx.x < G) inj[b * G + threadIdx.x] = 2.f * sigm(injraw[b * G + threadIdx.x] * ig);
}

// ゲートつき残差のデコードの後半を 1 本に（2026-12-04）: down の部分和を足して SiLU → up の GEMV（Q8S・k = lr = 256）→ 混ぜ → x の下ごしらえ・h を 0・inj。
// 前は q8s_fin・q8s_small・mix_xp2 の 3 本（計 約 19µs/ブロック）。G = 4・lr = 256 だけ。
// grid D/32、block 1024（32 warp）。warp w は要素 e = blockIdx.x·32 + w の 4 本（lane>>3 = 本 s、lane&7 = k の 32 個の切れ j）
template <int BM>
__global__ void __launch_bounds__(1024) upmix_kernel(const float* __restrict__ part, int nch, int B, int n, int lr, int ninj, float os,
                                                     const int8_t* __restrict__ q, const __half* __restrict__ dd, const float* __restrict__ hn, int D,
                                                     float* __restrict__ x, __half* __restrict__ xhl, float2* __restrict__ xsi, float* __restrict__ h,
                                                     float* __restrict__ inj) {
    constexpr int G = 4, LR = 256, KP = LR + LR / 8;
    __shared__ __align__(16) float xs[BM * KP];
    __shared__ float xo[BM][32];
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31, sidx = lane >> 3, j = lane & 7;
    const int e = blockIdx.x * 32 + w;
    const int r = sidx * D + e;
    // 重みを先に読み始める
    const int8_t* qr = q + int64_t(r) * LR + j * 32;
    const int4 a = *reinterpret_cast<const int4*>(qr), c4 = *reinterpret_cast<const int4*>(qr + 16);
    const float dj = __half2float(dd[int64_t(r) * (LR / 32) + j]);
    // 1) hd = silu(Σ_ch part · os)（前の q8s_fin と同じ足し順。8 個は並べて読む）
    for (int i = tid; i < B * LR; i += blockDim.x) {
        const int b = i / LR, ee = i % LR;
        float pv[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) pv[c] = c < nch ? part[(int64_t(c) * B + b) * n + ee] : 0.f;
        float v = 0.f;
        for (int c = 0; c < nch; ++c) v += c < 8 ? pv[c] : part[(int64_t(c) * B + b) * n + ee];
        xs[b * KP + ee + (ee / 32) * 4] = silu(v * os);
    }
    // inj = 2σ(injraw·(1/G))（injraw = inj の行の部分和の和）
    if (inj && blockIdx.x == 0 && tid < B * ninj) {
        const int b = tid / ninj, r = tid % ninj;
        float v = 0.f;
        for (int c = 0; c < nch; ++c) v += part[(int64_t(c) * B + b) * n + lr + r];
        inj[b * ninj + r] = 2.f * sigm(v * (1.f / G));
    }
    __syncthreads();
    const int wv[8] = {a.x, a.y, a.z, a.w, c4.x, c4.y, c4.z, c4.w};
    float wf[32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int v = wv[i];
        wf[4 * i] = float(int8_t(v & 0xff)), wf[4 * i + 1] = float(int8_t((v >> 8) & 0xff));
        wf[4 * i + 2] = float(int8_t((v >> 16) & 0xff)), wf[4 * i + 3] = float(int8_t(v >> 24));
    }
    const float* xj = xs + j * 36;
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b >= B) break;
        float s0 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 xv = *reinterpret_cast<const float4*>(xj + b * KP + 4 * i);
            s0 += wf[4 * i] * xv.x + wf[4 * i + 1] * xv.y + wf[4 * i + 2] * xv.z + wf[4 * i + 3] * xv.w;
        }
        float m = s0 * dj;
        // 8 lane（j）で足す → 本 s の m
        m += __shfl_xor_sync(0xffffffffu, m, 4);
        m += __shfl_xor_sync(0xffffffffu, m, 2);
        m += __shfl_xor_sync(0xffffffffu, m, 1);
        // 混ぜ: Σ_s σ(m_s)·hn[s][e]（前の mix_xp2 と同じく s の順に fma で足す＝同じ数）
        const float sg = sigm(m), nv = j == 0 ? hn[int64_t(b) * G * D + r] : 0.f;
        float acc = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < G; ++s2) acc = fmaf(__shfl_sync(0xffffffffu, sg, s2 * 8), __shfl_sync(0xffffffffu, nv, s2 * 8), acc);
        if (lane == 0) xo[b][w] = acc * (1.f / G);
    }
    __syncthreads();
    // 2) warp 0: 32 要素の x（f32）・下ごしらえ（lane 0..3 が 8 要素ずつ）・h を 0
    if (w == 0) {
        for (int b = 0; b < B; ++b) {
            const int e0 = blockIdx.x * 32;
            x[int64_t(b) * D + e0 + lane] = xo[b][lane];
            if (h) h[int64_t(b) * D + e0 + lane] = 0.f;
            float v[8];
            const int l4 = lane & 3;
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = xo[b][l4 * 8 + i];
            __half* hi = xhl + int64_t(b) * 2 * D + e0 + l4 * 8;
            g3::prep8(v, hi, hi + D, xsi + int64_t(b) * (D / 32) + blockIdx.x, lane < 4, lane == 0);
        }
    }
}

// 共有の専門家の SiLU(g)·u と down の x の下ごしらえを 1 本に（前は swiglu_kernel・xprep_kernel の 2 本。式と並びは同じ＝同じ数）。
// grid B、block n/8（1 スレッド 8 要素・4 スレッドで 32 要素の倍率）
__global__ void swiglu_prep_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, __half* __restrict__ xhl, float2* __restrict__ xsi) {
    const int b = blockIdx.x, e0 = threadIdx.x * 8;
    const float* gr = g + int64_t(b) * n + e0;
    const float* ur = u + int64_t(b) * n + e0;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = gr[i];
        v[i] = a / (1.f + expf(-a)) * ur[i];
    }
    __half* hi = xhl + int64_t(b) * 2 * n + e0;
    g3::prep8(v, hi, hi + n, xsi + int64_t(b) * (n / 32) + e0 / 32, true, (threadIdx.x & 3) == 0);
}

}  // namespace

static bool postpre4_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("TACHYON_POSTPRE4");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v == 1;
}

extern "C" {

// Q8S の並び: qs [n][k] int8 の後ろに d [n][k/32] f16（バイトの位置 n·k）
// y1 [B][n1] = W1 x、y2 [B][n2] = W2 x（W2 は null 可。w2_f32 なら W2 は f32 [n2][k]）。oact = 1 なら y1 に silu(y·os)（k ≥ 1024 のとき）。B ≤ 32
int infer_q8_gemv_ws(const void* w1, int n1, const void* w2, int n2, int k, const float* x, int B, int oact, float os, float* y1, float* y2, int w2_f32,
                     void* ws, int64_t ws_bytes, cudaStream_t s) {
    if (B <= 0) return 0;
    if (B > 32 || k % 32) return -2;
    const int8_t* q1 = static_cast<const int8_t*>(w1);
    const __half* d1 = reinterpret_cast<const __half*>(q1 + int64_t(n1) * k);
    const int8_t* q2 = static_cast<const int8_t*>(w2);
    if (!q2) n2 = 0;
    const __half* d2 = q2 && !w2_f32 ? reinterpret_cast<const __half*>(q2 + int64_t(n2) * k) : nullptr;
    if (k >= 1024 && k % 1024 == 0 && ws && (!q2 || w2_f32)) {
        // 8 行ずつ（部分和の置き場は 8 行ぶん）
        const int nch = k / 1024, n = n1 + n2;
        if (int64_t(nch) * 8 * n * 4 > ws_bytes) return -4;
        float* part = static_cast<float*>(ws);
        const dim3 g(unsigned(nch), unsigned((n + 7) / 8));
        const float* w2f = reinterpret_cast<const float*>(q2);
        for (int b0 = 0; b0 < B; b0 += 8) {
            const int bb = min(8, B - b0);
            const float* xb = x + int64_t(b0) * k;
#define L(BM) q8s_part_kernel<BM><<<g, 256, 0, s>>>(q1, d1, n1, w2f, n2, k, xb, bb, part)
            if (bb <= 1) L(1); else if (bb <= 2) L(2); else if (bb <= 4) L(4); else L(8);
#undef L
            q8s_fin_kernel<<<unsigned((bb * n + 255) / 256), 256, 0, s>>>(part, nch, bb, n1, n2, oact, os, y1 + int64_t(b0) * n1,
                                                                          y2 ? y2 + int64_t(b0) * n2 : nullptr);
        }
    } else if (k >= 1024 && B == 1 && k <= 8192) {
        q8s_row1_kernel<<<unsigned((n1 + n2 + 7) / 8), 256, 0, s>>>(q1, d1, n1, q2, d2, n2, k, x, oact, os, y1, y2);
    } else if (k >= 1024) {
        const unsigned g = unsigned((n1 + n2 + 7) / 8);
#define L(BM) q8s_row_kernel<BM><<<g, 256, 0, s>>>(q1, d1, n1, q2, d2, n2, k, x, B, oact, os, y1, y2)
        if (B <= 1) L(1); else if (B <= 2) L(2); else if (B <= 4) L(4); else if (B <= 8) L(8); else if (B <= 16) L(16); else L(32);
#undef L
    } else {
        if (n2 || oact || k > 256) return -3;
        const int kb = k / 32;
        if (32 % kb) return -2;
        const int rpw = 32 / kb;
        const unsigned g = unsigned((n1 + rpw * 8 - 1) / (rpw * 8));
#define L(BM) q8s_small_kernel<BM><<<g, 256, 0, s>>>(q1, d1, n1, k, x, B, y1)
        if (B <= 1) L(1); else if (B <= 2) L(2); else if (B <= 4) L(4); else if (B <= 8) L(8); else if (B <= 16) L(16); else L(32);
#undef L
    }
    return int(cudaGetLastError());
}

int infer_q8_gemv(const void* w1, int n1, const void* w2, int n2, int k, const float* x, int B, int oact, float os, float* y1, float* y2, int w2_f32,
                  cudaStream_t s) {
    return infer_q8_gemv_ws(w1, n1, w2, n2, k, x, B, oact, os, y1, y2, w2_f32, nullptr, 0, s);
}

// down の部分和だけ（q8s_part。fin は upmix に任せる）。B ≤ 8・k は 1024 の倍数・W2 は f32。part は [k/1024][B][n1 + n2]
int infer_q8_gemv_part(const void* w1, int n1, const void* w2, int n2, int k, const float* x, int B, void* ws, int64_t ws_bytes, cudaStream_t s) {
    if (B <= 0) return 0;
    if (B > 8 || k % 1024 || !ws) return -2;
    const int8_t* q1 = static_cast<const int8_t*>(w1);
    const __half* d1 = reinterpret_cast<const __half*>(q1 + int64_t(n1) * k);
    if (!w2) n2 = 0;
    const int nch = k / 1024, n = n1 + n2;
    if (int64_t(nch) * 8 * n * 4 > ws_bytes) return -4;
    const dim3 g(unsigned(nch), unsigned((n + 7) / 8));
    const float* w2f = static_cast<const float*>(w2);
    float* part = static_cast<float*>(ws);
#define L(BM) q8s_part_kernel<BM><<<g, 256, 0, s>>>(q1, d1, n1, w2f, n2, k, x, B, part)
    if (B <= 1) L(1); else if (B <= 2) L(2); else if (B <= 4) L(4); else L(8);
#undef L
    return int(cudaGetLastError());
}

// upmix（上の説明）。part は infer_q8_gemv_part の出口（nch = k_down/1024・n = lr + ninj）。w_up は Q8S [G·D][lr]。xp は g3 の x の下ごしらえの並び
int infer_q4d_upmix(const float* part, int nch, int B, int lr, int ninj, float os, const void* w_up, const float* hn, int G, int D, float* x, void* xp,
                    float* h, float* inj, cudaStream_t s) {
    if (B <= 0) return 0;
    if (B > 8 || G != 4 || lr != 256 || D % 32) return -2;
    const int8_t* q = static_cast<const int8_t*>(w_up);
    const __half* dd = reinterpret_cast<const __half*>(q + int64_t(G) * D * lr);
    __half* xhl = static_cast<__half*>(xp);
    float2* xsi = reinterpret_cast<float2*>(static_cast<uint8_t*>(xp) + int64_t(B) * D * 4);
    const int n = lr + ninj;
#define L(BM) upmix_kernel<BM><<<unsigned(D / 32), 1024, 0, s>>>(part, nch, B, n, lr, ninj, os, q, dd, hn, D, x, xhl, xsi, h, ninj ? inj : nullptr)
    if (B <= 1) L(1); else if (B <= 2) L(2); else if (B <= 4) L(4); else L(8);
#undef L
    return int(cudaGetLastError());
}

// プレフィルのゲートつき残差の前半（上の postnorm_kernel）。G·D/8 ≤ 1024・D は 256 の倍数・G ≤ 4
int infer_q4_postnorm(float* R, const float* o, int64_t ldo, const float* inj, const float* w, int G, int D, int T, float eps, float* hn, void* h16,
                      const float* winj, float* injraw, float* injn, cudaStream_t s) {
    if (T <= 0) return 0;
    if (G > 4 || D % 256 || G * D / 8 > 1024) return -2;
    postnorm_kernel<<<unsigned(T), unsigned(G * D / 8), 0, s>>>(R, o, ldo, inj, w, G, D, eps, hn, static_cast<__half*>(h16), winj, injraw, injn);
    return int(cudaGetLastError());
}

// h = SiLU(g)·u（[B][n]）→ g3 の x の下ごしらえ xp（infer_g3_xprep と同じ並び）。n は 256 の倍数・8192 まで
int infer_q4_swiglu_prep(const float* g, const float* u, int n, int B, void* xp, cudaStream_t s) {
    if (B <= 0) return 0;
    if (n % 256 || n / 8 > 1024) return -2;
    __half* xhl = static_cast<__half*>(xp);
    float2* xsi = reinterpret_cast<float2*>(static_cast<uint8_t*>(xp) + int64_t(B) * n * 4);
    swiglu_prep_kernel<<<unsigned(B), unsigned(n / 8), 0, s>>>(g, u, n, xhl, xsi);
    return int(cudaGetLastError());
}

int infer_q4_inj_dot(const float* n, const float* winj, int G, int D, int T, float* injraw, cudaStream_t s) {
    if (T <= 0) return 0;
    if (G > 4) return -2;
    inj_dot_kernel<<<unsigned((T + INJ_T - 1) / INJ_T), 256, 0, s>>>(n, winj, G, D, T, injraw);
    return int(cudaGetLastError());
}

int infer_q8_deq16_perm(const void* w, int G, int D, int k, void* y, cudaStream_t s) {
    const int64_t total = int64_t(G) * D * k;
    if (total <= 0) return 0;
    const int8_t* q = static_cast<const int8_t*>(w);
    q8s_deq16_perm_kernel<<<unsigned((total + 255) / 256), 256, 0, s>>>(q, reinterpret_cast<const __half*>(q + total), k, G, D, total,
                                                                         static_cast<__half*>(y));
    return int(cudaGetLastError());
}

int infer_q8_deq16(const void* w, int n, int k, void* y, cudaStream_t s) {
    const int64_t total = int64_t(n) * k;
    if (total <= 0) return 0;
    const int8_t* q = static_cast<const int8_t*>(w);
    q8s_deq16_kernel<<<unsigned((total + 255) / 256), 256, 0, s>>>(q, reinterpret_cast<const __half*>(q + total), total, static_cast<__half*>(y));
    return int(cudaGetLastError());
}

int infer_q4d_mix2(const float* n, const float* m, const float* injraw, int G, int D, float* x, void* xp, int B, float* h, float* inj, cudaStream_t s) {
    if (B <= 0) return 0;
    if (D % 256) return -2;
    __half* xhl = static_cast<__half*>(xp);
    float2* xsi = reinterpret_cast<float2*>(static_cast<uint8_t*>(xp) + int64_t(B) * D * 4);
    mix_xp2_kernel<<<dim3(unsigned(B), unsigned(D / 256)), 32, 0, s>>>(n, m, injraw, G, D, x, xhl, xsi, h, inj);
    return int(cudaGetLastError());
}

// xp は infer_g3_xprep と同じ並び（xhl [B][2][k]、続けて xsi [B][k/32]）
int infer_q4d_postpre(float* R, const float* o, int64_t ldo, const float* inj, const float* w, int G, int D, float eps, float* hn, void* xp, int B,
                      float* hd, int lr, float* injraw, cudaStream_t s) {
    if (B <= 0) return 0;
    if (D % 256 || D / 8 > 1024) return -2;
    const int K = G * D;
    __half* xhl = static_cast<__half*>(xp);
    float2* xsi = xp ? reinterpret_cast<float2*>(static_cast<uint8_t*>(xp) + int64_t(B) * K * 4) : nullptr;
    if (!xp && postpre4_on() && D % 128 == 0 && D / 4 <= 1024) postpre4_kernel<<<B * G, D / 4, 0, s>>>(R, o, ldo, inj, w, G, D, eps, hn, hd, lr, injraw);
    else postpre_kernel<<<B * G, D / 8, 0, s>>>(R, o, ldo, inj, w, G, D, eps, hn, xhl, xsi, hd, lr, injraw);
    return int(cudaGetLastError());
}

int infer_q4d_pre2(const float* hd, int lr, float sc, void* xp, int B, cudaStream_t s) {
    if (B <= 0) return 0;
    if (lr % 256) return -2;
    __half* xhl = static_cast<__half*>(xp);
    float2* xsi = reinterpret_cast<float2*>(static_cast<uint8_t*>(xp) + int64_t(B) * lr * 4);
    pre2_kernel<<<B, lr / 8, 0, s>>>(hd, lr, sc, xhl, xsi);
    return int(cudaGetLastError());
}

int infer_q4d_mix(const float* n, const float* m, const float* injraw, int G, int D, float* x, void* xp, int B, float* h, float* inj, cudaStream_t s) {
    if (B <= 0) return 0;
    if (D % 256 || D / 8 > 1024) return -2;
    __half* xhl = static_cast<__half*>(xp);
    float2* xsi = reinterpret_cast<float2*>(static_cast<uint8_t*>(xp) + int64_t(B) * D * 4);
    mix_xp_kernel<<<B, D / 8, 0, s>>>(n, m, injraw, G, D, x, xhl, xsi, h, inj);
    return int(cudaGetLastError());
}

int infer_q4mtp_gather(const void* hp, int w, int rows, float* out, cudaStream_t s) {
    if (rows <= 0) return 0;
    mtp_gather_kernel<<<rows, 256, 0, s>>>(static_cast<const unsigned long long*>(hp), w, out);
    return int(cudaGetLastError());
}

int infer_q4mtp_addrep(const float* H, const float* e, int G, int D, int rows, float* R, cudaStream_t s) {
    const int64_t total = int64_t(rows) * G * D;
    if (total <= 0) return 0;
    mtp_addrep_kernel<<<unsigned((total + 255) / 256), 256, 0, s>>>(H, e, G, D, total, R);
    return int(cudaGetLastError());
}

int infer_moe_jobs(const int* ids, int R, int kk, int ne, int* je, int* jr0, int* jcnt, int* xidx, int* rowmap, cudaStream_t s) {
    if (R <= 0) return 0;
    if (ne > 1024 || R > 1024) return -2;
    moe_jobs_kernel<<<1, 256, 0, s>>>(ids, R, kk, ne, je, jr0, jcnt, xidx, rowmap);
    return int(cudaGetLastError());
}

int infer_q4_ple_conv_v(const float* gv, const float* xn, const float* w, const float* st, int64_t st_len, const int* slots, int C, int K, int dil,
                        int nb, int tq, float* R, cudaStream_t s) {
    if (nb <= 0) return 0;
    if (K > 8) return -2;
    ple_conv_v_kernel<<<dim3(unsigned((C + 127) / 128), unsigned(nb)), 128, 0, s>>>(gv, xn, w, st, st_len, slots, C, K, dil, tq, R);
    return int(cudaGetLastError());
}

int infer_q4_ple_commit(const float* hist, float* st, int64_t st_len, const int* slots, const int* keep, int C, int S, int nb, int tq, cudaStream_t s) {
    if (nb <= 0) return 0;
    if (S > 32) return -2;
    ple_commit_kernel<<<dim3(unsigned((C + 127) / 128), unsigned(nb)), 128, 0, s>>>(hist, st, st_len, slots, keep, C, S, tq);
    return int(cudaGetLastError());
}

int infer_q4_ple_conv_b(const float* gv, const float* xn, const float* w, float* st, int64_t st_len, const int* slots, int C, int K, int dil, int B,
                        float* R, cudaStream_t s) {
    if (B <= 0) return 0;
    if (K > 8) return -2;
    ple_conv_b_kernel<<<dim3(unsigned((C + 127) / 128), unsigned(B)), 128, 0, s>>>(gv, xn, w, st, st_len, slots, C, K, dil, R);
    return int(cudaGetLastError());
}

int infer_q4_gnorm(const float* x, int64_t ldx, const float* w, int G, int D, int T, float eps, float* y, int64_t ldy, void* y16,
                   cudaStream_t s) {
    if (T <= 0) return 0;
    gnorm_kernel<<<T * G, 256, 0, s>>>(x, ldx, w, G, D, eps, y, ldy, static_cast<__half*>(y16));
    return int(cudaGetLastError());
}

int infer_q4_silu_scale(float* x, int64_t n, float sc, void* y16, cudaStream_t s) {
    if (n <= 0) return 0;
    silu_scale_kernel<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, n, sc, static_cast<__half*>(y16));
    return int(cudaGetLastError());
}

int infer_q4_hc_mix(const float* n, const float* m, const float* injraw, int G, int D, int T, float* x, int64_t ldx, void* x16, float* inj,
                    cudaStream_t s) {
    if (T <= 0) return 0;
    hc_mix_kernel<<<dim3(unsigned(T), unsigned((D + 255) / 256)), 256, 0, s>>>(n, m, injraw, G, D, x, ldx, static_cast<__half*>(x16), inj);
    return int(cudaGetLastError());
}

int infer_q4_hc_post(float* R, const float* o, int64_t ldo, const float* inj, int G, int D, int T, cudaStream_t s) {
    const int64_t total = int64_t(T) * G * D;
    if (total <= 0) return 0;
    hc_post_kernel<<<unsigned((total + 255) / 256), 256, 0, s>>>(R, o, ldo, inj, G, D, total);
    return int(cudaGetLastError());
}

int infer_q4_repeat(const float* h, int64_t ldh, int G, int D, int T, float* R, cudaStream_t s) {
    const int64_t total = int64_t(T) * G * D;
    if (total <= 0) return 0;
    repeat_kernel<<<unsigned((total + 255) / 256), 256, 0, s>>>(h, ldh, G, D, total, R);
    return int(cudaGetLastError());
}

int infer_q4_ple_gate(const float* kn, const float* qn, const float* v, int G, int D, int T, float* gv, cudaStream_t s) {
    if (T <= 0) return 0;
    if (G > 8) return -2;
    ple_gate_kernel<<<T, 256, 0, s>>>(kn, qn, v, G, D, gv);
    return int(cudaGetLastError());
}

int infer_q4_ple_conv(const float* gv, const float* xn, const float* w, float* st, int C, int K, int dil, int T, float* R, cudaStream_t s) {
    if (T <= 0) return 0;
    if (K > 8 || (K - 1) * dil > 32) return -2;
    ple_conv_kernel<<<unsigned((C + 127) / 128), 128, 0, s>>>(gv, xn, w, st, C, K, dil, T, R);
    return int(cudaGetLastError());
}

}  // extern "C"
