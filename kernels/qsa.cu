// QSA（Qwen Sparse Attention・Qwen4 の full attention の層）の索引とまばらな Attention。
// 式は transformers の modeling_qwen4_moe.py（Qwen4MoeTextQSAIndexer・prepare_compression_groups・select_compression_indices）。
//
//   索引: qk = x·W_idx（[q 4 頭 × 128 | k 128]）。q = rope(rms_norm(q)·w_q)（頭ごと・先頭 64 次元に NEOX 型の RoPE・その語の位置）
//         k は語ごとに生のまま（f16）置き場 kr へ。4 語の塊がそろったら kc[g] = rope(rms_norm(mean(k の 4 語))·w_k, 位置 4g)（f16）
//   点数: s[t][g] = Σ_h relu(q[t][h]·kc[g]) / √128（g < 完成した塊の数 cg = (p+1)/4、p は語 t の位置）
//   選び: cg ≤ 512 なら全部、それより多ければ点数の上位 512 塊（同点は番号の小さい方）。見る語 = 選んだ塊の 4 語 ＋ 未完成の塊の語（4·cg … p）
//   Attention: 見る語だけで softmax(q k^T/√256) v → ·sigmoid(gate)（普通の Attention と同じ式・KV の置き場も同じ）
//
// 置き場（Attention の層ごと・頁は KV と同じ頁表）: kr [頁][64][128] f16、kc [頁][16][128] f16
// （q4-offload: kr は既定で列ごとの輪 [列][r4][層][4][128]。読むのは塊の仕上げ（group_kernel）だけなので、最後の「1 回の語数 ＋ 3」語があれば足りる）
#include <cstdint>
#include <cuda_fp16.h>
#include <stdlib.h>
#include <cuda_runtime.h>

namespace {

constexpr int ID = 128;  // 索引の頭の幅
constexpr int PS = 64;   // 頁の語数
constexpr int D = 256;   // Attention の頭の幅

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// 1 warp で 128 次元（1 糸 4 個）の RMSNorm·w → RoPE（先頭 n_rot 次元・i と i + n_rot/2 の組）。v は糸ごとの 4 個（要素 lane*4 .. +3）
__device__ void norm_rope128(float v[4], const float* __restrict__ w, float eps, int pos, int n_rot, float theta_scale, int lane) {
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / ID + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * r * w[lane * 4 + i];
    // RoPE: 要素 e（< n_rot/2）と e + n_rot/2 を組に。n_rot = 64 なら lane 0..7 と 8..15 が組
    const int half = n_rot / 2;
    float o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __shfl_xor_sync(0xffffffff, v[i], half / 4);  // 相手の糸（lane ^ (half/4)）
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane * 4 + i;
        if (e < n_rot) {
            const int fi = e % half;
            const float th = float(pos) * powf(theta_scale, float(fi));
            float sn, cs;
            sincosf(th, &sn, &cs);
            // rotate_half: 前半は x·cos − 後半·sin、後半は x·cos + 前半·sin
            v[i] = e < half ? v[i] * cs - o[i] * sn : v[i] * cs + o[i] * sn;
        }
    }
}

// 語ごとの索引: q を正規化・RoPE して qi [T][H][128] f32 へ、k（生）を kr の行 slot[t] へ（f16）。1 ブロック = 1 語、warp = 頭（H 頭 ＋ k）
__global__ void index_prep_kernel(const float* __restrict__ qk, int64_t qk_ld, int H, const float* __restrict__ qw, float eps,
                                  const int* __restrict__ pos, const int* __restrict__ slot, int n_rot, float theta_scale, float* __restrict__ qi,
                                  __half* __restrict__ kr) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w > H) return;
    const float* src = qk + t * qk_ld + w * ID;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = src[lane * 4 + i];
    if (w < H) {
        norm_rope128(v, qw, eps, pos[t], n_rot, theta_scale, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) qi[(int64_t(t) * H + w) * ID + lane * 4 + i] = v[i];
    } else if (slot[t] >= 0) {
        __half* dst = kr + int64_t(slot[t]) * ID;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __float2half(v[i]);
    }
}

// 塊の仕上げ: 列 i（n_seq 本）の新しい語 [p0[i], p0[i] + nt[i]) で完成した塊 g ∈ [p0/4, (p0+nt)/4) ごとに kc を書く。
// 1 warp = 1 塊。grid.x は warp の数（列 × 塊の上限 gmax）
// rb が null でなければ生の k は列ごとの輪（q4-offload・12-04）: 位置 p の行 = rb[i] + ((p/4) mod r4)·na4 + p mod 4（kr は層の頭）。
// 輪の並びは [列][r4 塊][Attention の層 na4/4][4 語][128]（4 語の塊は全部の層の分が続く＝控えは 1 塊を 1 回で写せる）
__global__ void group_kernel(const int* __restrict__ p0, const int* __restrict__ nt, const int* __restrict__ bt, int bt_ld, int gmax,
                             const __half* __restrict__ kr, const float* __restrict__ kw, float eps, int n_rot, float theta_scale, __half* __restrict__ kc,
                             const int* __restrict__ rb, int r4, int na4) {
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.y;
    if (j >= gmax) return;
    const int g0 = p0[i] / 4, g1 = (p0[i] + nt[i]) / 4;
    const int g = g0 + j;
    if (g >= g1) return;
    const int* bti = bt + int64_t(i) * bt_ld;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int r = 0; r < 4; ++r) {
        const int p = 4 * g + r;
        const int64_t row = rb ? int64_t(rb[i]) + int64_t(g % r4) * na4 + r : int64_t(bti[p / PS]) * PS + p % PS;
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] += __half2float(kr[row * ID + lane * 4 + q]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= 0.25f;
    norm_rope128(v, kw, eps, 4 * g, n_rot, theta_scale, lane);
    const int p = 4 * g;
    const int64_t grow = int64_t(bti[p / PS]) * (PS / 4) + (p % PS) / 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) kc[grow * ID + lane * 4 + q] = __float2half(v[q]);
}

// 点数: s[t][g] = Σ_h relu(qi[t][h]·kc[g]) / √128。1 ブロック = (語 t, 塊 64 個)。grid (T, ceil(gmax/64))
__global__ void score_kernel(const float* __restrict__ qi, int H, const int* __restrict__ qpos, const int* __restrict__ bt_all, int bt_ld,
                             const int* __restrict__ seq_of, int gmax, const __half* __restrict__ kc, float* __restrict__ sc, int64_t sc_ld) {
    __shared__ float qs[8][ID];
    const int t = blockIdx.x;
    const int* bt = bt_all + int64_t(seq_of ? seq_of[t] : 0) * bt_ld;
    for (int i = threadIdx.x; i < H * ID; i += blockDim.x) qs[i / ID][i % ID] = qi[int64_t(t) * H * ID + i];
    __syncthreads();
    const int cg = (qpos[t] + 1) / 4;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float inv = rsqrtf(float(ID));
    for (int gg = w; gg < 64; gg += blockDim.x >> 5) {
        const int g = blockIdx.y * 64 + gg;
        if (g >= gmax) break;
        if (g >= cg) {
            if (lane == 0) sc[t * sc_ld + g] = -1.f;
            continue;
        }
        const int p = 4 * g;
        const int64_t grow = int64_t(bt[p / PS]) * (PS / 4) + (p % PS) / 4;
        const __half* k = kc + grow * ID;
        float kv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) kv[q] = __half2float(k[lane * 4 + q]);
        float acc = 0.f;
        for (int h = 0; h < H; ++h) {
            float d = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) d += qs[h][lane * 4 + q] * kv[q];
            d = warp_sum(d);
            acc += fmaxf(d, 0.f);
        }
        if (lane == 0) sc[t * sc_ld + g] = acc * inv;
    }
}

// 点数（タイルの形・12-04）: 1 ブロック = 語 8 × 塊 64。K（f16）を [次元][塊] に転置して共有メモリへ、q（f32）は語ごとに共有メモリへ。
// 1 スレッド = 塊 1 つ × 語 2 つ（warp の 32 スレッドは同じ語・続いた塊＝q は全員同じ値を読み、K は続いた番地）。warp の足し合わせが無い。
// 頭ごとの内積を d の順に足して relu・頭の和（前の score_kernel とは足し順だけ違う）。H ≤ 4
constexpr int SC2_TQ = 8, SC2_TG = 64;
__global__ void __launch_bounds__(256) score2_kernel(const float* __restrict__ qi, int H, int T, const int* __restrict__ qpos, const int* __restrict__ bt_all,
                                                     int bt_ld, const int* __restrict__ seq_of, int gmax, const __half* __restrict__ kc,
                                                     float* __restrict__ sc, int64_t sc_ld) {
    __shared__ float qs[SC2_TQ][4][ID];
    __shared__ __half ks[ID][SC2_TG + 8];
    const int t0 = blockIdx.x * SC2_TQ, g0 = blockIdx.y * SC2_TG;
    // 列は塊の頁表のため 1 ブロックの語は同じ列とみなす（プレフィルは 1 列。違う列が混ざるときは前の score_kernel）
    const int* bt = bt_all + int64_t(seq_of ? seq_of[t0] : 0) * bt_ld;
    for (int i = threadIdx.x; i < SC2_TQ * 4 * ID; i += blockDim.x) {
        const int q = i / (4 * ID), h = (i / ID) % 4, d = i % ID, t = t0 + q;
        qs[q][h][d] = (t < T && h < H) ? qi[(int64_t(t) * H + h) * ID + d] : 0.f;
    }
    for (int i = threadIdx.x; i < SC2_TG * (ID / 8); i += blockDim.x) {
        const int gl = i / (ID / 8), c = i % (ID / 8), g = g0 + gl;
        __align__(16) __half v[8];
        if (g < gmax) {
            const int p = 4 * g;
            const int64_t grow = int64_t(bt[p / PS]) * (PS / 4) + (p % PS) / 4;
            *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(kc + grow * ID + c * 8);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = __float2half(0.f);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) ks[c * 8 + e][gl] = v[e];
    }
    __syncthreads();
    const int gl = threadIdx.x % SC2_TG, ql = (threadIdx.x / SC2_TG) * 2;
    float acc[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[a][h] = 0.f;
#pragma unroll 4
    for (int d = 0; d < ID; ++d) {
        const float k = __half2float(ks[d][gl]);
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int h = 0; h < 4; ++h) acc[a][h] += qs[ql + a][h][d] * k;
    }
    const float inv = rsqrtf(float(ID));
    const int g = g0 + gl;
    if (g >= gmax) return;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ql + a;
        if (t >= T) continue;
        const int cg = (qpos[t] + 1) / 4;
        float v = 0.f;
        for (int h = 0; h < H; ++h) v += fmaxf(acc[a][h], 0.f);
        sc[t * sc_ld + g] = g < cg ? v * inv : -1.f;
    }
}

// 選び: 1 ブロック（256 糸）= 1 語。上位 kg 塊（同点は番号の小さい方）を番号の順に並べ、その 4 語ずつ＋未完成の塊の語を sel [t][sel_ld] に。
// 残りは −1。点数は 0 以上（relu の和）なので float のビットの大小がそのまま値の大小
__global__ void select_kernel(const float* __restrict__ sc, int64_t sc_ld, const int* __restrict__ qpos, int kg, int* __restrict__ sel, int sel_ld,
                              int* __restrict__ nsel, uint32_t* __restrict__ gmask, int gmask_ld) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need;
    __shared__ int s_cnt[256];
    const int t = blockIdx.x;
    const int p = qpos[t];
    const int cg = (p + 1) / 4;
    const float* s = sc + t * sc_ld;
    int* out = sel + int64_t(t) * sel_ld;
    unsigned thr = 0;     // 境の値のビット
    unsigned need_eq = 0; // 境の値と同じ点数から取る数
    const bool all = cg <= kg;
    if (!all) {
        unsigned prefix = 0, need = kg;
        for (int sh = 24; sh >= 0; sh -= 8) {
            for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            const unsigned mask_hi = sh == 24 ? 0u : (0xffffffffu << (sh + 8));
            for (int g = threadIdx.x; g < cg; g += blockDim.x) {
                const unsigned b = __float_as_uint(s[g]);
                if ((b & mask_hi) == (prefix & mask_hi)) atomicAdd(&hist[(b >> sh) & 255], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned acc = 0;
                int bin = 255;
                for (; bin >= 0; --bin) {
                    if (acc + hist[bin] >= need) break;
                    acc += hist[bin];
                }
                s_prefix = prefix | (unsigned(bin) << sh);
                s_need = need - acc;
            }
            __syncthreads();
            prefix = s_prefix;
            need = s_need;
            __syncthreads();
        }
        thr = prefix;
        need_eq = need;
    }
    // 糸ごとに続いた範囲を受け持ち、取る数を数える → 前からの和 → 書く（番号の順）
    const int per = (cg + blockDim.x - 1) / blockDim.x;
    const int a = threadIdx.x * per, b = min(cg, a + per);
    int cnt = 0, eq = 0;
    for (int g = a; g < b; ++g) {
        const unsigned v = __float_as_uint(s[g]);
        if (all || v > thr) ++cnt;
        else if (v == thr) ++eq;
    }
    // 同点は番号の小さい方から need_eq 個: 前の糸の同点の数を数える
    s_cnt[threadIdx.x] = eq;
    __syncthreads();
    int eq_before = 0;
    for (int i = 0; i < threadIdx.x; ++i) eq_before += s_cnt[i];
    __syncthreads();
    const int eq_take = all ? 0 : max(0, min(eq, int(need_eq) - eq_before));
    s_cnt[threadIdx.x] = cnt + eq_take;
    __syncthreads();
    int off = 0;
    for (int i = 0; i < threadIdx.x; ++i) off += s_cnt[i];
    int tk = 0;
    for (int g = a; g < b; ++g) {
        const unsigned v = __float_as_uint(s[g]);
        bool take = all || v > thr;
        if (!take && v == thr && tk < eq_take) {
            take = true;
            ++tk;
        }
        if (take) {
#pragma unroll
            for (int r = 0; r < 4; ++r) out[4 * off + r] = 4 * g + r;
            ++off;
            // 塊の印（マスクつきの密な Attention 用。前もって 0 にしておく）
            if (gmask) atomicOr(gmask + int64_t(t) * gmask_ld + (g >> 5), 1u << (g & 31));
        }
    }
    __syncthreads();
    // 全部の数（塊 × 4）と未完成の塊の語
    if (threadIdx.x == blockDim.x - 1) {
        int n = 4 * off;
        for (int q = 4 * cg; q <= p; ++q) out[n++] = q;
        nsel[t] = n;
        for (int q = n; q < sel_ld; ++q) out[q] = -1;
    }
}

// まばらな Attention: 1 ブロック（8 warp）= (語 t, KV の頭 kh, split)。warp w が q の頭 kh·G + w（G = H/HKV ≤ 8）を受け持つ。
// 見る語の列 sel[t][0..nsel[t]) を split 本に分け、32 語ずつ K・V を共有メモリへ。部分の (o, m, l) を作業場へ（split = 1 なら仕上げて out へ）
template <bool KV8>
__global__ void __launch_bounds__(256) sattn_kernel(const __half* __restrict__ q, int H, int HKV, const float* __restrict__ gate, int64_t gate_ld,
                                                    const void* __restrict__ kc, const void* __restrict__ vc, const float* __restrict__ ks,
                                                    const float* __restrict__ vs, const int* __restrict__ bt, int bt_ld, const int* __restrict__ seq_of,
                                                    const int* __restrict__ sel, int sel_ld, const int* __restrict__ nsel, int nsplit,
                                                    float* __restrict__ part, float* __restrict__ out, __half* __restrict__ out16) {
    // K は 1 行 258 half（4 バイトで 129 個＝奇数: lane ごとに別の行を同じ列で読んでも bank がぶつからない）、V は 264 half（16 バイト揃え）
    constexpr int KS = D + 2, VS = D + 8;
    __shared__ __align__(16) __half Ks[32][KS];
    __shared__ __align__(16) __half Vs[32][VS];
    __shared__ __align__(16) float Qs[8][D];
    __shared__ int idx[32];
    const int t = blockIdx.x, kh = blockIdx.y, sp = blockIdx.z;
    const int G = H / HKV;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kh * G + w;
    const bool active = w < G;
    const int n = nsel[t];
    const int per = (n + nsplit - 1) / nsplit;
    const int a = sp * per, b = min(n, a + per);
    const int* bti = bt + int64_t(seq_of ? seq_of[t] : 0) * bt_ld;
    const int* st = sel + int64_t(t) * sel_ld;
    if (active) {
#pragma unroll
        for (int i = 0; i < 8; ++i) Qs[w][lane * 8 + i] = __half2float(q[(int64_t(t) * H + h) * D + lane * 8 + i]) * 0.0625f;  // 1/√256
    }
    float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int c0 = a; c0 < b; c0 += 32) {
        const int nc = min(32, b - c0);
        __syncthreads();
        if (threadIdx.x < 32) {
            int r = -1;
            if (threadIdx.x < nc) {
                const int p = st[c0 + threadIdx.x];
                r = int(int64_t(bti[p / PS]) * PS + p % PS);
            }
            idx[threadIdx.x] = r;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < 32 * (D / 8); e += blockDim.x) {
            const int j = e / (D / 8), c = (e % (D / 8)) * 8;
            const int r = idx[j];
            if (r < 0) continue;
            const int64_t pg = r / PS, pr = r % PS;
            const int64_t off = ((pg * HKV + kh) * PS + pr) * D + c;
            if (!KV8) {
                const uint4 kv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(kc) + off);
                const uint32_t* k4 = reinterpret_cast<const uint32_t*>(&kv);
                uint32_t* kd = reinterpret_cast<uint32_t*>(&Ks[j][c]);
                kd[0] = k4[0], kd[1] = k4[1], kd[2] = k4[2], kd[3] = k4[3];
                *reinterpret_cast<uint4*>(&Vs[j][c]) = *reinterpret_cast<const uint4*>(static_cast<const __half*>(vc) + off);
            } else {
                const int8_t* k8 = static_cast<const int8_t*>(kc) + off;
                const int8_t* v8 = static_cast<const int8_t*>(vc) + off;
                const int64_t so = ((pg * HKV + kh) * PS + pr) * (D / 32) + c / 32;
                const float sk = ks[so], sv = vs[so];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    Ks[j][c + i] = __float2half(float(k8[i]) * sk);
                    Vs[j][c + i] = __float2half(float(v8[i]) * sv);
                }
            }
        }
        __syncthreads();
        if (!active) continue;
        // 点数: lane j が語 j の q·k（256 次元）
        float sj = -INFINITY;
        if (lane < nc) {
            float d0 = 0.f, d1 = 0.f;
            const __half2* kr = reinterpret_cast<const __half2*>(&Ks[lane][0]);
            const float2* qr = reinterpret_cast<const float2*>(&Qs[w][0]);
#pragma unroll 8
            for (int i = 0; i < D / 2; i += 2) {
                const float2 k0 = __half22float2(kr[i]), k1 = __half22float2(kr[i + 1]);
                const float2 q0 = qr[i], q1 = qr[i + 1];
                d0 += q0.x * k0.x + q0.y * k0.y;
                d1 += q1.x * k1.x + q1.y * k1.y;
            }
            sj = d0 + d1;
        }
        const float mn = fmaxf(m, warp_max(sj));
        const float sc = expf(m - mn);
        const float pj = lane < nc ? expf(sj - mn) : 0.f;
        l = l * sc + warp_sum(pj);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= sc;
        for (int j = 0; j < nc; ++j) {
            const float pb = __shfl_sync(0xffffffff, pj, j);
            const uint4 vv = *reinterpret_cast<const uint4*>(&Vs[j][lane * 8]);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(v2[i]);
                acc[2 * i] += pb * f.x;
                acc[2 * i + 1] += pb * f.y;
            }
        }
        m = mn;
    }
    if (!active) return;
    if (nsplit == 1) {
        const float* gt = gate + int64_t(t) * gate_ld + h * 2 * D;
        const float il = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane * 8 + i;
            const float gv = 1.f / (1.f + expf(-gt[e]));
            const float o = acc[i] * il * gv;
            if (out16) out16[(int64_t(t) * H + h) * D + e] = __float2half(o);
            else out[(int64_t(t) * H + h) * D + e] = o;
        }
        return;
    }
    float* pp = part + ((int64_t(t) * H + h) * nsplit + sp) * (D + 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) pp[lane * 8 + i] = acc[i];
    if (lane == 0) {
        pp[D] = m;
        pp[D + 1] = l;
    }
}

// split の部分を合わせる: 1 ブロック（256 糸 = D）= (語 t, 頭 h)
__global__ void sattn_combine_kernel(const float* __restrict__ part, int H, int nsplit, const float* __restrict__ gate, int64_t gate_ld,
                                     float* __restrict__ out, __half* __restrict__ out16) {
    const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    const float* pp = part + (int64_t(t) * H + h) * nsplit * (D + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, pp[s * (D + 2) + D]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float ms = pp[s * (D + 2) + D];
        if (ms == -INFINITY) continue;
        const float f = expf(ms - M);
        L += pp[s * (D + 2) + D + 1] * f;
        o += pp[s * (D + 2) + e] * f;
    }
    const float gv = 1.f / (1.f + expf(-gate[int64_t(t) * gate_ld + h * 2 * D + e]));
    const float r = (L > 0.f ? o / L : 0.f) * gv;
    if (out16) out16[(int64_t(t) * H + h) * D + e] = __float2half(r);
    else out[(int64_t(t) * H + h) * D + e] = r;
}

}  // namespace

extern "C" {

int infer_qsa_index_prep(const float* qk, int64_t qk_ld, int H, const float* qw, float eps, const int* pos, const int* slot, int n_rot, float theta,
                         int T, float* qi, void* kr, cudaStream_t s) {
    if (T <= 0) return 0;
    if (H > 7) return -2;
    const float theta_scale = powf(theta, -2.0f / float(n_rot));
    index_prep_kernel<<<T, 32 * (H + 1), 0, s>>>(qk, qk_ld, H, qw, eps, pos, slot, n_rot, theta_scale, qi, static_cast<__half*>(kr));
    return int(cudaGetLastError());
}

// 列 n_seq 本の塊の仕上げ（列 i の頁表は bt + i·bt_ld、新しい語 [p0[i], p0[i] + nt[i])。gmax は 1 列の新しい塊の数の上限）
int infer_qsa_groups2(const int* p0, const int* nt, int n_seq, const int* bt, int bt_ld, int gmax, const void* kr, const float* kw, float eps, int n_rot,
                      float theta, void* kc, const int* rb, int r4, int na4, cudaStream_t s) {
    if (n_seq <= 0 || gmax <= 0) return 0;
    if (rb && (r4 <= 0 || na4 <= 0)) return -2;
    const float theta_scale = powf(theta, -2.0f / float(n_rot));
    const int warps = gmax;
    group_kernel<<<dim3(unsigned((warps * 32 + 255) / 256), unsigned(n_seq)), 256, 0, s>>>(p0, nt, bt, bt_ld, gmax, static_cast<const __half*>(kr), kw,
                                                                                         eps, n_rot, theta_scale, static_cast<__half*>(kc), rb, r4, na4);
    return int(cudaGetLastError());
}

int infer_qsa_groups(const int* p0, const int* nt, int n_seq, const int* bt, int bt_ld, int gmax, const void* kr, const float* kw, float eps, int n_rot,
                     float theta, void* kc, cudaStream_t s) {
    return infer_qsa_groups2(p0, nt, n_seq, bt, bt_ld, gmax, kr, kw, eps, n_rot, theta, kc, nullptr, 0, 0, s);
}

int infer_qsa_scores(const float* qi, int H, const int* qpos, const int* bt, int bt_ld, const int* seq_of, int T, int gmax, const void* kc, float* sc,
                     int64_t sc_ld, cudaStream_t s) {
    if (T <= 0 || gmax <= 0) return 0;
    static const bool v2 = [] {
        const char* e = getenv("TACHYON_QSA_SCORE2");
        return !(e && e[0] == '0');
    }();
    // タイルの形は 1 列（seq_of が null）・頭 4 まで
    if (v2 && !seq_of && H <= 4)
        score2_kernel<<<dim3(unsigned((T + SC2_TQ - 1) / SC2_TQ), unsigned((gmax + SC2_TG - 1) / SC2_TG)), 256, 0, s>>>(
            qi, H, T, qpos, bt, bt_ld, seq_of, gmax, static_cast<const __half*>(kc), sc, sc_ld);
    else
        score_kernel<<<dim3(unsigned(T), unsigned((gmax + 63) / 64)), 256, 0, s>>>(qi, H, qpos, bt, bt_ld, seq_of, gmax, static_cast<const __half*>(kc), sc,
                                                                                   sc_ld);
    return int(cudaGetLastError());
}

int infer_qsa_select(const float* sc, int64_t sc_ld, const int* qpos, int T, int kg, int* sel, int sel_ld, int* nsel, cudaStream_t s) {
    if (T <= 0) return 0;
    select_kernel<<<T, 256, 0, s>>>(sc, sc_ld, qpos, kg, sel, sel_ld, nsel, nullptr, 0);
    return int(cudaGetLastError());
}

// 同じ選びで、塊の印 gmask [T][gmask_ld]（ビット g = 完成した塊 g を見る。呼ぶ側が 0 にしておく）も書く
int infer_qsa_select_mask(const float* sc, int64_t sc_ld, const int* qpos, int T, int kg, int* sel, int sel_ld, int* nsel, uint32_t* gmask,
                          int gmask_ld, cudaStream_t s) {
    if (T <= 0) return 0;
    select_kernel<<<T, 256, 0, s>>>(sc, sc_ld, qpos, kg, sel, sel_ld, nsel, gmask, gmask_ld);
    return int(cudaGetLastError());
}

int64_t infer_qsa_part_bytes(int T, int H, int nsplit) { return nsplit <= 1 ? 0 : int64_t(T) * H * nsplit * (D + 2) * 4; }

int infer_qsa_attn(const void* q, int H, int HKV, const float* gate, int64_t gate_ld, const void* kc, const void* vc, const float* ks, const float* vs,
                   int kv8, const int* bt, int bt_ld, const int* seq_of, const int* sel, int sel_ld, const int* nsel, int T, int nsplit, float* part,
                   float* out, void* out16, cudaStream_t s) {
    if (T <= 0) return 0;
    if (H / HKV > 8 || H % HKV) return -2;
    if (nsplit < 1) nsplit = 1;
    const dim3 grid{unsigned(T), unsigned(HKV), unsigned(nsplit)};
    const __half* qh = static_cast<const __half*>(q);
    __half* o16 = static_cast<__half*>(out16);
    if (kv8)
        sattn_kernel<true><<<grid, 256, 0, s>>>(qh, H, HKV, gate, gate_ld, kc, vc, ks, vs, bt, bt_ld, seq_of, sel, sel_ld, nsel, nsplit, part, out, o16);
    else
        sattn_kernel<false><<<grid, 256, 0, s>>>(qh, H, HKV, gate, gate_ld, kc, vc, ks, vs, bt, bt_ld, seq_of, sel, sel_ld, nsel, nsplit, part, out, o16);
    if (nsplit > 1) sattn_combine_kernel<<<dim3(unsigned(T), unsigned(H)), D, 0, s>>>(part, H, nsplit, gate, gate_ld, out, o16);
    return int(cudaGetLastError());
}

}  // extern "C"
