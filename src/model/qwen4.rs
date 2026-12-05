//! Qwen4（arch qwen4moe）: hyper-connections（残差 4 本・ゲートつき残差）と PLE（n-gram 埋め込み）。式は notes/qwen4.md。
//!
//!   残差 R [T][G·d]（G = 4）は作業場の q4.r に置く。ブロック（GDN/QSA・MoE）の前に hc_pre が R から入口 x（sc.xa・GEMM なら sc.x16）
//!   と足す重み inj [T][G] を作り、ブロックは今までどおり sc.h（0 にしてから）に出口を足す。hc_post が R += inj ⊗ sc.h。
//!   PLE は層 1 の頭で R に足す。n-gram の番号は手元で数え、表（HF の safetensors・bf16・41GB か、詰め直した GGUF）から要る行だけ引いて GPU へ。
use super::*;
use std::sync::OnceLock;

mod q4ffi {
    use crate::cuda::ffi::Stream;
    use std::ffi::c_void;
    extern "C" {
        pub fn infer_q4_gnorm(x: *const f32, ldx: i64, w: *const f32, g: i32, d: i32, t: i32, eps: f32, y: *mut f32, ldy: i64, y16: *mut c_void,
                              s: Stream) -> i32;
        pub fn infer_q4_silu_scale(x: *mut f32, n: i64, sc: f32, y16: *mut c_void, s: Stream) -> i32;
        pub fn infer_q4_hc_mix(n: *const f32, m: *const f32, injraw: *const f32, g: i32, d: i32, t: i32, x: *mut f32, ldx: i64, x16: *mut c_void,
                               inj: *mut f32, s: Stream) -> i32;
        pub fn infer_q4_hc_post(r: *mut f32, o: *const f32, ldo: i64, inj: *const f32, g: i32, d: i32, t: i32, s: Stream) -> i32;
        pub fn infer_q4_repeat(h: *const f32, ldh: i64, g: i32, d: i32, t: i32, r: *mut f32, s: Stream) -> i32;
        pub fn infer_q4_ple_gate(kn: *const f32, qn: *const f32, v: *const f32, g: i32, d: i32, t: i32, gv: *mut f32, s: Stream) -> i32;
        pub fn infer_q4_ple_conv(gv: *const f32, xn: *const f32, w: *const f32, st: *mut f32, c: i32, k: i32, dil: i32, t: i32, r: *mut f32,
                                 s: Stream) -> i32;
        pub fn infer_q4_ple_conv_b(gv: *const f32, xn: *const f32, w: *const f32, st: *mut f32, st_len: i64, slots: *const i32, c: i32, k: i32,
                                   dil: i32, b: i32, r: *mut f32, s: Stream) -> i32;
        pub fn infer_qsa_index_prep(qk: *const f32, qk_ld: i64, h: i32, qw: *const f32, eps: f32, pos: *const i32, slot: *const i32, n_rot: i32,
                                    theta: f32, t: i32, qi: *mut f32, kr: *mut c_void, s: Stream) -> i32;
        pub fn infer_qsa_groups2(p0: *const i32, nt: *const i32, n_seq: i32, bt: *const i32, bt_ld: i32, gmax: i32, kr: *const c_void, kw: *const f32,
                                 eps: f32, n_rot: i32, theta: f32, kc: *mut c_void, rb: *const i32, r4: i32, na4: i32, s: Stream) -> i32;
        pub fn infer_qsa_scores(qi: *const f32, h: i32, qpos: *const i32, bt: *const i32, bt_ld: i32, seq_of: *const i32, t: i32, gmax: i32,
                                kc: *const c_void, sc: *mut f32, sc_ld: i64, s: Stream) -> i32;
        pub fn infer_qsa_select(sc: *const f32, sc_ld: i64, qpos: *const i32, t: i32, kg: i32, sel: *mut i32, sel_ld: i32, nsel: *mut i32,
                                s: Stream) -> i32;
        pub fn infer_qsa_part_bytes(t: i32, h: i32, nsplit: i32) -> i64;
        pub fn infer_qsa_select_mask(sc: *const f32, sc_ld: i64, qpos: *const i32, t: i32, kg: i32, sel: *mut i32, sel_ld: i32, nsel: *mut i32,
                                     gmask: *mut u32, gmask_ld: i32, s: Stream) -> i32;
        pub fn infer_qsa_attn(q: *const c_void, h: i32, hkv: i32, gate: *const f32, gate_ld: i64, kc: *const c_void, vc: *const c_void,
                              ks: *const f32, vs: *const f32, kv8: i32, bt: *const i32, bt_ld: i32, seq_of: *const i32, sel: *const i32, sel_ld: i32,
                              nsel: *const i32, t: i32, nsplit: i32, part: *mut f32, out: *mut f32, out16: *mut c_void, s: Stream) -> i32;
        pub fn infer_q4d_postpre(r: *mut f32, o: *const f32, ldo: i64, inj: *const f32, w: *const f32, g: i32, d: i32, eps: f32, hn: *mut f32,
                                 xp: *mut c_void, b: i32, hd: *mut f32, lr: i32, injraw: *mut f32, s: Stream) -> i32;
        pub fn infer_q4d_pre2(hd: *const f32, lr: i32, sc: f32, xp: *mut c_void, b: i32, s: Stream) -> i32;
        pub fn infer_q4d_mix(n: *const f32, m: *const f32, injraw: *const f32, g: i32, d: i32, x: *mut f32, xp: *mut c_void, b: i32, h: *mut f32,
                             inj: *mut f32, s: Stream) -> i32;
        pub fn infer_q8_gemv(w1: *const c_void, n1: i32, w2: *const c_void, n2: i32, k: i32, x: *const f32, b: i32, oact: i32, os: f32, y1: *mut f32,
                             y2: *mut f32, w2_f32: i32, s: Stream) -> i32;
        pub fn infer_q8_gemv_ws(w1: *const c_void, n1: i32, w2: *const c_void, n2: i32, k: i32, x: *const f32, b: i32, oact: i32, os: f32,
                                y1: *mut f32, y2: *mut f32, w2_f32: i32, ws: *mut c_void, ws_bytes: i64, s: Stream) -> i32;
        pub fn infer_q8_deq16(w: *const c_void, n: i32, k: i32, y: *mut c_void, s: Stream) -> i32;
        pub fn infer_q4_swiglu_prep(g: *const f32, u: *const f32, n: i32, b: i32, xp: *mut c_void, s: Stream) -> i32;
        pub fn infer_q4_postnorm(r: *mut f32, o: *const f32, ldo: i64, inj: *const f32, w: *const f32, g: i32, d: i32, t: i32, eps: f32, hn: *mut f32,
                                 h16: *mut c_void, winj: *const f32, injraw: *mut f32, injn: *mut f32, s: Stream) -> i32;
        pub fn infer_q8_deq16_perm(w: *const c_void, g: i32, d: i32, k: i32, y: *mut c_void, s: Stream) -> i32;
        pub fn infer_gemm_hcmix(w: *const c_void, k: i32, g: i32, d: i32, m: i32, x: *const c_void, hn: *const f32, hx: *mut f32, hx16: *mut c_void,
                                s: Stream) -> i32;
        pub fn infer_q8_gemv_part(w1: *const c_void, n1: i32, w2: *const c_void, n2: i32, k: i32, x: *const f32, b: i32, ws: *mut c_void, ws_bytes: i64,
                                  s: Stream) -> i32;
        pub fn infer_q4d_upmix(part: *const f32, nch: i32, b: i32, lr: i32, ninj: i32, os: f32, w_up: *const c_void, hn: *const f32, g: i32, d: i32,
                               x: *mut f32, xp: *mut c_void, h: *mut f32, inj: *mut f32, s: Stream) -> i32;
        pub fn infer_q4d_mix2(n: *const f32, m: *const f32, injraw: *const f32, g: i32, d: i32, x: *mut f32, xp: *mut c_void, b: i32, h: *mut f32,
                              inj: *mut f32, s: Stream) -> i32;
        pub fn infer_q4_inj_dot(n: *const f32, winj: *const f32, g: i32, d: i32, t: i32, injraw: *mut f32, s: Stream) -> i32;
        pub fn infer_q4_ple_conv_v(gv: *const f32, xn: *const f32, w: *const f32, st: *const f32, st_len: i64, slots: *const i32, c: i32, k: i32,
                                   dil: i32, nb: i32, tq: i32, r: *mut f32, s: Stream) -> i32;
        pub fn infer_q4_ple_commit(hist: *const f32, st: *mut f32, st_len: i64, slots: *const i32, keep: *const i32, c: i32, sl: i32, nb: i32, tq: i32,
                                   s: Stream) -> i32;
        pub fn infer_q4mtp_gather(hp: *const c_void, w: i32, rows: i32, out: *mut f32, s: Stream) -> i32;
        pub fn infer_q4mtp_addrep(h: *const f32, e: *const f32, g: i32, d: i32, rows: i32, r: *mut f32, s: Stream) -> i32;
        pub fn infer_moe_jobs(ids: *const i32, r: i32, kk: i32, ne: i32, je: *mut i32, jr0: *mut i32, jcnt: *mut i32, xidx: *mut i32, rowmap: *mut i32,
                              s: Stream) -> i32;
        pub fn infer_gdn_set_gate(sig: i32) -> i32;
        pub fn infer_m_set_gate(sig: i32) -> i32;
    }
}
pub(crate) use q4ffi::*;

/// Qwen4 の形（GGUF の qwen4moe.*）
#[derive(Clone, Copy, Debug)]
pub struct Q4Cfg {
    /// 残差の本数（4）
    pub g: usize,
    /// ゲートつき残差の細い幅（256）
    pub lowrank: usize,
    /// PLE の層（0 始まり。無ければ usize::MAX）
    pub ple_layer: usize,
    pub ple_dim: usize,
    pub ple_k: usize,
    pub ple_dil: usize,
    /// QSA の索引: q の頭・頭の幅・見る語数・塊の語数
    pub idx_h: usize,
    pub idx_d: usize,
    pub idx_budget: usize,
    pub idx_cr: usize,
    /// GDN の出口のゲートが sigmoid か
    pub gate_sig: bool,
    /// PLE の n-gram が区切りに使う EOS
    pub ple_eos: u32,
}

impl Q4Cfg {
    pub fn from_gguf(m: &gguf::Model) -> Result<Q4Cfg, String> {
        let u = |k: &str| m.hp_u32(k).map(|v| v as usize).ok_or_else(|| format!("qwen4moe.{k} が無い"));
        let ple = m.hp("ple.layers").and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect::<Vec<_>>())
            .unwrap_or_default();
        if ple.len() > 1 {
            return Err(format!("PLE の層が 2 つ以上（{ple:?}）は未対応"));
        }
        let gate = m.hp("ssm.output_gate").and_then(|v| v.as_str()).unwrap_or("silu").to_string();
        Ok(Q4Cfg {
            g: u("hc.count")?,
            lowrank: u("hc.lowrank")?,
            ple_layer: ple.first().copied().unwrap_or(usize::MAX),
            ple_dim: u("ple.embed_dim").unwrap_or(0),
            ple_k: u("ple.conv_kernel").unwrap_or(4),
            ple_dil: u("ple.conv_dilation").unwrap_or(3),
            idx_h: u("indexer.head_count")?,
            idx_d: u("indexer.key_length")?,
            idx_budget: u("indexer.budget")?,
            idx_cr: u("indexer.compress_ratio")?,
            gate_sig: gate == "sigmoid",
            ple_eos: m.hp_u32("ple.eos_token_id").unwrap_or(0),
        })
    }
    /// PLE の畳み込みの状態の語数（(K−1)·dil = 9）
    pub fn ple_state(&self) -> usize {
        (self.ple_k - 1) * self.ple_dil
    }
}

/// Q8_0 の行列を Q8S の並び（qs int8 [n][k] の後ろに d f16 [n][k/32]）で GPU に（ゲートつき残差の細い行列。GEMV は infer_q8_gemv、GEMM は f16 に戻してから）
pub struct Q8Raw {
    pub buf: DevBuf,
    pub n: usize,
    pub k: usize,
}

/// ゲートつき残差 1 つの重み（inj は最後の混ぜでは空）
pub struct HcW {
    pub norm: DevBuf,
    pub down: Q8Raw,
    pub up: Q8Raw,
    /// [G][G·d]（GGUF は f32。デコードは Q8_0 にして down と同じ GEMV で、プレフィルは f32 のまま inj_dot で）。None なら混ぜだけ
    pub inj: Option<Q8Raw>,
    pub inj32: Option<DevBuf>,
}

/// Q8_0 のバイト（GGUF の並び: かたまりごとに f16 の d ＋ int8 × 32）→ Q8S（qs [n][k] int8 の後ろに d [n][k/32] f16）
fn q8s_from_q8_0(b: &[u8], n: usize, k: usize) -> Vec<u8> {
    let nb = n * k / 32;
    assert_eq!(b.len(), nb * 34);
    let mut out = vec![0u8; n * k + nb * 2];
    for i in 0..nb {
        let blk = &b[i * 34..(i + 1) * 34];
        out[i * 32..(i + 1) * 32].copy_from_slice(&blk[2..]);
        out[n * k + i * 2..n * k + i * 2 + 2].copy_from_slice(&blk[..2]);
    }
    out
}

/// f32 [n][k] を Q8_0（ggml の quantize_row_q8_0_ref と同じ式）にして Q8S の並びで GPU に
pub(super) fn q8_raw_from_f32(ld: &mut Loader, name: &str, v: &[f32], n: usize, k: usize) -> Q8Raw {
    assert_eq!(v.len(), n * k, "{name} の大きさ");
    assert!(k % 32 == 0);
    let mut b = Vec::with_capacity(n * k / 32 * 34);
    for blk in v.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |a, x| a.max(x.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        b.extend_from_slice(&crate::vision::f32_to_f16(d).to_le_bytes());
        for &x in blk {
            b.push((x * id).round() as i8 as u8);
        }
    }
    let s = q8s_from_q8_0(&b, n, k);
    ld.bytes_gguf += v.len() * 4;
    ld.bytes_gpu += s.len();
    Q8Raw { buf: DevBuf::from_bytes(&s), n, k }
}

fn q8_raw(ld: &mut Loader, tv: gguf::TensorView) -> Q8Raw {
    assert_eq!(tv.qtype, Some(QType::Q8_0), "{}: Q8_0 のはず（{}）", tv.name, tv.type_name());
    let (n, k) = (tv.n_rows(), tv.k());
    let s = q8s_from_q8_0(tv.bytes, n, k);
    ld.bytes_gguf += tv.bytes.len();
    ld.bytes_gpu += s.len();
    Q8Raw { buf: DevBuf::from_bytes(&s), n, k }
}

pub struct PleW {
    pub key: Mat,
    pub value: Mat,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub norm_conv: DevBuf,
    /// f32 [G·d][K]
    pub conv: DevBuf,
}

/// QSA の索引の重み（Attention の層）
pub struct IdxW {
    pub qk: Mat,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
}

pub struct Q4LayerW {
    pub hc_attn: HcW,
    pub hc_ffn: HcW,
    pub ple: Option<PleW>,
    pub idx: Option<IdxW>,
}

/// 表のファイル 1 つ: mmap（既定）か、引くたびに pread（TACHYON_PLE_READ=pread。表のページを手元の RSS に数えない。
/// ページキャッシュには入るので速さはほぼ同じ・同じ機械のほかの口と共有）
enum Store {
    Map(memmap2::Mmap),
    File(std::fs::File),
}

impl Store {
    fn open(p: &str) -> Result<Store, String> {
        let fh = std::fs::File::open(p).map_err(|e| format!("{p}: {e}"))?;
        if pread_mode() {
            if std::env::var("TACHYON_PLE_PREFETCH").map_or(true, |v| v != "0") {
                // 先読み（ページキャッシュへ・手元には写さない）
                use std::os::unix::io::AsRawFd;
                unsafe { posix_fadvise(fh.as_raw_fd(), 0, 0, 3) }; // POSIX_FADV_WILLNEED
            }
            return Ok(Store::File(fh));
        }
        let m = unsafe { memmap2::Mmap::map(&fh) }.map_err(|e| format!("{p}: mmap: {e}"))?;
        if std::env::var("TACHYON_PLE_PREFETCH").map_or(true, |v| v != "0") {
            let _ = m.advise(memmap2::Advice::WillNeed);
        } else {
            let _ = m.advise(memmap2::Advice::Random);
        }
        Ok(Store::Map(m))
    }
    fn read<'a>(&'a self, off: usize, buf: &'a mut [u8]) -> &'a [u8] {
        match self {
            Store::Map(m) => &m[off..off + buf.len()],
            Store::File(f) => {
                use std::os::unix::fs::FileExt;
                f.read_exact_at(buf, off as u64).unwrap_or_else(|e| panic!("n-gram の表を読めない（{off}）: {e}"));
                buf
            }
        }
    }
}

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

fn pread_mode() -> bool {
    std::env::var("TACHYON_PLE_READ").is_ok_and(|v| v == "pread")
}

/// 表の置き場
enum TabSrc {
    /// HF の safetensors の shard（bf16）。shard ごとに（files の番号, バイトの頭, 行の数）
    Hf { files: Vec<Store>, shards: Vec<(usize, usize, usize)>, rows_per: usize },
    /// 詰め直した GGUF（tools/qwen4_ple_pack.py・テンソル ple.{il}.table [dim][行]）。型は BF16・F16・Q8_0・Q5_0・Q4_0
    Gguf { file: Store, off: usize, rb: usize, ty: u32, nrows: usize },
}

/// 試し: bf16 の表を引いた後に量子化して戻す（TACHYON_PLE_FAKEQ=q8_0|q5_0|q4_0|q4_1）。詰め直す前に正しさを測るため
#[derive(Clone, Copy, PartialEq, Debug)]
enum FakeQ {
    No,
    Q8_0,
    Q5_0,
    Q4_0,
    Q4_1,
}

fn fakeq() -> FakeQ {
    match std::env::var("TACHYON_PLE_FAKEQ").as_deref() {
        Ok("q8_0") => FakeQ::Q8_0,
        Ok("q5_0") => FakeQ::Q5_0,
        Ok("q4_0") => FakeQ::Q4_0,
        Ok("q4_1") => FakeQ::Q4_1,
        _ => FakeQ::No,
    }
}

fn h16(x: f32) -> f32 {
    crate::vision::f16_to_f32(crate::vision::f32_to_f16(x))
}

/// ggml の参照の量子化（quantize_row_*_ref）と同じ丸めで 32 個ずつ量子化して戻す
fn fake_quant(o: &mut [f32], q: FakeQ) {
    for b in o.chunks_mut(32) {
        match q {
            FakeQ::No => {}
            FakeQ::Q8_0 => {
                let amax = b.iter().fold(0f32, |m, &x| m.max(x.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let dh = h16(d);
                for x in b.iter_mut() {
                    *x = (*x * id).round() * dh;
                }
            }
            FakeQ::Q5_0 | FakeQ::Q4_0 => {
                let (lv, mx) = if q == FakeQ::Q5_0 { (16.0f32, 31i32) } else { (8.0, 15) };
                let (mut amax, mut max) = (0f32, 0f32);
                for &x in b.iter() {
                    if x.abs() > amax {
                        amax = x.abs();
                        max = x;
                    }
                }
                let d = max / -lv;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let dh = h16(d);
                for x in b.iter_mut() {
                    let xi = ((*x * id + lv + 0.5) as i8 as i32).min(mx);
                    *x = (xi as f32 - lv) * dh;
                }
            }
            FakeQ::Q4_1 => {
                let mn = b.iter().fold(f32::MAX, |m, &x| m.min(x));
                let mxv = b.iter().fold(f32::MIN, |m, &x| m.max(x));
                let d = (mxv - mn) / 15.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let (dh, mh) = (h16(d), h16(mn));
                for x in b.iter_mut() {
                    let xi = (((*x - mn) * id + 0.5) as i8 as i32).min(15);
                    *x = xi as f32 * dh + mh;
                }
            }
        }
    }
}

/// GGUF の 1 行（dim 個）を f32 に
fn dec_row(ty: u32, b: &[u8], o: &mut [f32]) {
    let f16 = |i: usize| crate::vision::f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
    match ty {
        30 => {
            for (j, x) in o.iter_mut().enumerate() {
                *x = f32::from_bits((u16::from_le_bytes([b[2 * j], b[2 * j + 1]]) as u32) << 16);
            }
        }
        1 => {
            for (j, x) in o.iter_mut().enumerate() {
                *x = f16(2 * j);
            }
        }
        8 => {
            for (k, ob) in o.chunks_mut(32).enumerate() {
                let p = k * 34;
                let d = f16(p);
                for (j, x) in ob.iter_mut().enumerate() {
                    *x = b[p + 2 + j] as i8 as f32 * d;
                }
            }
        }
        6 => {
            for (k, ob) in o.chunks_mut(32).enumerate() {
                let p = k * 22;
                let d = f16(p);
                let qh = u32::from_le_bytes([b[p + 2], b[p + 3], b[p + 4], b[p + 5]]);
                for j in 0..16 {
                    let q = b[p + 6 + j];
                    let h0 = ((qh >> j) << 4) & 0x10;
                    let h1 = (qh >> (j + 12)) & 0x10;
                    ob[j] = (((q & 0x0f) as u32 | h0) as i32 - 16) as f32 * d;
                    ob[j + 16] = (((q >> 4) as u32 | h1) as i32 - 16) as f32 * d;
                }
            }
        }
        2 => {
            for (k, ob) in o.chunks_mut(32).enumerate() {
                let p = k * 18;
                let d = f16(p);
                for j in 0..16 {
                    let q = b[p + 2 + j];
                    ob[j] = ((q & 0x0f) as i32 - 8) as f32 * d;
                    ob[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        _ => unreachable!(),
    }
}

/// n-gram の表と hash の定数
pub struct PleTable {
    src: TabSrc,
    fq: FakeQ,
    dim: usize,
    mult: Vec<i64>,
    offs: Vec<i64>,
    sizes: Vec<i64>,
    heads_per: usize,
    ngram: usize,
    pub eos: u32,
}

impl PleTable {
    /// dir: HF の safetensors の置き場（bf16 の 128 枚）か、詰め直した GGUF（*.gguf）
    pub fn open(g: &gguf::Model, il: usize, dir: &str) -> Result<PleTable, String> {
        let s = |k: &str| g.hp(k).and_then(|v| v.as_str()).map(String::from).ok_or_else(|| format!("qwen4moe.{k} が無い"));
        let nums = |k: &str| -> Result<Vec<i64>, String> {
            s(k)?.split(',').map(|x| x.trim().parse::<i64>().map_err(|e| format!("{k}: {e}"))).collect()
        };
        let mult = nums(&format!("ple.{il}.multipliers"))?;
        let offs = nums(&format!("ple.{il}.head_offsets"))?;
        let sizes = nums(&format!("ple.{il}.head_vocab_sizes"))?;
        let heads_per = g.hp_u32("ple.heads_per_ngram").ok_or("ple.heads_per_ngram が無い")? as usize;
        let ngram = g.hp_u32("ple.ngram_size").ok_or("ple.ngram_size が無い")? as usize;
        let eos = g.hp_u32("ple.eos_token_id").ok_or("ple.eos_token_id が無い")?;
        let need = sizes.iter().zip(&offs).map(|(s, o)| s + o).max().unwrap_or(0) as usize;
        let fq = fakeq();
        if dir.ends_with(".gguf") {
            let tg = gguf::Model::open(dir).map_err(|e| format!("{dir}: {e}"))?;
            let name = format!("ple.{il}.table");
            let t = tg.info(&name).ok_or_else(|| format!("{dir}: {name} が無い"))?.clone();
            if ![30, 1, 8, 6, 2].contains(&t.ggml_type) {
                return Err(format!("{dir}: {name} の型 {} は読まない（BF16・F16・Q8_0・Q5_0・Q4_0）", crate::gguf::ggml_type_name(t.ggml_type)));
            }
            // 掛け数などが本体の GGUF と同じか（違う表を読まない）
            for k in ["multipliers", "head_offsets", "head_vocab_sizes"] {
                let key = format!("qwen4moe.ple.{il}.{k}");
                let a = tg.meta(&key).and_then(|v| v.as_str());
                let b = g.hp(&format!("ple.{il}.{k}")).and_then(|v| v.as_str());
                if a != b {
                    return Err(format!("{dir}: {key} が本体の GGUF と違う（{a:?} と {b:?}）"));
                }
            }
            let (dim, nrows) = (t.shape[0], t.shape[1]);
            if nrows < need {
                return Err(format!("{dir}: 行が {nrows}（{need} 要る）"));
            }
            let rb = t.size / nrows;
            if t.size % nrows != 0 || rb > 1024 || dim % 32 != 0 {
                return Err(format!("{dir}: 1 行 {rb} バイト・{dim} 要素は読まない（1024 バイトまで・32 の倍数）"));
            }
            let off = tg.shards[t.shard].data_start + t.offset;
            let path = tg.shards[t.shard].path.to_string_lossy().to_string();
            drop(tg);
            // 表を先に RAM へ（ページキャッシュ。TACHYON_PLE_PREFETCH=0 で切る＝引いた行のページだけ読む）
            return Ok(PleTable {
                src: TabSrc::Gguf { file: Store::open(&path)?, off, rb, ty: t.ggml_type, nrows },
                fq,
                dim,
                mult,
                offs,
                sizes,
                heads_per,
                ngram,
                eos,
            });
        }
        let prefix = s(&format!("ple.{il}.table_prefix"))?;
        let parts = g.hp_u32("ple.split_parts").ok_or("ple.split_parts が無い")? as usize;
        let idx_path = format!("{dir}/model.safetensors.index.json");
        let idx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&idx_path).map_err(|e| format!("{idx_path}: {e}"))?).map_err(|e| format!("{idx_path}: {e}"))?;
        let wm = idx["weight_map"].as_object().ok_or("weight_map が無い")?;
        let mut stores: Vec<Store> = vec![];
        let mut files: HashMap<String, (usize, serde_json::Value, usize)> = HashMap::new();
        let mut shards = vec![];
        let mut dim = 0;
        for i in 0..parts {
            let name = format!("{prefix}{i}.weight");
            let f = wm.get(&name).and_then(|v| v.as_str()).ok_or_else(|| format!("{name} が index に無い"))?.to_string();
            if !files.contains_key(&f) {
                let p = format!("{dir}/{f}");
                let st = Store::open(&p)?;
                let mut b8 = [0u8; 8];
                let n = u64::from_le_bytes(st.read(0, &mut b8).try_into().unwrap()) as usize;
                let mut hb = vec![0u8; n];
                let hdr: serde_json::Value = serde_json::from_slice(st.read(8, &mut hb)).map_err(|e| format!("{p}: {e}"))?;
                stores.push(st);
                files.insert(f.clone(), (stores.len() - 1, hdr, 8 + n));
            }
            let (mi, hdr, base) = &files[&f];
            let h = &hdr[&name];
            if h["dtype"].as_str() != Some("BF16") {
                return Err(format!("{name}: bf16 ではない"));
            }
            let shape: Vec<usize> = h["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let off = h["data_offsets"][0].as_u64().unwrap() as usize;
            dim = shape[1];
            shards.push((*mi, base + off, shape[0]));
        }
        let rows_per = shards[0].2;
        if dim * 2 > 1024 {
            return Err(format!("PLE の表の 1 行が {dim} 要素（512 まで）"));
        }
        let total: usize = shards.iter().map(|s| s.2).sum();
        if total < need {
            return Err(format!("PLE の表の行が {total}（{need} 要る）"));
        }
        if shards[..parts - 1].iter().any(|s| s.2 != rows_per) {
            return Err("PLE の shard の行の数がそろっていない".into());
        }
        Ok(PleTable { src: TabSrc::Hf { files: stores, shards, rows_per }, fq, dim, mult, offs, sizes, heads_per, ngram, eos })
    }

    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per
    }

    /// 表の置き場の説明（記録用）
    pub fn describe(&self) -> String {
        let how = format!(
            "{}・先読み{}",
            if pread_mode() { "pread" } else { "mmap" },
            if std::env::var("TACHYON_PLE_PREFETCH").map_or(true, |v| v != "0") { "あり" } else { "なし" }
        );
        match &self.src {
            TabSrc::Hf { files, .. } => format!(
                "HF bf16（{} 個のファイル）・{how}{}",
                files.len(),
                if self.fq != FakeQ::No { format!("・試しの量子化 {:?}", self.fq) } else { String::new() }
            ),
            TabSrc::Gguf { ty, nrows, rb, .. } => {
                format!("GGUF {}・{nrows} 行・{:.2} GiB・{how}", crate::gguf::ggml_type_name(*ty), (*nrows * *rb) as f64 / (1u64 << 30) as f64)
            }
        }
    }

    /// 行 r を o（dim 個）へ
    fn row(&self, r: usize, o: &mut [f32]) {
        let mut buf = [0u8; 1024];
        match &self.src {
            TabSrc::Hf { files, shards, rows_per } => {
                let dim = self.dim;
                let (mi, base, nrows) = shards[r / rows_per];
                let lr = r % rows_per;
                debug_assert!(lr < nrows);
                let b = files[mi].read(base + lr * dim * 2, &mut buf[..dim * 2]);
                for j in 0..dim {
                    o[j] = f32::from_bits((u16::from_le_bytes([b[2 * j], b[2 * j + 1]]) as u32) << 16);
                }
                if self.fq != FakeQ::No {
                    fake_quant(o, self.fq);
                }
            }
            TabSrc::Gguf { file, off, rb, ty, nrows } => {
                debug_assert!(r < *nrows);
                dec_row(*ty, file.read(off + r * rb, &mut buf[..*rb]), o);
            }
        }
    }

    /// 語の列 toks（前の 2 語 prev = [p−2, p−1] に続く）の n-gram の埋め込み [T][heads·dim]（f32）を out に足さずに書く。新しい prev を返す。
    /// 64 語以上は糸を分けて引く（TACHYON_PLE_THREADS・既定 8。プレフィルの間 GPU はこの引きを待つ）
    pub fn rows(&self, prev: [u32; 2], toks: &[u32], out: &mut Vec<f32>) -> [u32; 2] {
        let per = self.heads() * self.dim;
        out.clear();
        out.resize(toks.len() * per, 0.0);
        // transformers の _shift_right_ignore_eos: EOS をまたぐ所は EOS に
        let eos = self.eos;
        let (mut p2, mut p1) = (prev[0], prev[1]);
        let mut sh = Vec::with_capacity(toks.len());
        for &x in toks {
            let s2 = if p1 == eos { eos } else { p2 };
            sh.push([x as i64, p1 as i64, s2 as i64]);
            p2 = p1;
            p1 = x;
        }
        let nt = if toks.len() >= 64 { ple_threads().min(toks.len() / 16) } else { 1 };
        if nt <= 1 {
            self.fill(&sh, out);
        } else {
            let c = toks.len().div_ceil(nt);
            std::thread::scope(|s| {
                for (shc, oc) in sh.chunks(c).zip(out.chunks_mut(c * per)) {
                    s.spawn(move || self.fill(shc, oc));
                }
            });
        }
        [p2, p1]
    }

    /// sh[t] = [x_t, x_{t−1}, x_{t−2}]（EOS の扱いの後）の行を out [T][heads·dim] へ（out は sh と同じ語の範囲の切れ）
    fn fill(&self, sh: &[[i64; 3]], out: &mut [f32]) {
        let (hd, dim) = (self.heads(), self.dim);
        for (t, sh) in sh.iter().enumerate() {
            for ng in 2..=self.ngram {
                let mut mixed = sh[0].wrapping_mul(self.mult[0]);
                for q in 1..ng {
                    mixed ^= sh[q].wrapping_mul(self.mult[q]);
                }
                for h in 0..self.heads_per {
                    let hi = (ng - 2) * self.heads_per + h;
                    let id = mixed.rem_euclid(self.sizes[hi]) + self.offs[hi];
                    self.row(id as usize, &mut out[(t * hd + hi) * dim..(t * hd + hi + 1) * dim]);
                }
            }
        }
    }
}

fn ple_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("TACHYON_PLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1))
}

/// Qwen4 の作業場（tc 行。GEMV の x の下ごしらえは 32 行まで）
pub struct Q4Sc {
    pub r: DevBuf,    // f32 [tc][G·d] 残差 4 本
    pub hn: DevBuf,   // f32 [tc][G·d] 正規化した R
    pub hm: DevBuf,   // f32 [tc][G·d] up の出口（σ の前）
    pub hd: DevBuf,   // f32 [tc][lowrank]
    pub injraw: DevBuf, // f32 [tc][G]（W_inj·n。σ の前）
    pub g3ws: DevBuf, // g3 の決まった順の足し込みの作業場（この作業場の流れ専用）
    pub q8ws: DevBuf, // 細い GEMV（k を切れに分ける道）の部分和
    pub inj: DevBuf,  // f32 [tc][G]
    pub h16: DevBuf,  // f16 [tc][G·d]（GEMM の道の x）
    pub xpw: DevBuf,  // g3 の x の下ごしらえ（k = G·d、32 行）
    pub xpl: DevBuf,  // （k = lowrank）
    pub pe: DevBuf,   // f32 [tc][ple_dim] 引いた n-gram の埋め込み
    pub pk: DevBuf,   // f32 [tc][G·d]
    pub pv: DevBuf,   // f32 [tc][d]
    // QSA
    pub iqk: DevBuf,  // f32 [tc][(idx_h + 1)·idx_d] 索引の q・k（GEMV/GEMM の出口）
    pub qi: DevBuf,   // f32 [tc][idx_h][idx_d] 正規化・RoPE した q
    pub qsc: DevBuf,  // f32 [QSA_QB][gmax] 点数
    pub gmax: usize,
    pub sel: DevBuf,  // i32 [tc][sel_ld] 見る語
    pub sel_ld: usize,
    pub nsel: DevBuf, // i32 [tc]
    pub gp: DevBuf,   // i32 [4]（プレフィル: 塊の仕上げの p0・語数・生の k の輪の頭の行）
    pub krs: DevBuf,  // i32 [tc]（プレフィル: 生の k の輪の行。輪でなければ使わない）
    pub ones: DevBuf, // i32 [32] = 1
    pub iota: DevBuf, // i32 [32] = 0, 1, …
    pub part: DevBuf, // f32 デコードの split の部分
    pub gmask: DevBuf, // u32 [tc][qsa_masked_max()/128] 選んだ塊の印（マスクつきの密な Attention）
}

/// ゲートつき残差の down（出口 256＋4 行・k 8192）の GEMV の k の分け（warp）。既定 8（形から選ぶと 2 ブロック × 8 しか使わない）。TACHYON_HC_WK
pub fn hc_down_wk() -> i32 {
    static W: OnceLock<i32> = OnceLock::new();
    *W.get_or_init(|| std::env::var("TACHYON_HC_WK").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// プレフィルのゲートつき残差の up と混ぜを 1 本の GEMM で（M_HCMIX）。既定は切（TACHYON_HCMIX=1 で入る）。
/// 答えは前とビットまで同じだが、書き出しで hn を 4 本の飛び飛びに読むので GEMM が遅くなり、混ぜの kernel を消した分より重い
/// （GPU1・8 層・6000 語: GEMM 25.0 → 43.0ms・混ぜ 10.6 → 0、計 +7.5ms。12-04）
pub fn hcmix_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TACHYON_HCMIX").is_ok_and(|v| v == "1"))
}

/// デコードのゲートつき残差を 2 本＋前の 1 本で（down の部分和 → upmix）。TACHYON_HC_FUSE=0 で前の 4 本
pub fn hc_fuse() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TACHYON_HC_FUSE").map_or(true, |v| v != "0"))
}

/// 細い GEMV の部分和の置き場（切れ 8 × 8 行 × 264 出口 × 4 バイト）
pub const Q8WS: usize = 8 * 8 * 264 * 4;

/// 点数を一度に出す語の数（プレフィルはこの数ずつ）
pub const QSA_QB: usize = 64;
/// デコードのまばらな Attention の split の数
pub const QSA_NSPLIT: usize = 8;

/// プレフィル（64 語以上の塊）で、文脈がこの語数までなら QSA をマスクつきの密な Attention（Tensor Core）で。TACHYON_QSA_MASKED_MAX（既定 16,384。0 で使わない）。
/// 選び方は同じ（点数 → 上位 512 塊＋未完成の塊）。まばらな Attention は 1 語ごとに 2,051 語の K・V を読み直すので、短い文脈では
/// 密なまま計算した方が速い（qsacheck・GPU1・2048 語の塊: 文脈 2.6K まばら 4.1ms・密 0.7ms／8K 15.3・7.0／16K 14.0・13.5）
pub fn qsa_masked_max() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| std::env::var("TACHYON_QSA_MASKED_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16_384))
}

/// QSA の点数の置き場が扱う文脈の上限（語）。TACHYON_QSA_MAXCTX（既定 262,144）と set_qsa_maxctx（--qsa-maxctx・--ctx）の大きい方
pub fn qsa_maxctx() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    let e = *M.get_or_init(|| std::env::var("TACHYON_QSA_MAXCTX").ok().and_then(|v| v.parse().ok()).unwrap_or(262_144));
    e.max(QSA_MAXCTX_ARG.load(std::sync::atomic::Ordering::Relaxed))
}

static QSA_MAXCTX_ARG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// QSA の点数の置き場の文脈の上限を少なくとも n 語に（作業場を作る前に。q4-offload: 100 万語の段上げ）
pub fn set_qsa_maxctx(n: usize) {
    QSA_MAXCTX_ARG.fetch_max(n, std::sync::atomic::Ordering::Relaxed);
}

impl Q4Sc {
    pub fn new(cfg: &Config, q: &Q4Cfg, tc: usize) -> Q4Sc {
        let w = q.g * cfg.d;
        let xpb = |k: usize| unsafe { ffi::infer_g3_xprep_bytes(k as i32, GEMV_B_MAX as i32) } as usize;
        let pd = q.ple_dim.max(256);
        Q4Sc {
            r: DevBuf::new(tc * w * 4),
            hn: DevBuf::new(tc * w * 4),
            hm: DevBuf::new(tc * w * 4),
            hd: DevBuf::new(tc * q.lowrank * 4),
            injraw: DevBuf::new(tc * q.g * 4),
            q8ws: DevBuf::new(Q8WS),
            g3ws: {
                let b = DevBuf::new(unsafe { ffi::infer_g3_ws_bytes() } as usize);
                zero(b.ptr, b.len);
                b
            },
            inj: DevBuf::new(tc * q.g * 4),
            h16: DevBuf::new(tc * w * 2),
            xpw: DevBuf::new(xpb(w)),
            xpl: DevBuf::new(xpb(q.lowrank).max(xpb(pd))),
            pe: DevBuf::new(tc * pd * 4),
            pk: DevBuf::new(tc * w * 4),
            pv: DevBuf::new(tc * cfg.d * 4),
            iqk: DevBuf::new(tc * (q.idx_h + 1) * q.idx_d * 4),
            qi: DevBuf::new(tc * q.idx_h * q.idx_d * 4),
            qsc: DevBuf::new(QSA_QB * (qsa_maxctx() / q.idx_cr + 64) * 4),
            gmax: qsa_maxctx() / q.idx_cr + 64,
            sel: DevBuf::new(tc * (q.idx_budget + q.idx_cr - 1) * 4),
            sel_ld: q.idx_budget + q.idx_cr - 1,
            nsel: DevBuf::new(tc * 4),
            gp: DevBuf::new(16),
            krs: DevBuf::new(tc * 4),
            ones: DevBuf::from_i32(&[1i32; 32]),
            iota: DevBuf::from_i32(&(0..32).collect::<Vec<i32>>()),
            part: DevBuf::new((unsafe { infer_qsa_part_bytes(GEMV_B_MAX as i32, cfg.attn.h as i32, QSA_NSPLIT as i32) } as usize).max(16)),
            gmask: DevBuf::new(tc * qsa_masked_max().div_ceil(128) * 4),
        }
    }
    pub fn bytes(&self) -> usize {
        [&self.r, &self.hn, &self.hm, &self.hd, &self.injraw, &self.g3ws, &self.inj, &self.h16, &self.xpw, &self.xpl, &self.pe, &self.pk, &self.pv, &self.iqk, &self.qi,
         &self.qsc, &self.sel, &self.nsel, &self.part, &self.gmask]
            .iter()
            .map(|b| b.len)
            .sum()
    }
}

/// Qwen4 のモデル全体の物（最後の混ぜ・n-gram の表）
pub struct Q4Model {
    pub hc_out: HcW,
    pub table: Option<PleTable>,
}

/// PLE の表の置き場（HF の safetensors のあるフォルダ）: TACHYON_PLE_DIR
pub fn ple_dir() -> Option<String> {
    static D: OnceLock<Option<String>> = OnceLock::new();
    D.get_or_init(|| std::env::var("TACHYON_PLE_DIR").ok().filter(|s| !s.is_empty())).clone()
}

impl Loader {
    fn hc(&mut self, g: &gguf::Model, pre: &str, inj: bool) -> HcW {
        let (inj, inj32) = if inj {
            let tv = g.tensor(&format!("{pre}_inj.weight"));
            assert_eq!(tv.qtype, Some(QType::F32), "{pre}_inj は f32 のはず");
            let v: Vec<f32> = tv.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let _ = v;
            (None, Some(self.f32v(tv)))
        } else {
            (None, None)
        };
        HcW {
            norm: self.f32v(g.tensor(&format!("{pre}_norm.weight"))),
            down: q8_raw(self, g.tensor(&format!("{pre}_down.weight"))),
            up: q8_raw(self, g.tensor(&format!("{pre}_up.weight"))),
            inj,
            inj32,
        }
    }
}

/// 層 il の Qwen4 の重み
pub(super) fn load_layer(ld: &mut Loader, g: &gguf::Model, q: &Q4Cfg, il: usize, is_attn: bool) -> Q4LayerW {
    let b = format!("blk.{il}.");
    let ple = if il == q.ple_layer {
        Some(PleW {
            key: ld.mat(g.tensor(&format!("{b}ple_key.weight"))),
            value: ld.mat(g.tensor(&format!("{b}ple_value.weight"))),
            norm_key: ld.f32v(g.tensor(&format!("{b}ple_norm_key.weight"))),
            norm_query: ld.f32v(g.tensor(&format!("{b}ple_norm_query.weight"))),
            norm_conv: ld.f32v(g.tensor(&format!("{b}ple_norm_conv.weight"))),
            conv: ld.f32v(g.tensor(&format!("{b}ple_conv.weight"))),
        })
    } else {
        None
    };
    let idx = if is_attn {
        Some(IdxW {
            qk: ld.mat(g.tensor(&format!("{b}idx_qk.weight"))),
            q_norm: ld.f32v(g.tensor(&format!("{b}idx_q_norm.weight"))),
            k_norm: ld.f32v(g.tensor(&format!("{b}idx_k_norm.weight"))),
        })
    } else {
        None
    };
    Q4LayerW { hc_attn: ld.hc(g, &format!("{b}hc_attn"), true), hc_ffn: ld.hc(g, &format!("{b}hc_ffn"), true), ple, idx }
}

pub(super) fn load_model(ld: &mut Loader, g: &gguf::Model, q: &Q4Cfg, range: &std::ops::Range<usize>) -> Result<Q4Model, String> {
    check(unsafe { infer_gdn_set_gate(q.gate_sig as i32) }, "GDN のゲート");
    check(unsafe { infer_m_set_gate(q.gate_sig as i32) }, "GDN のゲート（1 歩）");
    let table = if range.contains(&q.ple_layer) {
        let dir = ple_dir().ok_or("Qwen4 の n-gram の表が要る: TACHYON_PLE_DIR（--ple-dir）に HF の safetensors の置き場か、詰め直した表の GGUF を")?;
        let t = PleTable::open(g, q.ple_layer, &dir)?;
        eprintln!("n-gram の表: {}", t.describe());
        Some(t)
    } else {
        None
    };
    Ok(Q4Model { hc_out: ld.hc(g, "hc_out", false), table })
}

impl Model {
    pub(crate) fn q4cfg(&self) -> Q4Cfg {
        self.cfg.q4.expect("Qwen4 の形")
    }

    /// y [t][n] = W x（f32）。GEMV なら x（f32 [t][k]）を xp に下ごしらえ、GEMM なら x16（f16 [t][k]・用意済み）を読む
    pub(crate) fn q4_mm(&self, m: &Mat, x: *const f32, x16: *const c_void, t: usize, y: *mut f32, gemm: bool, xp: &DevBuf, s: ffi::Stream) {
        if !gemm {
            assert!(t <= GEMV_B_MAX);
            check(unsafe { ffi::infer_g3_xprep(x, m.k as i32, t as i32, xp.ptr, s) }, "q4 xprep");
            check(unsafe { ffi::infer_g3_gemv(m.qt, m.buf.ptr, m.k as i32, m.n as i32, xp.ptr, y, t as i32, 0, 0, s) }, "q4 gemv");
        } else {
            let (ws, ns, yv) = ([m.buf.ptr as *const c_void], [m.n as i32], [y as *mut c_void]);
            check(
                unsafe {
                    kffi::infer_g3_gemm_ex(1, &m.qt, ws.as_ptr(), ns.as_ptr(), yv.as_ptr(), null(), m.k as i32, t as i32, x16, null(), m.k as i32, 0, -1, s)
                },
                "q4 gemm",
            );
        }
    }

    /// ゲートつき残差の前半: R [t][G·d]（行 r0 から）→ 入口 x（sc.xa、gemm なら sc.x16 にも）と inj（q4.inj）
    pub(crate) fn hc_pre(&self, w: &HcW, sc: &Scratch, r: *const f32, t: usize, gemm: bool, s: ffi::Stream) {
        self.hc_pre2(w, sc, r, t, gemm, false, s)
    }

    /// プレフィルの道で融かした前半（postnorm）を使えるか（TACHYON_POSTNORM=0 で前の 3 本）
    pub(crate) fn hc_postnorm_ok(&self, gemm: bool) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("TACHYON_POSTNORM").map_or(true, |v| v != "0"));
        let q = self.q4cfg();
        gemm && on && q.g <= 4 && self.cfg.d % 256 == 0 && q.g * self.cfg.d / 8 <= 1024
    }

    /// post なら前のブロックの後半（R += inj ⊗ sc.h）もここで（r は qs.r のとき）。GEMM の道では 1 本（postnorm）に融かす
    pub(crate) fn hc_pre2(&self, w: &HcW, sc: &Scratch, r: *const f32, t: usize, gemm: bool, post: bool, s: ffi::Stream) {
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let (d, g, lr) = (self.cfg.d, q.g, q.lowrank);
        let wd = g * d;
        let h16 = if gemm { qs.h16.ptr } else { null_mut() };
        let fused = self.hc_postnorm_ok(gemm) && r == qs.r.f32p() as *const f32;
        if fused {
            let o: *const f32 = if post { sc.h.f32p() } else { null() };
            let (wi, ir) = w.inj32.as_ref().map_or((null(), null_mut()), |m| (m.f32p() as *const f32, qs.injraw.f32p()));
            // inj（2σ(injraw/G)）もここで書く（混ぜを up の GEMM に融かすとき混ぜの kernel が無いため。融かさないときも同じ値）
            let injn = if wi.is_null() { null_mut() } else { qs.inj.f32p() };
            check(
                unsafe {
                    infer_q4_postnorm(qs.r.f32p(), o, d as i64, qs.inj.f32p(), w.norm.f32p(), g as i32, d as i32, t as i32, self.cfg.eps, qs.hn.f32p(), h16,
                                      wi, ir, injn, s)
                },
                "hc postnorm",
            );
        } else {
            if post {
                self.hc_post(sc, t, s);
            }
            check(unsafe { infer_q4_gnorm(r, wd as i64, w.norm.f32p(), g as i32, d as i32, t as i32, self.cfg.eps, qs.hn.f32p(), wd as i64, h16, s) },
                  "hc gnorm");
        }
        let injraw = if w.inj32.is_some() { qs.injraw.f32p() } else { null_mut() };
        if !gemm {
            // down（＋inj）: GGUF の並びの Q8_0 の細い GEMV。down の出口は silu(·/G) にして hd へ
            let (w2, n2) = w.inj32.as_ref().map_or((null(), 0), |m| (m.ptr as *const c_void, g as i32));
            check(
                unsafe {
                    infer_q8_gemv_ws(w.down.buf.ptr, lr as i32, w2, n2, wd as i32, qs.hn.f32p(), t as i32, 1, 1.0 / g as f32, qs.hd.f32p(), injraw, 1,
                                     qs.q8ws.ptr, qs.q8ws.len as i64, s)
                },
                "hc down",
            );
            check(unsafe { infer_q8_gemv(w.up.buf.ptr, wd as i32, null(), 0, lr as i32, qs.hd.f32p(), t as i32, 0, 1.0, qs.hm.f32p(), null_mut(), 0, s) },
                  "hc up");
        } else {
            // f16 に戻して GEMM（x は gnorm が書いた h16）
            let wq = sc.wdeq.ptr;
            check(unsafe { infer_q8_deq16(w.down.buf.ptr, lr as i32, wd as i32, wq, s) }, "hc down f16");
            let q16 = [Q_F16];
            let wsp = [wq as *const c_void];
            // 出口が 256 列と少ないので split-K（作業場 sc.gemm_ws。足りなければ分けない）
            check(
                unsafe {
                    ffi::infer_gemm(Q_F16, wq, wd as i32, lr as i32, t as i32, qs.h16.ptr, qs.hd.ptr, 0, sc.gemm_ws.ptr, sc.gemm_ws.len as i64, s)
                },
                "hc down（GEMM）",
            );
            if let Some(wi) = w.inj32.as_ref().filter(|_| !fused) {
                check(unsafe { infer_q4_inj_dot(qs.hn.f32p(), wi.f32p(), g as i32, d as i32, t as i32, qs.injraw.f32p(), s) }, "hc inj");
            }
            check(unsafe { infer_q4_silu_scale(qs.hd.f32p(), (t * lr) as i64, 1.0 / g as f32, h16, s) }, "hc silu");
            if fused && g == 4 && hcmix_on() {
                // up と混ぜを 1 本の GEMM で（重みの行を e·4 + s に並べ替えて戻し、書き出しで σ·hn を 4 本足す。hm は書かない）
                check(unsafe { infer_q8_deq16_perm(w.up.buf.ptr, g as i32, d as i32, lr as i32, wq, s) }, "hc up f16（並べ替え）");
                check(
                    unsafe { infer_gemm_hcmix(wq, lr as i32, g as i32, d as i32, t as i32, qs.h16.ptr, qs.hn.f32p(), sc.xa.f32p(), sc.x16.ptr, s) },
                    "hc up＋混ぜ（GEMM）",
                );
                return;
            }
            check(unsafe { infer_q8_deq16(w.up.buf.ptr, wd as i32, lr as i32, wq, s) }, "hc up f16");
            let (ns, ys) = ([wd as i32], [qs.hm.ptr]);
            check(unsafe { ffi::infer_gemm_multi(1, q16.as_ptr(), wsp.as_ptr(), ns.as_ptr(), ys.as_ptr(), lr as i32, t as i32, qs.h16.ptr, 0, -1, s) },
                  "hc up（GEMM）");
        }
        let x16 = if gemm { sc.x16.ptr } else { null_mut() };
        check(
            unsafe {
                infer_q4_hc_mix(qs.hn.f32p(), qs.hm.f32p(), injraw as *const f32, g as i32, d as i32, t as i32, sc.xa.f32p(), d as i64, x16, qs.inj.f32p(), s)
            },
            "hc mix",
        );
    }

    /// デコード（b 本・1 語ずつ）のゲートつき残差（融かした道）: pending なら前のブロックの後半（R += inj ⊗ sc.h）もここで。
    /// 出口: sc.xa（f32）・sc.xp_d（x の下ごしらえ）・inj。inj のある（ブロックが続く）ときは sc.h を 0 に
    pub(crate) fn hc_dec(&self, w: &HcW, sc: &Scratch, b: usize, pending: bool, s: ffi::Stream) {
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let (d, g, lr) = (self.cfg.d, q.g, q.lowrank);
        let wd = g * d;
        let o: *const f32 = if pending { sc.h.f32p() } else { null() };
        let injraw = if w.inj32.is_some() { qs.injraw.f32p() } else { null_mut() };
        check(
            unsafe {
                infer_q4d_postpre(qs.r.f32p(), o, d as i64, qs.inj.f32p(), w.norm.f32p(), g as i32, d as i32, self.cfg.eps, qs.hn.f32p(), null_mut(),
                                  b as i32, null_mut(), 0, null_mut(), s)
            },
            "hc postpre",
        );
        let (w2, n2) = w.inj32.as_ref().map_or((null(), 0), |m| (m.ptr as *const c_void, g as i32));
        if hc_fuse() && b <= 8 && g == 4 && lr == 256 && wd % 1024 == 0 {
            // 2 本: down の部分和 → upmix（部分和の足し・SiLU・up・混ぜ・下ごしらえ・h を 0・inj を 1 本で）。前の 4 本と同じ数（足し順も同じ）
            check(
                unsafe { infer_q8_gemv_part(w.down.buf.ptr, lr as i32, w2, n2, wd as i32, qs.hn.f32p(), b as i32, qs.q8ws.ptr, qs.q8ws.len as i64, s) },
                "hc down（部分和）",
            );
            let h = if w.inj32.is_some() { sc.h.f32p() } else { null_mut() };
            check(
                unsafe {
                    infer_q4d_upmix(qs.q8ws.f32p(), (wd / 1024) as i32, b as i32, lr as i32, n2, 1.0 / g as f32, w.up.buf.ptr, qs.hn.f32p(), g as i32,
                                    d as i32, sc.xa.f32p(), sc.xp_d.ptr, h, qs.inj.f32p(), s)
                },
                "hc upmix",
            );
            return;
        }
        check(
            unsafe {
                infer_q8_gemv_ws(w.down.buf.ptr, lr as i32, w2, n2, wd as i32, qs.hn.f32p(), b as i32, 1, 1.0 / g as f32, qs.hd.f32p(), injraw, 1,
                                 qs.q8ws.ptr, qs.q8ws.len as i64, s)
            },
            "hc down",
        );
        check(unsafe { infer_q8_gemv(w.up.buf.ptr, wd as i32, null(), 0, lr as i32, qs.hd.f32p(), b as i32, 0, 1.0, qs.hm.f32p(), null_mut(), 0, s) },
              "hc up");
        let h = if w.inj32.is_some() { sc.h.f32p() } else { null_mut() };
        check(
            unsafe {
                infer_q4d_mix2(qs.hn.f32p(), qs.hm.f32p(), injraw, g as i32, d as i32, sc.xa.f32p(), sc.xp_d.ptr, b as i32, h, qs.inj.f32p(), s)
            },
            "hc mix（デコード）",
        );
    }

    /// ゲートつき残差の後半: R += inj ⊗ sc.h（ブロックの出口）
    pub(crate) fn hc_post(&self, sc: &Scratch, t: usize, s: ffi::Stream) {
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let d = self.cfg.d;
        check(unsafe { infer_q4_hc_post(qs.r.f32p(), sc.h.f32p(), d as i64, qs.inj.f32p(), q.g as i32, d as i32, t as i32, s) }, "hc post");
    }

    /// PLE: 引いた埋め込み（qs.pe に置いてある [t][ple_dim]）から R に足す。st は列の畳み込みの状態 [G·d][9]
    pub(crate) fn ple_apply(&self, w: &PleW, sc: &Scratch, t: usize, gemm: bool, st: *mut f32, s: ffi::Stream) {
        self.ple_apply_ex(w, sc, t, gemm, st, null(), 0, s)
    }

    /// slots が null でなければ、行 b は列 slots[b] の 1 語（デコード）。状態は st + slots[b]·st_len
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_apply_ex(&self, w: &PleW, sc: &Scratch, t: usize, gemm: bool, st: *mut f32, slots: *const i32, st_len: usize, s: ffi::Stream) {
        let m = if slots.is_null() { PleMode::Prefill } else { PleMode::Decode { slots } };
        self.ple_apply_mode(w, sc, t, gemm, st, st_len, m, s)
    }

    /// PLE の 3 つの形: プレフィル（1 列・t 語・状態を進める）、デコード（t 列 × 1 語）、確かめ（nb 列 × tq 語・状態は進めず xn を控えへ）
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_apply_mode(&self, w: &PleW, sc: &Scratch, t: usize, gemm: bool, st: *mut f32, st_len: usize, mode: PleMode, s: ffi::Stream) {
        let slots = match mode {
            PleMode::Decode { slots } => slots,
            _ => null(),
        };
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let (d, g) = (self.cfg.d, q.g);
        let wd = g * d;
        if gemm {
            check(unsafe { kffi::infer_m_f32_to_f16(qs.pe.f32p(), (t * q.ple_dim) as i64, qs.h16.ptr, s) }, "ple f16");
        }
        self.q4_mm(&w.key, qs.pe.f32p(), qs.h16.ptr, t, qs.pk.f32p(), gemm, &qs.xpl, s);
        self.q4_mm(&w.value, qs.pe.f32p(), qs.h16.ptr, t, qs.pv.f32p(), gemm, &qs.xpl, s);
        check(unsafe { infer_q4_gnorm(qs.pk.f32p(), wd as i64, w.norm_key.f32p(), g as i32, d as i32, t as i32, self.cfg.eps, qs.pk.f32p(), wd as i64,
                                      null_mut(), s) }, "ple norm_key");
        check(unsafe { infer_q4_gnorm(qs.r.f32p(), wd as i64, w.norm_query.f32p(), g as i32, d as i32, t as i32, self.cfg.eps, qs.hn.f32p(),
                                      wd as i64, null_mut(), s) }, "ple norm_query");
        check(unsafe { infer_q4_ple_gate(qs.pk.f32p(), qs.hn.f32p(), qs.pv.f32p(), g as i32, d as i32, t as i32, qs.pk.f32p(), s) }, "ple gate");
        check(unsafe { infer_q4_gnorm(qs.pk.f32p(), wd as i64, w.norm_conv.f32p(), g as i32, d as i32, t as i32, self.cfg.eps, qs.hm.f32p(),
                                      wd as i64, null_mut(), s) }, "ple norm_conv");
        if let PleMode::Verify { slots, nb, tq, hist } = mode {
            check(
                unsafe {
                    infer_q4_ple_conv_v(qs.pk.f32p(), qs.hm.f32p(), w.conv.f32p(), st, st_len as i64, slots, wd as i32, q.ple_k as i32, q.ple_dil as i32,
                                        nb as i32, tq as i32, qs.r.f32p(), s)
                },
                "ple conv（確かめ）",
            );
            // 受け取った分の状態は確定で（xn の行を控えに）
            check(unsafe { kffi::cudaMemcpyAsync(hist.cast(), qs.hm.ptr, t * wd * 4, 3, s) }, "ple の控え");
        } else if slots.is_null() {
            check(
                unsafe {
                    infer_q4_ple_conv(qs.pk.f32p(), qs.hm.f32p(), w.conv.f32p(), st, wd as i32, q.ple_k as i32, q.ple_dil as i32, t as i32, qs.r.f32p(), s)
                },
                "ple conv",
            );
        } else {
            check(
                unsafe {
                    infer_q4_ple_conv_b(qs.pk.f32p(), qs.hm.f32p(), w.conv.f32p(), st, st_len as i64, slots, wd as i32, q.ple_k as i32, q.ple_dil as i32,
                                        t as i32, qs.r.f32p(), s)
                },
                "ple conv（何列か）",
            );
        }
    }
}

/// QSA の 1 回分の置き場と形（プレフィルは 1 列・デコードは B 列 1 語ずつ）
pub(crate) struct QsaArgs {
    /// 行の数（語）
    pub t: usize,
    /// 行ごとの位置・KV の行（頁 × 64 ＋ 頁の中）
    pub pos: *const i32,
    pub slot: *const i32,
    /// 頁表（列ごとに bt_ld）・行 → 列（null なら全部 列 0）
    pub bt: *const i32,
    pub bt_ld: usize,
    pub seq_of: *const i32,
    /// 塊の仕上げ: 列ごとの新しい語の頭・数、列の数、1 列の新しい塊の数の上限
    pub p0: *const i32,
    pub nt: *const i32,
    pub n_seq: usize,
    pub gnew: usize,
    /// この層の索引の置き場
    pub kr: *mut c_void,
    pub kc: *mut c_void,
    /// 生の k の輪（q4-offload）: 列ごとの輪の頭の行 [n_seq]（null なら頁ごとの置き場＝前と同じ）・塊の数・1 塊の行の数。
    /// 輪のとき slot は輪の行（Seq::ikr_row）
    pub rb: *const i32,
    pub r4: usize,
    pub na4: usize,
    /// 一番長い列の KV の長さ（語・この歩の後）
    pub max_kv: usize,
}

impl Model {
    /// 索引: q を正規化・RoPE して qs.qi へ、k を置き場へ、完成した塊を仕上げる（qs.iqk に索引の qk が入っていること）
    pub(crate) fn qsa_index(&self, w: &IdxW, sc: &Scratch, a: &QsaArgs, s: ffi::Stream) {
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let sh = self.cfg.attn;
        let ld = (q.idx_h + 1) * q.idx_d;
        check(
            unsafe {
                infer_qsa_index_prep(qs.iqk.f32p(), ld as i64, q.idx_h as i32, w.q_norm.f32p(), self.cfg.eps, a.pos, a.slot, sh.n_rot as i32, sh.theta,
                                     a.t as i32, qs.qi.f32p(), a.kr, s)
            },
            "qsa index",
        );
        check(
            unsafe {
                infer_qsa_groups2(a.p0, a.nt, a.n_seq as i32, a.bt, a.bt_ld as i32, a.gnew as i32, a.kr, w.k_norm.f32p(), self.cfg.eps, sh.n_rot as i32,
                                  sh.theta, a.kc, a.rb, a.r4 as i32, a.na4 as i32, s)
            },
            "qsa groups",
        );
    }

    /// まばらにするか（どれかの列の文脈が 予算 ＋ 塊 − 1 語を越えるとき。それ以下は全部を見るのと同じ）
    pub(crate) fn qsa_needed(&self, max_kv: usize) -> bool {
        let q = self.q4cfg();
        std::env::var("TACHYON_QSA_DENSE").map_or(true, |v| v != "1") && max_kv > q.idx_budget + q.idx_cr - 1
    }

    /// マスクつきの密な Attention にするか（プレフィルの 64 語以上の塊・文脈が qsa_masked_max 以下）
    pub(crate) fn qsa_masked(&self, t: usize, max_kv: usize) -> bool {
        t >= 64 && max_kv <= qsa_masked_max()
    }

    /// 点数 → 選び（塊の印 qs.gmask も）。印の行の幅（u32 の数）を返す
    pub(crate) fn qsa_mask(&self, sc: &Scratch, a: &QsaArgs, s: ffi::Stream) -> usize {
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let gmax = (a.max_kv / q.idx_cr).max(1);
        assert!(gmax <= qs.gmax, "QSA の点数の置き場（{} 塊）を越える文脈 {}", qs.gmax, a.max_kv);
        let ld = gmax.div_ceil(32);
        assert!(a.t * ld * 4 <= qs.gmask.len, "塊の印の置き場（{} 語 × {ld}）が足りない", a.t);
        check(unsafe { ffi::cudaMemsetAsync(qs.gmask.ptr, 0, a.t * ld * 4, s) }, "塊の印を 0 に");
        let kg = q.idx_budget / q.idx_cr;
        let mut r0 = 0;
        while r0 < a.t {
            let n = QSA_QB.min(a.t - r0);
            let so = if a.seq_of.is_null() { null() } else { unsafe { a.seq_of.add(r0) } };
            check(
                unsafe {
                    infer_qsa_scores(qs.qi.f32p().add(r0 * q.idx_h * q.idx_d), q.idx_h as i32, a.pos.add(r0), a.bt, a.bt_ld as i32, so, n as i32,
                                     gmax as i32, a.kc, qs.qsc.f32p(), gmax as i64, s)
                },
                "qsa scores",
            );
            check(
                unsafe {
                    infer_qsa_select_mask(qs.qsc.f32p(), gmax as i64, a.pos.add(r0), n as i32, kg as i32, qs.sel.ptr.cast::<i32>().add(r0 * qs.sel_ld),
                                          qs.sel_ld as i32, qs.nsel.ptr.cast::<i32>().add(r0), qs.gmask.ptr.cast::<u32>().add(r0 * ld), ld as i32, s)
                },
                "qsa select（印）",
            );
            r0 += n;
        }
        ld
    }

    /// まばらな Attention（点数 → 選び → 見る語だけの Attention）。p は普通の Attention に渡すはずだった物（q・gate・KV・out）
    pub(crate) fn qsa_attn(&self, sc: &Scratch, a: &QsaArgs, p: &attn::AttnParams, nsplit: usize, s: ffi::Stream) {
        let q = self.q4cfg();
        let qs = sc.q4.as_ref().unwrap();
        let gmax = (a.max_kv / q.idx_cr).max(1);
        assert!(gmax <= qs.gmax, "QSA の点数の置き場（{} 塊）を越える文脈 {}（TACHYON_QSA_MAXCTX を上げる）", qs.gmax, a.max_kv);
        let kg = q.idx_budget / q.idx_cr;
        let mut r0 = 0;
        while r0 < a.t {
            let n = QSA_QB.min(a.t - r0);
            let so = if a.seq_of.is_null() { null() } else { unsafe { a.seq_of.add(r0) } };
            check(
                unsafe {
                    infer_qsa_scores(qs.qi.f32p().add(r0 * q.idx_h * q.idx_d), q.idx_h as i32, a.pos.add(r0), a.bt, a.bt_ld as i32, so, n as i32,
                                     gmax as i32, a.kc, qs.qsc.f32p(), gmax as i64, s)
                },
                "qsa scores",
            );
            check(
                unsafe {
                    infer_qsa_select(qs.qsc.f32p(), gmax as i64, a.pos.add(r0), n as i32, kg as i32, qs.sel.ptr.cast::<i32>().add(r0 * qs.sel_ld),
                                     qs.sel_ld as i32, qs.nsel.ptr.cast::<i32>().add(r0), s)
                },
                "qsa select",
            );
            r0 += n;
        }
        let sh = self.cfg.attn;
        let (out, out16): (*mut f32, *mut c_void) = if p.out_f16 != 0 { (null_mut(), p.out) } else { (p.out.cast(), null_mut()) };
        check(
            unsafe {
                infer_qsa_attn(p.q, sh.h as i32, sh.hkv as i32, p.gate, p.gate_ld, p.kc, p.vc, p.ks, p.vs, p.kv8, a.bt, a.bt_ld as i32, a.seq_of,
                               qs.sel.ptr.cast(), qs.sel_ld as i32, qs.nsel.ptr.cast(), a.t as i32, nsplit as i32, qs.part.f32p(), out, out16, s)
            },
            "qsa attn",
        );
    }
}

/// PLE の形（ple_apply_mode）
#[derive(Clone, Copy)]
pub(crate) enum PleMode {
    Prefill,
    Decode { slots: *const i32 },
    Verify { slots: *const i32, nb: usize, tq: usize, hist: *mut f32 },
}

/// PLE の前の 2 語を toks だけ進める
pub fn ple_advance(prev: [u32; 2], toks: &[u32]) -> [u32; 2] {
    match toks.len() {
        0 => prev,
        1 => [prev[1], toks[0]],
        n => [toks[n - 2], toks[n - 1]],
    }
}

/// MTP などモデルの外から: GGUF のゲートつき残差の重み（pre は "blk.0.hc_attn" など）
pub fn hc_load(g: &gguf::Model, pre: &str, inj: bool) -> HcW {
    let mut ld = Loader { stage: DevBuf::new(16), bytes_gguf: 0, bytes_gpu: 0 };
    ld.hc(g, pre, inj)
}

/// ゲートつき残差の置き場（t ≤ 32 行。MTP 用）
pub struct HcBufs {
    pub hn: DevBuf,
    pub hm: DevBuf,
    pub hd: DevBuf,
    pub injraw: DevBuf,
    pub inj: DevBuf,
    pub ws: DevBuf,
}

impl HcBufs {
    pub fn new(g: usize, d: usize, lr: usize, rows: usize) -> HcBufs {
        HcBufs {
            hn: DevBuf::new(rows * g * d * 4),
            hm: DevBuf::new(rows * g * d * 4),
            hd: DevBuf::new(rows * lr * 4),
            injraw: DevBuf::new(rows * g * 4),
            inj: DevBuf::new(rows * g * 4),
            ws: DevBuf::new(Q8WS),
        }
    }
    pub fn bytes(&self) -> usize {
        self.hn.len + self.hm.len + self.hd.len + self.injraw.len + self.inj.len
    }
}

/// ゲートつき残差の前半（GEMV の道・t ≤ 32）: R [t][G·d] → x [t][d]（f32）と inj（b.inj）
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn hc_pre_raw(w: &HcW, g: usize, d: usize, lr: usize, eps: f32, r: *const f32, t: usize, b: &HcBufs, x: *mut f32, s: ffi::Stream) {
    let wd = g * d;
    check(unsafe { infer_q4_gnorm(r, wd as i64, w.norm.f32p(), g as i32, d as i32, t as i32, eps, b.hn.f32p(), wd as i64, null_mut(), s) }, "hc gnorm");
    let injraw = if w.inj32.is_some() { b.injraw.f32p() } else { null_mut() };
    let (w2, n2) = w.inj32.as_ref().map_or((null(), 0), |m| (m.ptr as *const c_void, g as i32));
    check(
        unsafe {
            infer_q8_gemv_ws(w.down.buf.ptr, lr as i32, w2, n2, wd as i32, b.hn.f32p(), t as i32, 1, 1.0 / g as f32, b.hd.f32p(), injraw, 1, b.ws.ptr,
                             b.ws.len as i64, s)
        },
        "hc down",
    );
    check(unsafe { infer_q8_gemv(w.up.buf.ptr, wd as i32, null(), 0, lr as i32, b.hd.f32p(), t as i32, 0, 1.0, b.hm.f32p(), null_mut(), 0, s) }, "hc up");
    check(
        unsafe { infer_q4_hc_mix(b.hn.f32p(), b.hm.f32p(), injraw as *const f32, g as i32, d as i32, t as i32, x, d as i64, null_mut(), b.inj.f32p(), s) },
        "hc mix",
    );
}

/// ゲートつき残差の後半: R += inj ⊗ o（o [t][d]）
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn hc_post_raw(r: *mut f32, o: *const f32, b: &HcBufs, g: usize, d: usize, t: usize, s: ffi::Stream) {
    check(unsafe { infer_q4_hc_post(r, o, d as i64, b.inj.f32p(), g as i32, d as i32, t as i32, s) }, "hc post");
}
