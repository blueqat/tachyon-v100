//! Qwen4 のゲートつき残差のデコード（hc_dec）の前の 4 本（postpre・down の部分和＋fin・up・mix2）と、融かした 3 本
//! （postpre・down の部分和・upmix）を、乱数の重みで比べる（答えが同じか・CUDA Graph に取って 1 回あたりの時間）。GPU は数十 MB。
//!
//!   q4hccheck [B（既定 1）] [回数（既定 2000）]
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use tachyon_v100::cuda::{check, ffi, DevBuf};

type Stream = *mut c_void;
extern "C" {
    fn infer_q4d_postpre(r: *mut f32, o: *const f32, ldo: i64, inj: *const f32, w: *const f32, g: i32, d: i32, eps: f32, hn: *mut f32, xp: *mut c_void,
                         b: i32, hd: *mut f32, lr: i32, injraw: *mut f32, s: Stream) -> i32;
    fn infer_q8_gemv_ws(w1: *const c_void, n1: i32, w2: *const c_void, n2: i32, k: i32, x: *const f32, b: i32, oact: i32, os: f32, y1: *mut f32,
                        y2: *mut f32, w2_f32: i32, ws: *mut c_void, ws_bytes: i64, s: Stream) -> i32;
    fn infer_q8_gemv(w1: *const c_void, n1: i32, w2: *const c_void, n2: i32, k: i32, x: *const f32, b: i32, oact: i32, os: f32, y1: *mut f32,
                     y2: *mut f32, w2_f32: i32, s: Stream) -> i32;
    fn infer_q4d_mix2(n: *const f32, m: *const f32, injraw: *const f32, g: i32, d: i32, x: *mut f32, xp: *mut c_void, b: i32, h: *mut f32,
                      inj: *mut f32, s: Stream) -> i32;
    fn infer_q8_gemv_part(w1: *const c_void, n1: i32, w2: *const c_void, n2: i32, k: i32, x: *const f32, b: i32, ws: *mut c_void, ws_bytes: i64,
                          s: Stream) -> i32;
    fn infer_q4d_upmix(part: *const f32, nch: i32, b: i32, lr: i32, ninj: i32, os: f32, w_up: *const c_void, hn: *const f32, g: i32, d: i32,
                       x: *mut f32, xp: *mut c_void, h: *mut f32, inj: *mut f32, s: Stream) -> i32;
    fn infer_g3_xprep_bytes(k: i32, b: i32) -> i64;
    fn infer_g3_xprep(x: *const f32, k: i32, b: i32, xp: *mut c_void, s: Stream) -> i32;
    fn infer_moe_swiglu(g: *const f32, u: *const f32, total: i64, h: *mut f32, s: Stream) -> i32;
    fn infer_q4_swiglu_prep(g: *const f32, u: *const f32, n: i32, b: i32, xp: *mut c_void, s: Stream) -> i32;
    fn infer_q4_postnorm(r: *mut f32, o: *const f32, ldo: i64, inj: *const f32, w: *const f32, g: i32, d: i32, t: i32, eps: f32, hn: *mut f32,
                         h16: *mut c_void, winj: *const f32, injraw: *mut f32, s: Stream) -> i32;
    fn infer_q4_hc_post(r: *mut f32, o: *const f32, ldo: i64, inj: *const f32, g: i32, d: i32, t: i32, s: Stream) -> i32;
    fn infer_q4_gnorm(x: *const f32, ldx: i64, w: *const f32, g: i32, d: i32, t: i32, eps: f32, y: *mut f32, ldy: i64, y16: *mut c_void, s: Stream) -> i32;
    fn infer_q4_inj_dot(n: *const f32, winj: *const f32, g: i32, d: i32, t: i32, injraw: *mut f32, s: Stream) -> i32;
    fn cudaStreamCreateWithFlags(s: *mut Stream, flags: u32) -> i32;
    fn cudaStreamBeginCapture(s: Stream, mode: i32) -> i32;
    fn cudaStreamEndCapture(s: Stream, g: *mut *mut c_void) -> i32;
    fn cudaGraphInstantiateWithFlags(e: *mut *mut c_void, g: *mut c_void, flags: u64) -> i32;
    fn cudaGraphLaunch(e: *mut c_void, s: Stream) -> i32;
    fn cudaStreamSynchronize(s: Stream) -> i32;
}

/// 乱数（xorshift）
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Q8S の並び（int8 [n][k] の後ろに f16 の倍率 [n][k/32]）の乱数の重み
fn q8s(rng: &mut Rng, n: usize, k: usize, scale: f32) -> DevBuf {
    let mut b = vec![0u8; n * k + n * (k / 32) * 2];
    for v in b[..n * k].iter_mut() {
        *v = ((rng.f() * 127.0) as i8) as u8;
    }
    for i in 0..n * (k / 32) {
        let h = tachyon_v100::vision::f32_to_f16(scale * (0.5 + 0.5 * rng.f().abs()) / 127.0);
        b[n * k + 2 * i..n * k + 2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    DevBuf::from_bytes(&b)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let b: usize = a.get(1).map_or(1, |x| x.parse().unwrap());
    let iters: usize = a.get(2).map_or(2000, |x| x.parse().unwrap());
    let (g, d, lr) = (4usize, 2048usize, 256usize);
    let wd = g * d;
    check(unsafe { ffi::cudaSetDevice(0) }, "cudaSetDevice");
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let rv = |rng: &mut Rng, n: usize, s: f32| (0..n).map(|_| rng.f() * s).collect::<Vec<f32>>();
    let r0 = rv(&mut rng, b * wd, 1.0);
    let o0 = rv(&mut rng, b * d, 0.5);
    let inj0: Vec<f32> = (0..b * g).map(|_| 1.0 + 0.5 * rng.f()).collect();
    let normw: Vec<f32> = (0..wd).map(|_| 1.0 + 0.1 * rng.f()).collect();
    let down = q8s(&mut rng, lr, wd, 0.05);
    let inj32 = DevBuf::from_f32(&rv(&mut rng, g * wd, 0.02));
    let up = q8s(&mut rng, wd, lr, 0.2);
    let normw = DevBuf::from_f32(&normw);
    let xpb = unsafe { infer_g3_xprep_bytes(d as i32, 32) } as usize;
    // 2 組の状態（前の道・融かした道）
    struct St {
        r: DevBuf,
        o: DevBuf,
        inj: DevBuf,
        hn: DevBuf,
        hd: DevBuf,
        hm: DevBuf,
        injraw: DevBuf,
        xa: DevBuf,
        xp: DevBuf,
        h: DevBuf,
        ws: DevBuf,
    }
    let mk = || St {
        r: DevBuf::from_f32(&r0),
        o: DevBuf::from_f32(&o0),
        inj: DevBuf::from_f32(&inj0),
        hn: DevBuf::new(b * wd * 4),
        hd: DevBuf::new(b * lr * 4),
        hm: DevBuf::new(b * wd * 4),
        injraw: DevBuf::new(b * g * 4),
        xa: DevBuf::new(b * d * 4),
        xp: DevBuf::new(xpb),
        h: DevBuf::from_f32(&o0),
        ws: DevBuf::new(8 * 8 * 264 * 4),
    };
    let (s_old, s_new) = (mk(), mk());
    let mut st: Stream = null_mut();
    check(unsafe { cudaStreamCreateWithFlags(&mut st, 1) }, "stream");
    let eps = 1e-6f32;
    let old = |x: &St, s: Stream| unsafe {
        check(infer_q4d_postpre(x.r.f32p(), x.h.f32p(), d as i64, x.inj.f32p(), normw.f32p(), g as i32, d as i32, eps, x.hn.f32p(), null_mut(), b as i32,
                                x.hd.f32p(), lr as i32, x.injraw.f32p(), s), "postpre");
        check(infer_q8_gemv_ws(down.ptr, lr as i32, inj32.ptr, g as i32, wd as i32, x.hn.f32p(), b as i32, 1, 1.0 / g as f32, x.hd.f32p(), x.injraw.f32p(),
                               1, x.ws.ptr, x.ws.len as i64, s), "down");
        check(infer_q8_gemv(up.ptr, wd as i32, null(), 0, lr as i32, x.hd.f32p(), b as i32, 0, 1.0, x.hm.f32p(), null_mut(), 0, s), "up");
        check(infer_q4d_mix2(x.hn.f32p(), x.hm.f32p(), x.injraw.f32p(), g as i32, d as i32, x.xa.f32p(), x.xp.ptr, b as i32, x.h.f32p(), x.inj.f32p(), s),
              "mix2");
    };
    let new = |x: &St, s: Stream| unsafe {
        check(infer_q4d_postpre(x.r.f32p(), x.h.f32p(), d as i64, x.inj.f32p(), normw.f32p(), g as i32, d as i32, eps, x.hn.f32p(), null_mut(), b as i32,
                                x.hd.f32p(), lr as i32, x.injraw.f32p(), s), "postpre");
        check(infer_q8_gemv_part(down.ptr, lr as i32, inj32.ptr, g as i32, wd as i32, x.hn.f32p(), b as i32, x.ws.ptr, x.ws.len as i64, s), "part");
        check(infer_q4d_upmix(x.ws.f32p(), (wd / 1024) as i32, b as i32, lr as i32, g as i32, 1.0 / g as f32, up.ptr, x.hn.f32p(), g as i32, d as i32,
                              x.xa.f32p(), x.xp.ptr, x.h.f32p(), x.inj.f32p(), s), "upmix");
    };
    // 1 回ずつ流して比べる（h は 1 回目の o。両方とも同じ所から）
    old(&s_old, st);
    new(&s_new, st);
    check(unsafe { cudaStreamSynchronize(st) }, "sync");
    let cmp = |name: &str, x: &DevBuf, y: &DevBuf| {
        let (u, v) = (x.to_f32(), y.to_f32());
        let (mut md, mut mx, mut ne) = (0f32, 0f32, 0usize);
        for (p, q) in u.iter().zip(&v) {
            md = md.max((p - q).abs());
            mx = mx.max(p.abs());
            ne += (p.to_bits() != q.to_bits()) as usize;
        }
        println!("  {name:6}: 最大の差 {md:.3e}（値の最大 {mx:.3e}）・ビットの違う数 {ne}/{}", u.len());
    };
    println!("B = {b}: 答え");
    cmp("R", &s_old.r, &s_new.r);
    cmp("hn", &s_old.hn, &s_new.hn);
    cmp("x", &s_old.xa, &s_new.xa);
    cmp("inj", &s_old.inj, &s_new.inj);
    cmp("h", &s_old.h, &s_new.h);
    let (bo, bn) = (s_old.xp.to_bytes(), s_new.xp.to_bytes());
    let used = b * d * 4 + b * (d / 32) * 8;
    println!("  xp    : バイトの違う数 {}/{}", bo[..used].iter().zip(&bn[..used]).filter(|(p, q)| p != q).count(), used);
    // 共有の専門家の SiLU·up ＋ x の下ごしらえ（前の 2 本と 1 本）
    {
        let sff = 512usize;
        let gv = DevBuf::from_f32(&rv(&mut rng, b * sff, 3.0));
        let uv = DevBuf::from_f32(&rv(&mut rng, b * sff, 3.0));
        let hh = DevBuf::new(b * sff * 4);
        let xpb2 = unsafe { infer_g3_xprep_bytes(sff as i32, 32) } as usize;
        let (x1, x2) = (DevBuf::new(xpb2), DevBuf::new(xpb2));
        unsafe {
            check(infer_moe_swiglu(gv.f32p(), uv.f32p(), (b * sff) as i64, hh.f32p(), st), "swiglu");
            check(infer_g3_xprep(hh.f32p(), sff as i32, b as i32, x1.ptr, st), "xprep");
            check(infer_q4_swiglu_prep(gv.f32p(), uv.f32p(), sff as i32, b as i32, x2.ptr, st), "swiglu_prep");
            check(cudaStreamSynchronize(st), "sync");
        }
        let used = b * sff * 4 + b * (sff / 32) * 8;
        let (p, q) = (x1.to_bytes(), x2.to_bytes());
        println!("  共有の swiglu＋xprep: バイトの違う数 {}/{}", p[..used].iter().zip(&q[..used]).filter(|(a, b)| a != b).count(), used);
    }
    // プレフィルの前半（post＋gnorm＋inj_dot と postnorm）。T は 4 で割れない数も
    for tt in [37usize, 512] {
        let rr = rv(&mut rng, tt * wd, 1.0);
        let oo = rv(&mut rng, tt * d, 0.5);
        let ij: Vec<f32> = (0..tt * g).map(|_| 1.0 + 0.5 * rng.f()).collect();
        let (r1, r2) = (DevBuf::from_f32(&rr), DevBuf::from_f32(&rr));
        let (o1, ijd) = (DevBuf::from_f32(&oo), DevBuf::from_f32(&ij));
        let (hn1, hn2) = (DevBuf::new(tt * wd * 4), DevBuf::new(tt * wd * 4));
        let (h1, h2) = (DevBuf::new(tt * wd * 2), DevBuf::new(tt * wd * 2));
        let (ir1, ir2) = (DevBuf::new(tt * g * 4), DevBuf::new(tt * g * 4));
        unsafe {
            check(infer_q4_hc_post(r1.f32p(), o1.f32p(), d as i64, ijd.f32p(), g as i32, d as i32, tt as i32, st), "hc_post");
            check(infer_q4_gnorm(r1.f32p(), wd as i64, normw.f32p(), g as i32, d as i32, tt as i32, eps, hn1.f32p(), wd as i64, h1.ptr, st), "gnorm");
            check(infer_q4_inj_dot(hn1.f32p(), inj32.f32p(), g as i32, d as i32, tt as i32, ir1.f32p(), st), "inj_dot");
            check(infer_q4_postnorm(r2.f32p(), o1.f32p(), d as i64, ijd.f32p(), normw.f32p(), g as i32, d as i32, tt as i32, eps, hn2.f32p(), h2.ptr,
                                    inj32.f32p(), ir2.f32p(), st), "postnorm");
            check(cudaStreamSynchronize(st), "sync");
        }
        println!("  postnorm T={tt}:");
        cmp("R", &r1, &r2);
        cmp("hn", &hn1, &hn2);
        cmp("injraw", &ir1, &ir2);
    }
    // プレフィルの down の GEMM（[T][8192] → 256）: split-K なし（前）と自動の split-K
    if std::env::var("GEMMTEST").is_ok() {
        let tt = 2048usize;
        let x16 = DevBuf::from_bytes(&(0..tt * wd).flat_map(|_| tachyon_v100::vision::f32_to_f16(rng.f()).to_le_bytes()).collect::<Vec<u8>>());
        let w16 = DevBuf::from_bytes(&(0..lr * wd).flat_map(|_| tachyon_v100::vision::f32_to_f16(rng.f() * 0.02).to_le_bytes()).collect::<Vec<u8>>());
        let (y1, y2) = (DevBuf::new(tt * lr * 4), DevBuf::new(tt * lr * 4));
        let wsb = unsafe { ffi::infer_gemm_ws_bytes(wd as i32, lr as i32, tt as i32) } as usize;
        let gws = DevBuf::new(wsb.max(16));
        let q16 = [1i32];
        let wp = [w16.ptr as *const c_void];
        let ns = [lr as i32];
        let ys = [y1.ptr];
        let run1 = || unsafe { check(ffi::infer_gemm_multi(1, q16.as_ptr(), wp.as_ptr(), ns.as_ptr(), ys.as_ptr(), wd as i32, tt as i32, x16.ptr, 0, -1, st), "multi") };
        let run2 = || unsafe { check(ffi::infer_gemm(1, w16.ptr, wd as i32, lr as i32, tt as i32, x16.ptr, y2.ptr, 0, gws.ptr, gws.len as i64, st), "gemm") };
        run1();
        run2();
        check(unsafe { cudaStreamSynchronize(st) }, "sync");
        cmp("down", &y1, &y2);
        for (name, f) in [("split-K なし", &run1 as &dyn Fn()), ("自動の split-K", &run2 as &dyn Fn())] {
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                f();
            }
            check(unsafe { cudaStreamSynchronize(st) }, "sync");
            println!("  down GEMM {name}: {:.3} ms/回（作業場 {} MB）", t0.elapsed().as_secs_f64() * 1e3 / 50.0, wsb >> 20);
        }
    }
    // 時間（CUDA Graph に iters 回ぶん取って 1 回の平均）
    for (name, which) in [("前の 4 本", 0), ("融かした 3 本", 1)] {
        let x = if which == 0 { &s_old } else { &s_new };
        let mut gr = null_mut();
        let mut ex = null_mut();
        unsafe {
            check(cudaStreamBeginCapture(st, 2), "capture");
            for _ in 0..iters {
                if which == 0 { old(x, st) } else { new(x, st) }
            }
            check(cudaStreamEndCapture(st, &mut gr), "end capture");
            check(cudaGraphInstantiateWithFlags(&mut ex, gr, 0), "instantiate");
            check(cudaGraphLaunch(ex, st), "warm");
            check(cudaStreamSynchronize(st), "sync");
        }
        let t0 = std::time::Instant::now();
        unsafe {
            check(cudaGraphLaunch(ex, st), "launch");
            check(cudaStreamSynchronize(st), "sync");
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("  {name}: {us:.2} µs/回");
    }
}
