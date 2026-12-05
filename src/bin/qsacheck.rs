//! Qwen4 の QSA の Attention を 2 つの道で比べる: まばら（infer_qsa_attn・見る語の列 sel）と、マスクつきの密（infer_attn・塊の印 gmask）。
//! 乱数の Q・K・V・gate と、乱数の点数から上位 512 塊＋未完成の塊を選んだ同じ選びを両方に渡す。答えの差と時間（GPU1 で数十 MB）。
//!
//!   qsacheck [文脈 L（既定 8192）] [クエリの数 T（既定 2048。位置は L−T..L−1）] [回数（既定 5）]
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use tachyon_v100::attn::{self, AttnParams};
use tachyon_v100::cuda::{check, ffi, sync, DevBuf};

type Stream = *mut c_void;
extern "C" {
    fn infer_qsa_scores(qi: *const f32, h: i32, qpos: *const i32, bt: *const i32, bt_ld: i32, seq_of: *const i32, t: i32, gmax: i32, kc: *const c_void,
                        sc: *mut f32, sc_ld: i64, s: Stream) -> i32;
    fn infer_qsa_attn(q: *const c_void, h: i32, hkv: i32, gate: *const f32, gate_ld: i64, kc: *const c_void, vc: *const c_void, ks: *const f32,
                      vs: *const f32, kv8: i32, bt: *const i32, bt_ld: i32, seq_of: *const i32, sel: *const i32, sel_ld: i32, nsel: *const i32, t: i32,
                      nsplit: i32, part: *mut f32, out: *mut f32, out16: *mut c_void, s: Stream) -> i32;
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        ((self.u() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let l: usize = a.get(1).map_or(8192, |x| x.parse().unwrap());
    let t: usize = a.get(2).map_or(2048, |x| x.parse().unwrap());
    let reps: usize = a.get(3).map_or(5, |x| x.parse().unwrap());
    let (h, hkv, d, ps, kg) = (16usize, 2usize, 256usize, 64usize, 512usize);
    check(unsafe { ffi::cudaSetDevice(0) }, "cudaSetDevice");
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let n_pages = l.div_ceil(ps);
    let f16 = |x: f32| tachyon_v100::vision::f32_to_f16(x);
    let rand16 = |rng: &mut Rng, n: usize, s: f32| -> Vec<u8> { (0..n).flat_map(|_| f16(rng.f() * s).to_le_bytes()).collect() };
    let kc = DevBuf::from_bytes(&rand16(&mut rng, n_pages * hkv * ps * d, 1.0));
    let vc = DevBuf::from_bytes(&rand16(&mut rng, n_pages * hkv * ps * d, 1.0));
    let q = DevBuf::from_bytes(&rand16(&mut rng, t * h * d, 1.0));
    let gate_full: Vec<f32> = (0..t * h * 2 * d).map(|_| rng.f() * 2.0).collect();
    let gbuf = DevBuf::from_f32(&gate_full);
    let gate = unsafe { gbuf.f32p().add(d) };
    let bt: Vec<i32> = (0..n_pages as i32).collect();
    let bt = DevBuf::from_i32(&bt);
    // 選び（select_kernel と同じ形: 完成した塊 cg = (p+1)/4 から上位 kg（同点は番号の小さい方）を番号の順に・未完成の塊の語）
    let sel_ld = kg * 4 + 3;
    let gmax = l / 4;
    let ld = gmax.div_ceil(32);
    let mut sel = vec![-1i32; t * sel_ld];
    let mut nsel = vec![0i32; t];
    let mut gm = vec![0u32; t * ld];
    for ti in 0..t {
        let p = l - t + ti;
        let cg = (p + 1) / 4;
        let sc: Vec<u32> = (0..cg).map(|_| (rng.u() >> 40) as u32).collect();
        let mut idx: Vec<usize> = (0..cg).collect();
        if cg > kg {
            idx.sort_by(|&x, &y| sc[y].cmp(&sc[x]).then(x.cmp(&y)));
            idx.truncate(kg);
            idx.sort();
        }
        let mut n = 0;
        for &g in &idx {
            for r in 0..4 {
                sel[ti * sel_ld + n] = (4 * g + r) as i32;
                n += 1;
            }
            gm[ti * ld + g / 32] |= 1 << (g % 32);
        }
        for qp in 4 * cg..=p {
            sel[ti * sel_ld + n] = qp as i32;
            n += 1;
        }
        nsel[ti] = n as i32;
    }
    // SCORES=<file>: 索引の点数（乱数の qi・塊の k）を 64 語ずつ全部の語で出して file へ（TACHYON_QSA_SCORE2=0/1 で比べる）・時間
    if let Ok(path) = std::env::var("SCORES") {
        let ih = 4usize;
        let qi: Vec<f32> = (0..t * ih * 128).map(|_| rng.f() * 0.3).collect();
        let qi = DevBuf::from_f32(&qi);
        let kcg = DevBuf::from_bytes(&rand16(&mut rng, n_pages * (ps / 4) * 128, 0.3));
        let qpos: Vec<i32> = (0..t).map(|i| (l - t + i) as i32).collect();
        let qpos = DevBuf::from_i32(&qpos);
        let gmax = l / 4;
        let scb = DevBuf::new(64 * gmax * 4);
        let mut all = vec![];
        let t0 = std::time::Instant::now();
        for r0 in (0..t).step_by(64) {
            let n = 64.min(t - r0);
            unsafe {
                check(infer_qsa_scores(qi.f32p().add(r0 * ih * 128), ih as i32, qpos.ptr.cast::<i32>().add(r0), bt.ptr.cast(), n_pages as i32, null(), n as i32,
                                       gmax as i32, kcg.ptr, scb.f32p(), gmax as i64, null_mut()), "scores");
            }
            sync();
            all.extend_from_slice(&scb.to_f32()[..n * gmax]);
        }
        println!("点数: {} 語 × {gmax} 塊・{:.2} ms（写しを含む）", t, t0.elapsed().as_secs_f64() * 1e3);
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            for r0 in (0..t).step_by(64) {
                let n = 64.min(t - r0);
                unsafe {
                    check(infer_qsa_scores(qi.f32p().add(r0 * ih * 128), ih as i32, qpos.ptr.cast::<i32>().add(r0), bt.ptr.cast(), n_pages as i32, null(),
                                           n as i32, gmax as i32, kcg.ptr, scb.f32p(), gmax as i64, null_mut()), "scores");
                }
            }
        }
        sync();
        println!("  点数だけ: {:.3} ms/回（{} 語）", t1.elapsed().as_secs_f64() * 1e3 / reps as f64, t);
        std::fs::write(&path, all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        return;
    }
    let (seld, nseld, gmd) = (DevBuf::from_i32(&sel), DevBuf::from_i32(&nsel), DevBuf::from_bytes(&gm.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
    let out_s = DevBuf::new(t * h * d * 4);
    let out_d = DevBuf::new(t * h * d * 4);
    let qst = DevBuf::from_i32(&[0, t as i32]);
    let kvl = DevBuf::from_i32(&[l as i32]);
    let mut p = AttnParams {
        q: q.ptr,
        gate,
        gate_ld: (h * 2 * d) as i64,
        gate_hs: (2 * d) as i64,
        kc: kc.ptr,
        vc: vc.ptr,
        ks: null(),
        vs: null(),
        block_table: bt.ptr.cast(),
        q_start: qst.ptr.cast(),
        kv_len: kvl.ptr.cast(),
        out: out_d.ptr,
        ws: null_mut(),
        ws_bytes: 0,
        bt_ld: n_pages as i32,
        n_seq: 1,
        n_tok: t as i32,
        max_q_len: t as i32,
        h: h as i32,
        hkv: hkv as i32,
        kv8: 0,
        out_f16: 0,
        kv_chunk: -1,
        max_kv: l as i32,
        scale: 0.0,
        kv_len_host: null(),
        gmask: gmd.ptr.cast(),
        gmask_ld: ld as i32,
        gmask_pad: 0,
        kv_start: null(),
    };
    if std::env::var("NOMASK").is_ok() {
        p.gmask = null();
    }
    let ws = DevBuf::new(attn::ws_bytes(&p).max(16));
    p.ws = ws.f32p();
    p.ws_bytes = ws.len as i64;
    let sparse = || unsafe {
        check(infer_qsa_attn(q.ptr, h as i32, hkv as i32, gate, (h * 2 * d) as i64, kc.ptr, vc.ptr, null(), null(), 0, bt.ptr.cast(), n_pages as i32,
                             null(), seld.ptr.cast(), sel_ld as i32, nseld.ptr.cast(), t as i32, 1, null_mut(), out_s.f32p(), null_mut(), null_mut()), "qsa attn")
    };
    let dense = || attn::attn(&p, null_mut()).unwrap();
    sparse();
    dense();
    sync();
    let (u, v) = (out_s.to_f32(), out_d.to_f32());
    let (mut md, mut mx, mut se, mut ss) = (0f32, 0f32, 0f64, 0f64);
    for (x, y) in u.iter().zip(&v) {
        md = md.max((x - y).abs());
        mx = mx.max(x.abs());
        se += ((x - y) as f64).powi(2);
        ss += (*x as f64).powi(2);
    }
    println!("L {l}・T {t}: まばら と マスクつきの密 の差: 最大 {md:.3e}（値の最大 {mx:.3e}）・相対 RMS {:.3e}・split の幅 {}", (se / ss).sqrt(), attn::chunk(&p));
    for (name, f) in [("まばら", &sparse as &dyn Fn()), ("マスクつきの密", &dense as &dyn Fn())] {
        sync();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            f();
        }
        sync();
        println!("  {name}: {:.2} ms/回", t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
    }
}
