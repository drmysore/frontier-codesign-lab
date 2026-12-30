//! Bit-accurate OCP MXFP4 (E2M1+E8M0/32), NVIDIA NVFP4 (E2M1+E4M3FN/16+FP32),
//! FP8 E4M3FN, fast Walsh-Hadamard transform (WHT) outlier rotation, and
//! differential accumulator overflow fuzzing.

pub const E2M1_MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
pub const E2M1_MAGS_X2: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

/// Deterministic SplitMix64 PRNG for reproducible fuzzing across platforms.
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn next_f32_uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Box-Muller approximate standard normal.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32_uniform().max(1e-7);
        let u2 = self.next_f32_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

pub fn encode_e2m1(val: f32) -> u8 {
    let sign = if val.is_sign_negative() { 0x8u8 } else { 0u8 };
    let mag = val.abs();
    let mut best_idx = 0u8;
    let mut best_err = f32::INFINITY;
    for (i, &cand) in E2M1_MAGS.iter().enumerate() {
        let err = (mag - cand).abs();
        // Ties break toward even code index (LSB == 0).
        if err < best_err || ((err - best_err).abs() < 1e-12 && (i & 1) == 0 && (best_idx & 1) == 1)
        {
            best_err = err;
            best_idx = i as u8;
        }
    }
    sign | best_idx
}

pub fn decode_e2m1(code: u8) -> f32 {
    let mag = E2M1_MAGS[(code & 0x7) as usize];
    if (code & 0x8) != 0 { -mag } else { mag }
}

pub fn decode_e2m1_x2(code: u8) -> i32 {
    let mag = E2M1_MAGS_X2[(code & 0x7) as usize];
    if (code & 0x8) != 0 { -mag } else { mag }
}

/// Encode positive scale as OCP E8M0 exponent (2^(code - 127)).
pub fn encode_e8m0(scale: f32) -> u8 {
    if !scale.is_finite() || scale <= 0.0 {
        return 127;
    }
    let exp = scale.log2().ceil() as i32;
    (exp + 127).clamp(0, 254) as u8
}

pub fn decode_e8m0(code: u8) -> f32 {
    2.0f32.powi((code as i32) - 127)
}

/// Encode float into FP8 E4M3FN (bias 7, max finite 448.0, no Inf).
pub fn encode_e4m3fn(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = val.abs().min(448.0);
    if mag == 0.0 {
        return sign;
    }
    // Search finite E4M3FN encodings (0x00..=0x7e) for deterministic nearest-even.
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7e {
        let cand = decode_e4m3fn(code);
        let err = (mag - cand).abs();
        if err < best_err || ((err - best_err).abs() < 1e-12 && (code & 1) == 0 && (best_code & 1) == 1)
        {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

pub fn decode_e4m3fn(code: u8) -> f32 {
    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((code >> 3) & 0x0f) as i32;
    let mant = (code & 0x07) as i32;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

/// Quantize-dequantize OCP MXFP4 (block size 32, E8M0 power-of-2 shared scale).
pub fn quant_dequant_mxfp4(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (block_idx, chunk) in x.chunks(32).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s_code = encode_e8m0(amax / 6.0);
        let s = decode_e8m0(s_code);
        for (i, &v) in chunk.iter().enumerate() {
            let q = encode_e2m1(if s > 0.0 { v / s } else { 0.0 });
            out[block_idx * 32 + i] = decode_e2m1(q) * s;
        }
    }
    out
}

/// Quantize-dequantize NVIDIA NVFP4 (block size 16, E4M3FN sub-block scale + FP32 tensor scale).
pub fn quant_dequant_nvfp4(x: &[f32]) -> Vec<f32> {
    let global_amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if global_amax == 0.0 {
        return vec![0.0f32; x.len()];
    }
    let global_scale = global_amax / (6.0 * 448.0);
    let mut out = vec![0.0f32; x.len()];
    for (block_idx, chunk) in x.chunks(16).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let sub_target = (amax / 6.0) / global_scale;
        let sub_code = encode_e4m3fn(sub_target);
        let s = (decode_e4m3fn(sub_code) * global_scale).max(1e-12);
        for (i, &v) in chunk.iter().enumerate() {
            let q = encode_e2m1(v / s);
            out[block_idx * 16 + i] = decode_e2m1(q) * s;
        }
    }
    out
}

/// Orthonormal Fast Walsh-Hadamard Transform (power-of-two length).
pub fn fwht_in_place(v: &mut [f32]) {
    let n = v.len();
    assert!(n.is_power_of_two() && n > 0, "FWHT length must be power of two");
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..(i + h) {
                let x = v[j];
                let y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv_sqrt_n;
    }
}

/// Randomized Hadamard-rotated MXFP4 (QuIP#/SpinQuant/Hadamard-GPTQ principle).
pub fn quant_dequant_hadamard_mxfp4(x: &[f32], signs: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), signs.len());
    let mut rot = vec![0.0f32; x.len()];
    for (i, (&v, &s)) in x.iter().zip(signs.iter()).enumerate() {
        rot[i] = v * s;
    }
    for chunk in rot.chunks_mut(32) {
        fwht_in_place(chunk);
    }
    let mut q = quant_dequant_mxfp4(&rot);
    for chunk in q.chunks_mut(32) {
        fwht_in_place(chunk);
    }
    for (i, &s) in signs.iter().enumerate() {
        q[i] *= s;
    }
    q
}

pub fn sqnr_db(reference: &[f32], approx: &[f32]) -> f32 {
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        sig += (r as f64) * (r as f64);
        let d = (r as f64) - (a as f64);
        noise += d * d;
    }
    if noise == 0.0 {
        return 120.0;
    }
    (10.0 * (sig / noise).log10()) as f32
}

#[derive(Debug, Clone)]
pub struct FuzzReport {
    pub total_vectors: usize,
    pub clean_mismatches_14b: usize,
    pub wraparounds_13b: usize,
    pub max_abs_acc_x4: i32,
    pub first_wrap_true: i32,
    pub first_wrap_13b: i32,
}

/// Differential fuzzing of 32-lane E2M1 integer dot-product PE (exact 14-bit vs buggy 13-bit).
pub fn fuzz_dot32_accumulator(n_vectors: usize) -> FuzzReport {
    let mut rng = Rng(0xC0DE_51C0_2026_u64);
    let mut clean_mismatches_14b = 0;
    let mut wraparounds_13b = 0;
    let mut max_abs_acc_x4 = 0;
    let mut first_wrap_true = 0;
    let mut first_wrap_13b = 0;

    for i in 0..n_vectors {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        // Include adversarial corner cases on first 6 vectors (all +6*+6, -6*+6, etc.).
        if i < 6 {
            let ca = if i % 2 == 0 { 0x07 } else { 0x0f };
            let cb = if i < 3 { 0x07 } else { 0x0f };
            a.fill(ca);
            b.fill(cb);
        } else {
            for k in 0..32 {
                a[k] = (rng.next_u64() & 0x0f) as u8;
                b[k] = (rng.next_u64() & 0x0f) as u8;
            }
        }
        let mut exact_f64 = 0.0f64;
        let mut acc14: i32 = 0;
        for k in 0..32 {
            let xa = decode_e2m1(a[k]) as f64;
            let xb = decode_e2m1(b[k]) as f64;
            exact_f64 += xa * xb;
            let prod_x4 = decode_e2m1_x2(a[k]) * decode_e2m1_x2(b[k]);
            acc14 += prod_x4;
        }
        // 14-bit signed range check [-8192, 8191]
        if (acc14 as f64) != exact_f64 * 4.0 || acc14 < -8192 || acc14 > 8191 {
            clean_mismatches_14b += 1;
        }
        max_abs_acc_x4 = max_abs_acc_x4.max(acc14.abs());
        // Simulate buggy 13-bit signed wraparound [-4096, 4095]
        let wrapped_13b = ((acc14 << 19) >> 19) as i32;
        if wrapped_13b != acc14 {
            if wraparounds_13b == 0 {
                first_wrap_true = acc14;
                first_wrap_13b = wrapped_13b;
            }
            wraparounds_13b += 1;
        }
    }

    FuzzReport {
        total_vectors: n_vectors,
        clean_mismatches_14b,
        wraparounds_13b,
        max_abs_acc_x4,
        first_wrap_true,
        first_wrap_13b,
    }
}

#[derive(Debug, Clone)]
pub struct QuantBenchReport {
    pub gaussian_mxfp4_sqnr_db: f32,
    pub gaussian_nvfp4_sqnr_db: f32,
    pub gaussian_wht_mxfp4_sqnr_db: f32,
    pub outlier_mxfp4_sqnr_db: f32,
    pub outlier_nvfp4_sqnr_db: f32,
    pub outlier_wht_mxfp4_sqnr_db: f32,
    pub fuzz: FuzzReport,
}

pub fn run_quant_benchmarks() -> QuantBenchReport {
    let n = 4096;
    let mut rng = Rng(20261230_u64);
    let gauss: Vec<f32> = (0..n).map(|_| rng.next_normal()).collect();
    let mut outlier = gauss.clone();
    // Heavy-tailed channel outlier (12x spike once per 32-element block)
    for blk in 0..(n / 32) {
        outlier[blk * 32 + 3] = if blk % 2 == 0 { 18.0 } else { -18.0 };
    }
    let signs: Vec<f32> = (0..n)
        .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
        .collect();

    QuantBenchReport {
        gaussian_mxfp4_sqnr_db: sqnr_db(&gauss, &quant_dequant_mxfp4(&gauss)),
        gaussian_nvfp4_sqnr_db: sqnr_db(&gauss, &quant_dequant_nvfp4(&gauss)),
        gaussian_wht_mxfp4_sqnr_db: sqnr_db(&gauss, &quant_dequant_hadamard_mxfp4(&gauss, &signs)),
        outlier_mxfp4_sqnr_db: sqnr_db(&outlier, &quant_dequant_mxfp4(&outlier)),
        outlier_nvfp4_sqnr_db: sqnr_db(&outlier, &quant_dequant_nvfp4(&outlier)),
        outlier_wht_mxfp4_sqnr_db: sqnr_db(&outlier, &quant_dequant_hadamard_mxfp4(&outlier, &signs)),
        fuzz: fuzz_dot32_accumulator(65_536),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_roundtrip_all_16_codes() {
        for code in 0u8..16 {
            let v = decode_e2m1(code);
            let rec = encode_e2m1(v);
            assert_eq!(decode_e2m1(rec), v);
        }
    }

    #[test]
    fn e4m3fn_key_values() {
        assert_eq!(decode_e4m3fn(0x7e), 448.0);
        assert_eq!(decode_e4m3fn(0x01), 2.0f32.powi(-9));
        assert!(decode_e4m3fn(0x7f).is_nan());
    }

    #[test]
    fn fwht_is_involution() {
        let orig: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let mut x = orig.clone();
        fwht_in_place(&mut x);
        fwht_in_place(&mut x);
        for (a, b) in orig.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn fuzz_catches_13bit_overflow_not_14bit() {
        let rep = fuzz_dot32_accumulator(10_000);
        assert_eq!(rep.clean_mismatches_14b, 0);
        assert_eq!(rep.max_abs_acc_x4, 4608);
        assert!(rep.wraparounds_13b > 0);
    }

    #[test]
    fn nvfp4_and_hadamard_beat_naive_mxfp4_on_outliers() {
        let rep = run_quant_benchmarks();
        assert!(rep.outlier_nvfp4_sqnr_db > rep.outlier_mxfp4_sqnr_db);
        assert!(rep.outlier_wht_mxfp4_sqnr_db > rep.outlier_mxfp4_sqnr_db);
    }
}
