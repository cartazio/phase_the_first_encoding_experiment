//! Phase-addressed rational associative memory.
//!
//! This module is the finite-state operator distilled from the phase-memory
//! experiments. It deliberately keeps four concerns separate:
//!
//! - real finite-feature linear memory (`RealRationalMemory`),
//! - unconstrained complex bilinear memory (`ComplexRationalMemory`),
//! - amplitude-plus-unit-phase addressing (`PhaseRationalMemory`),
//! - a phase memory with a confidence-gated local overwrite path
//!   (`PhaseLocalHybrid`).
//!
//! The complex representation is not claimed to exceed paired-real
//! expressivity. A test below expands the complex contraction into the same
//! number of real state scalars. The useful restriction is the multiplicative
//! group law, unit-phase normalization, and the ability to absorb relative
//! positional phase into rational recurrence roots.

use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C32 {
    pub re: f32,
    pub im: f32,
}

impl C32 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    pub fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    pub fn polar(radius: f32, angle: f32) -> Self {
        Self {
            re: radius * angle.cos(),
            im: radius * angle.sin(),
        }
    }

    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    pub fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    pub fn scale(self, x: f32) -> Self {
        Self::new(self.re * x, self.im * x)
    }

    pub fn safe_unit(self, eps: f32) -> Self {
        self.scale((self.norm_sq() + eps * eps).sqrt().recip())
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    pub fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

fn read_interleaved(xs: &[f32], i: usize) -> C32 {
    C32::new(xs[2 * i], xs[2 * i + 1])
}

fn write_interleaved(xs: &mut [f32], i: usize, z: C32) {
    xs[2 * i] = z.re;
    xs[2 * i + 1] = z.im;
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// A real finite-feature rational memory. The caller supplies two query
/// contractions, one for each output channel. With the paired query maps
/// `[q_re, q_im]` and `[q_im, -q_re]`, this exactly expands the complex
/// contraction without increasing recurrent state when the recurrence roots
/// are real. General complex roots use the same scalar count with an explicit
/// 2-by-2 rotation on each paired state coordinate.
pub struct RealRationalMemory {
    pub address_width: usize,
    pub value_width: usize,
    pub modes: usize,
    pub decay: Vec<f32>,       // [mode, address]
    pub output_weight: Vec<f32>, // [mode]
    state: Vec<f32>,          // [mode, address, value]
}

impl RealRationalMemory {
    pub fn new(
        address_width: usize,
        value_width: usize,
        modes: usize,
        decay: Vec<f32>,
        output_weight: Vec<f32>,
    ) -> Self {
        assert_eq!(decay.len(), modes * address_width);
        assert_eq!(output_weight.len(), modes);
        Self {
            address_width,
            value_width,
            modes,
            decay,
            output_weight,
            state: vec![0.0; modes * address_width * value_width],
        }
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    pub fn recurrent_scalars(&self) -> usize {
        self.state.len()
    }

    pub fn advance_and_write(&mut self, key: &[f32], value: &[f32]) {
        assert_eq!(key.len(), self.address_width);
        assert_eq!(value.len(), self.value_width);
        for r in 0..self.modes {
            for a in 0..self.address_width {
                let lam = self.decay[r * self.address_width + a];
                let base = (r * self.address_width + a) * self.value_width;
                let ka = key[a];
                for j in 0..self.value_width {
                    self.state[base + j] = lam * self.state[base + j] + ka * value[j];
                }
            }
        }
    }

    /// Writes interleaved `(real, imag)` output pairs.
    pub fn read(&self, query_re: &[f32], query_im: &[f32], out: &mut [f32]) {
        assert_eq!(query_re.len(), self.address_width);
        assert_eq!(query_im.len(), self.address_width);
        assert_eq!(out.len(), 2 * self.value_width);
        out.fill(0.0);
        for r in 0..self.modes {
            let w = self.output_weight[r];
            for a in 0..self.address_width {
                let base = (r * self.address_width + a) * self.value_width;
                let qr = w * query_re[a];
                let qi = w * query_im[a];
                for j in 0..self.value_width {
                    let s = self.state[base + j];
                    out[2 * j] += qr * s;
                    out[2 * j + 1] += qi * s;
                }
            }
        }
    }
}

/// Unconstrained complex bilinear rational memory.
pub struct ComplexRationalMemory {
    pub key_width: usize,
    pub value_width: usize,
    pub modes: usize,
    pub eps: f32,
    pub normalize_address: bool,
    pub track_mass: bool,
    pub decay: Vec<C32>,         // [mode, key]
    pub output_weight: Vec<C32>, // [mode]
    state: Vec<C32>,             // [mode, key, value]
    count_state: Vec<C32>,       // optional [mode, key] coherent mass
}

impl ComplexRationalMemory {
    pub fn new(
        key_width: usize,
        value_width: usize,
        modes: usize,
        decay: Vec<C32>,
        output_weight: Vec<C32>,
        normalize_address: bool,
        track_mass: bool,
        eps: f32,
    ) -> Self {
        assert_eq!(decay.len(), modes * key_width);
        assert_eq!(output_weight.len(), modes);
        Self {
            key_width,
            value_width,
            modes,
            eps,
            normalize_address,
            track_mass,
            decay,
            output_weight,
            state: vec![C32::ZERO; modes * key_width * value_width],
            count_state: if track_mass {
                vec![C32::ZERO; modes * key_width]
            } else {
                Vec::new()
            },
        }
    }

    pub fn raw(
        key_width: usize,
        value_width: usize,
        decay: Vec<C32>,
        output_weight: Vec<C32>,
    ) -> Self {
        let modes = output_weight.len();
        Self::new(
            key_width,
            value_width,
            modes,
            decay,
            output_weight,
            false,
            false,
            1e-6,
        )
    }

    pub fn phase(
        key_width: usize,
        value_width: usize,
        decay: Vec<C32>,
        output_weight: Vec<C32>,
        eps: f32,
    ) -> Self {
        let modes = output_weight.len();
        Self::new(
            key_width,
            value_width,
            modes,
            decay,
            output_weight,
            true,
            false,
            eps,
        )
    }

    pub fn phase_with_mass(
        key_width: usize,
        value_width: usize,
        decay: Vec<C32>,
        output_weight: Vec<C32>,
        eps: f32,
    ) -> Self {
        let modes = output_weight.len();
        Self::new(
            key_width,
            value_width,
            modes,
            decay,
            output_weight,
            true,
            true,
            eps,
        )
    }

    pub fn reset(&mut self) {
        self.state.fill(C32::ZERO);
        self.count_state.fill(C32::ZERO);
    }

    pub fn recurrent_scalars(&self) -> usize {
        2 * (self.state.len() + self.count_state.len())
    }

    fn address(&self, xs: &[f32], a: usize) -> C32 {
        let z = read_interleaved(xs, a);
        if self.normalize_address {
            z.safe_unit(self.eps)
        } else {
            z
        }
    }

    pub fn advance_and_write(&mut self, key: &[f32], value: &[f32]) {
        assert_eq!(key.len(), 2 * self.key_width);
        assert_eq!(value.len(), self.value_width);
        for r in 0..self.modes {
            for a in 0..self.key_width {
                let lam = self.decay[r * self.key_width + a];
                let kbar = self.address(key, a).conj();
                let count_i = r * self.key_width + a;
                if self.track_mass {
                    self.count_state[count_i] = lam.mul(self.count_state[count_i]);
                    self.count_state[count_i].add_assign(kbar);
                }
                let base = count_i * self.value_width;
                for j in 0..self.value_width {
                    let mut s = lam.mul(self.state[base + j]);
                    s.add_assign(kbar.scale(value[j]));
                    self.state[base + j] = s;
                }
            }
        }
    }

    pub fn read_complex(&self, query: &[f32], out: &mut [f32]) {
        assert_eq!(query.len(), 2 * self.key_width);
        assert_eq!(out.len(), 2 * self.value_width);
        out.fill(0.0);
        for r in 0..self.modes {
            let wr = self.output_weight[r];
            for a in 0..self.key_width {
                let qa = self.address(query, a);
                let coefficient = wr.mul(qa);
                let base = (r * self.key_width + a) * self.value_width;
                for j in 0..self.value_width {
                    let z = coefficient.mul(self.state[base + j]);
                    out[2 * j] += z.re;
                    out[2 * j + 1] += z.im;
                }
            }
        }
    }

    pub fn read_mass(&self, query: &[f32]) -> C32 {
        assert!(self.track_mass, "mass read requires phase_with_mass");
        assert_eq!(query.len(), 2 * self.key_width);
        let mut mass = C32::ZERO;
        for r in 0..self.modes {
            let wr = self.output_weight[r];
            for a in 0..self.key_width {
                let q = self.address(query, a);
                mass.add_assign(wr.mul(q).mul(self.count_state[r * self.key_width + a]));
            }
        }
        mass
    }

    pub fn read_mass_normalized(&self, query: &[f32], out: &mut [f32]) {
        self.read_complex(query, out);
        let mass = self.read_mass(query);
        let inv = mass.conj().scale((mass.norm_sq() + self.eps * self.eps).recip());
        for j in 0..self.value_width {
            let z = read_interleaved(out, j).mul(inv);
            write_interleaved(out, j, z);
        }
    }
}

pub type PhaseRationalMemory = ComplexRationalMemory;

/// Long phase-addressed memory plus a suffix-local overwrite path.
pub struct PhaseLocalHybrid {
    pub global: PhaseRationalMemory,
    pub local_window: usize,
    pub recency_strength: f32,
    pub gate_slope: f32,
    pub gate_threshold: f32,
    local_keys: Vec<C32>, // [slot, key]
    local_values: Vec<f32>, // [slot, value]
    next_slot: usize,
    len: usize,
}

impl PhaseLocalHybrid {
    pub fn new(global: PhaseRationalMemory, local_window: usize) -> Self {
        assert!(global.track_mass, "PhaseLocalHybrid requires phase_with_mass");
        let key_width = global.key_width;
        let value_width = global.value_width;
        Self {
            global,
            local_window,
            recency_strength: 28.0,
            gate_slope: 12.0,
            gate_threshold: 0.65,
            local_keys: vec![C32::ZERO; local_window * key_width],
            local_values: vec![0.0; local_window * value_width],
            next_slot: 0,
            len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.global.reset();
        self.local_keys.fill(C32::ZERO);
        self.local_values.fill(0.0);
        self.next_slot = 0;
        self.len = 0;
    }

    pub fn recurrent_scalars(&self) -> usize {
        self.global.recurrent_scalars()
            + 2 * self.local_keys.len()
            + self.local_values.len()
    }

    pub fn advance_and_write(&mut self, key: &[f32], value: &[f32]) {
        self.global.advance_and_write(key, value);
        let slot = self.next_slot;
        for a in 0..self.global.key_width {
            self.local_keys[slot * self.global.key_width + a] =
                read_interleaved(key, a).safe_unit(self.global.eps);
        }
        self.local_values[slot * self.global.value_width..(slot + 1) * self.global.value_width]
            .copy_from_slice(value);
        self.next_slot = (self.next_slot + 1) % self.local_window;
        self.len = (self.len + 1).min(self.local_window);
    }

    fn chronological_slot(&self, rank: usize) -> usize {
        debug_assert!(rank < self.len);
        let oldest = if self.len < self.local_window {
            0
        } else {
            self.next_slot
        };
        (oldest + rank) % self.local_window
    }

    pub fn read(&self, query: &[f32], out: &mut [f32]) {
        assert_eq!(out.len(), 2 * self.global.value_width);
        if self.len == 0 {
            self.global.read_mass_normalized(query, out);
            return;
        }

        let mut global = vec![0.0f32; 2 * self.global.value_width];
        self.global.read_mass_normalized(query, &mut global);
        let q: Vec<C32> = (0..self.global.key_width)
            .map(|a| read_interleaved(query, a).safe_unit(self.global.eps))
            .collect();

        let mut alignment = vec![0.0f32; self.len];
        let mut score = vec![0.0f32; self.len];
        let denom = self.global.key_width as f32;
        for rank in 0..self.len {
            let slot = self.chronological_slot(rank);
            let mut s = 0.0f32;
            for a in 0..self.global.key_width {
                let k = self.local_keys[slot * self.global.key_width + a];
                s += q[a].mul(k.conj()).re;
            }
            alignment[rank] = s / denom;
            let recency = if self.len == 1 {
                0.0
            } else {
                -((self.len - 1 - rank) as f32) / ((self.len - 1) as f32)
            };
            score[rank] = alignment[rank] + self.recency_strength * recency;
        }

        let max_score = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weight_sum = 0.0f32;
        for x in &mut score {
            *x = (*x - max_score).exp();
            weight_sum += *x;
        }
        let inv_sum = weight_sum.recip();
        let mut local = vec![0.0f32; self.global.value_width];
        for (rank, &unnormalized) in score.iter().enumerate() {
            let slot = self.chronological_slot(rank);
            let w = unnormalized * inv_sum;
            for j in 0..self.global.value_width {
                local[j] += w * self.local_values[slot * self.global.value_width + j];
            }
        }

        let confidence = alignment.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let gate = sigmoid(self.gate_slope * (confidence - self.gate_threshold));
        for j in 0..self.global.value_width {
            out[2 * j] = (1.0 - gate) * global[2 * j] + gate * local[j];
            out[2 * j + 1] = (1.0 - gate) * global[2 * j + 1];
        }
    }
}

/// Build feature-specific roots that absorb a RoPE-like phase frequency:
/// `lambda[r] * exp(i * omega[a])`.
pub fn fuse_feature_phase(base_root: &[C32], omega: &[f32]) -> Vec<C32> {
    let mut out = Vec::with_capacity(base_root.len() * omega.len());
    for &root in base_root {
        for &w in omega {
            out.push(root.mul(C32::polar(1.0, w)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phase(theta: f32) -> [f32; 2] {
        [theta.cos(), theta.sin()]
    }

    #[test]
    fn explicit_real_pair_equals_complex_memory() {
        let d = 3;
        let v = 2;
        let k = [0.8, -0.2, -0.1, 0.7, 0.3, 0.4];
        let q = [-0.2, 0.9, 0.6, 0.1, -0.7, 0.5];
        let value = [1.25, -0.75];
        let decay_c = vec![C32::ONE; d];
        let mut cm = ComplexRationalMemory::raw(d, v, decay_c, vec![C32::ONE]);
        cm.advance_and_write(&k, &value);
        let mut yc = vec![0.0; 2 * v];
        cm.read_complex(&q, &mut yc);

        let mut rm = RealRationalMemory::new(2 * d, v, 1, vec![1.0; 2 * d], vec![1.0]);
        rm.advance_and_write(&k, &value);
        let mut q_re = vec![0.0; 2 * d];
        let mut q_im = vec![0.0; 2 * d];
        for a in 0..d {
            let qr = q[2 * a];
            let qi = q[2 * a + 1];
            q_re[2 * a] = qr;
            q_re[2 * a + 1] = qi;
            q_im[2 * a] = qi;
            q_im[2 * a + 1] = -qr;
        }
        let mut yr = vec![0.0; 2 * v];
        rm.read(&q_re, &q_im, &mut yr);
        for i in 0..yr.len() {
            assert!((yr[i] - yc[i]).abs() < 2e-6, "{}: {} != {}", i, yr[i], yc[i]);
        }
        assert_eq!(rm.recurrent_scalars(), 2 * d * v);
        assert_eq!(cm.state.len() * 2, 2 * d * v);
    }

    #[test]
    fn phase_address_is_invariant_to_positive_rescaling() {
        let d = 4;
        let mut a = PhaseRationalMemory::phase(
            d,
            1,
            vec![C32::ONE; d],
            vec![C32::new(1.0 / d as f32, 0.0)],
            1e-6,
        );
        let mut b = PhaseRationalMemory::phase(
            d,
            1,
            vec![C32::ONE; d],
            vec![C32::new(1.0 / d as f32, 0.0)],
            1e-6,
        );
        let mut k = vec![0.0; 2 * d];
        let mut ks = vec![0.0; 2 * d];
        let mut q = vec![0.0; 2 * d];
        let mut qs = vec![0.0; 2 * d];
        for i in 0..d {
            let kp = phase(0.2 + i as f32 * 0.7);
            let qp = phase(-0.4 + i as f32 * 0.3);
            k[2 * i] = kp[0];
            k[2 * i + 1] = kp[1];
            q[2 * i] = qp[0];
            q[2 * i + 1] = qp[1];
            let sk = 0.2 + i as f32;
            let sq = 2.5 + 0.5 * i as f32;
            ks[2 * i] = sk * kp[0];
            ks[2 * i + 1] = sk * kp[1];
            qs[2 * i] = sq * qp[0];
            qs[2 * i + 1] = sq * qp[1];
        }
        a.advance_and_write(&k, &[1.7]);
        b.advance_and_write(&ks, &[1.7]);
        let mut ya = [0.0; 2];
        let mut yb = [0.0; 2];
        a.read_complex(&q, &mut ya);
        b.read_complex(&qs, &mut yb);
        assert!((ya[0] - yb[0]).abs() < 2e-5);
        assert!((ya[1] - yb[1]).abs() < 2e-5);
    }

    #[test]
    fn hybrid_returns_latest_overwrite() {
        let d = 8;
        let global = PhaseRationalMemory::phase_with_mass(
            d,
            3,
            vec![C32::ONE; d],
            vec![C32::new(1.0 / d as f32, 0.0)],
            1e-6,
        );
        let mut h = PhaseLocalHybrid::new(global, 4);
        let mut key = vec![0.0; 2 * d];
        for a in 0..d {
            let p = phase(0.31 * a as f32);
            key[2 * a] = p[0];
            key[2 * a + 1] = p[1];
        }
        for value in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            h.advance_and_write(&key, &value);
        }
        let mut out = vec![0.0; 6];
        h.read(&key, &mut out);
        assert!(out[4] > 0.99, "latest component {}", out[4]);
        assert!(out[0].abs() < 0.01 && out[2].abs() < 0.01);
    }

    #[test]
    fn fused_root_matches_explicit_phase() {
        let base = [C32::polar(0.97, 0.21)];
        let omega = [0.0, PI / 7.0, -PI / 5.0];
        let fused = fuse_feature_phase(&base, &omega);
        for (i, &w) in omega.iter().enumerate() {
            let expected = base[0].mul(C32::polar(1.0, w));
            assert!((fused[i].re - expected.re).abs() < 1e-7);
            assert!((fused[i].im - expected.im).abs() < 1e-7);
        }
    }
}
