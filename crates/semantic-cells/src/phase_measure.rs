//! Phase-moment semantic state over a finite cyclic group.
//!
//! This is the differentiable hot representation of an element of the real
//! group algebra `R[C_N]`. A sparse scalar state
//!
//!     x = sum_j a_j delta[g_j]
//!
//! is observed through consecutive Fourier moments
//!
//!     M[k] = sum_j a_j exp(2 pi i k g_j / N).
//!
//! For vector-valued payloads, every `M[k]` is a complex value vector. Group
//! translation and convolution become pointwise phase multiplication. A state
//! with `S` distinct atoms has a C-finite moment sequence of generic order `S`;
//! `2S` consecutive moments are enough for exact sparse recovery in an exact
//! field backend. This module does not decode support in the neural hot path.

use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseAtom {
    pub point: u32,
    pub emphasis: f32,
}

/// `moments * value_width` complex scalars, stored as separate real/imaginary
/// planes. The semantic group address remains an exact integer; trigonometry is
/// only used to compile that address into the selected rotation planes.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseMeasureState {
    pub modulus: u32,
    pub moments: usize,
    pub value_width: usize,
    pub re: Vec<f32>,
    pub im: Vec<f32>,
}

impl PhaseMeasureState {
    pub fn zeros(modulus: u32, moments: usize, value_width: usize) -> Self {
        assert!(modulus > 0);
        assert!(moments > 0);
        assert!(value_width > 0);
        let scalars = moments * value_width;
        Self {
            modulus,
            moments,
            value_width,
            re: vec![0.0; scalars],
            im: vec![0.0; scalars],
        }
    }

    pub fn clear(&mut self) {
        self.re.fill(0.0);
        self.im.fill(0.0);
    }

    pub fn recurrent_scalars(&self) -> usize {
        2 * self.re.len()
    }

    /// Generic exact-recovery capacity of this moment budget. This is a
    /// representation contract, not a claim that every noisy float state is
    /// numerically decodable at the bound.
    pub fn max_exact_sparse_atoms(&self) -> usize {
        self.moments / 2
    }

    /// Add one exact group address carrying a real value vector.
    pub fn add_atom(&mut self, atom: PhaseAtom, value: &[f32]) {
        assert_eq!(value.len(), self.value_width);
        let point = atom.point % self.modulus;
        let theta = TAU * point as f32 / self.modulus as f32;
        let (base_im, base_re) = theta.sin_cos();
        let mut phase_re = 1.0f32;
        let mut phase_im = 0.0f32;

        for k in 0..self.moments {
            let row = k * self.value_width;
            for j in 0..self.value_width {
                let payload = atom.emphasis * value[j];
                self.re[row + j] += phase_re * payload;
                self.im[row + j] += phase_im * payload;
            }
            let next_re = phase_re * base_re - phase_im * base_im;
            let next_im = phase_re * base_im + phase_im * base_re;
            phase_re = next_re;
            phase_im = next_im;
        }
    }

    /// Translate every represented atom by `shift` in `C_N`.
    pub fn translate_in_place(&mut self, shift: u32) {
        let theta = TAU * (shift % self.modulus) as f32 / self.modulus as f32;
        let (base_im, base_re) = theta.sin_cos();
        let mut phase_re = 1.0f32;
        let mut phase_im = 0.0f32;

        for k in 0..self.moments {
            let row = k * self.value_width;
            for j in 0..self.value_width {
                let old_re = self.re[row + j];
                let old_im = self.im[row + j];
                self.re[row + j] = old_re * phase_re - old_im * phase_im;
                self.im[row + j] = old_re * phase_im + old_im * phase_re;
            }
            let next_re = phase_re * base_re - phase_im * base_im;
            let next_im = phase_re * base_im + phase_im * base_re;
            phase_re = next_re;
            phase_im = next_im;
        }
    }

    /// `self <- translate(self, shift) - self`.
    pub fn finite_difference_in_place(&mut self, shift: u32) {
        let old_re = self.re.clone();
        let old_im = self.im.clone();
        self.translate_in_place(shift);
        for i in 0..self.re.len() {
            self.re[i] -= old_re[i];
            self.im[i] -= old_im[i];
        }
    }

    /// Pointwise complex multiplication. For scalar measures this is exactly
    /// group-algebra convolution. For vector-valued states, call this only when
    /// channelwise binding is the intended algebra.
    pub fn bind_channelwise_in_place(&mut self, rhs: &Self) {
        assert_eq!(self.modulus, rhs.modulus);
        assert_eq!(self.moments, rhs.moments);
        assert_eq!(self.value_width, rhs.value_width);
        for i in 0..self.re.len() {
            let a_re = self.re[i];
            let a_im = self.im[i];
            let b_re = rhs.re[i];
            let b_im = rhs.im[i];
            self.re[i] = a_re * b_re - a_im * b_im;
            self.im[i] = a_re * b_im + a_im * b_re;
        }
    }

    /// Truncated inverse-Fourier correlation at an exact group point. This is a
    /// smooth neural read, not the optional exact sparse decoder.
    pub fn query(&self, point: u32, out: &mut [f32]) {
        assert_eq!(out.len(), 2 * self.value_width);
        out.fill(0.0);
        let theta = -TAU * (point % self.modulus) as f32 / self.modulus as f32;
        let (base_im, base_re) = theta.sin_cos();
        let mut phase_re = 1.0f32;
        let mut phase_im = 0.0f32;
        let scale = 1.0 / self.moments as f32;

        for k in 0..self.moments {
            let row = k * self.value_width;
            for j in 0..self.value_width {
                let z_re = self.re[row + j];
                let z_im = self.im[row + j];
                out[2 * j] += scale * (z_re * phase_re - z_im * phase_im);
                out[2 * j + 1] += scale * (z_re * phase_im + z_im * phase_re);
            }
            let next_re = phase_re * base_re - phase_im * base_im;
            let next_im = phase_re * base_im + phase_im * base_re;
            phase_re = next_re;
            phase_im = next_im;
        }
    }

    /// Parseval-style energy in the retained rotation planes. With all `N`
    /// moments this is `N` times the atom-basis L2 energy; with a selected bank
    /// it is a spectral coherence statistic rather than a complete norm.
    pub fn retained_energy(&self) -> f32 {
        self.re
            .iter()
            .zip(self.im.iter())
            .map(|(re, im)| re * re + im * im)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 2.0e-4 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn pure_bind_unbind_is_exact_up_to_float_roundoff() {
        let n = 1001;
        let k = 32;
        let mut x = PhaseMeasureState::zeros(n, k, 1);
        x.add_atom(PhaseAtom { point: 123, emphasis: 2.0 }, &[3.0]);

        let mut role = PhaseMeasureState::zeros(n, k, 1);
        role.add_atom(PhaseAtom { point: 77, emphasis: 1.0 }, &[1.0]);
        let mut inverse = PhaseMeasureState::zeros(n, k, 1);
        inverse.add_atom(PhaseAtom { point: n - 77, emphasis: 1.0 }, &[1.0]);

        let expected = x.clone();
        x.bind_channelwise_in_place(&role);
        x.bind_channelwise_in_place(&inverse);
        for i in 0..x.re.len() {
            assert!(close(x.re[i], expected.re[i]));
            assert!(close(x.im[i], expected.im[i]));
        }
    }

    #[test]
    fn translation_matches_reencoding() {
        let n = 1001;
        let k = 48;
        let mut moved = PhaseMeasureState::zeros(n, k, 2);
        moved.add_atom(PhaseAtom { point: 310, emphasis: 0.7 }, &[1.0, -2.0]);
        moved.translate_in_place(81);

        let mut expected = PhaseMeasureState::zeros(n, k, 2);
        expected.add_atom(PhaseAtom { point: 391, emphasis: 0.7 }, &[1.0, -2.0]);
        for i in 0..moved.re.len() {
            assert!(close(moved.re[i], expected.re[i]));
            assert!(close(moved.im[i], expected.im[i]));
        }
    }

    #[test]
    fn query_is_coherent_at_matching_point() {
        let n = 1001;
        let k = 64;
        let mut state = PhaseMeasureState::zeros(n, k, 1);
        state.add_atom(PhaseAtom { point: 91, emphasis: 2.0 }, &[3.0]);
        let mut out = [0.0f32; 2];
        state.query(91, &mut out);
        assert!(close(out[0], 6.0));
        assert!(close(out[1], 0.0));
    }
}
