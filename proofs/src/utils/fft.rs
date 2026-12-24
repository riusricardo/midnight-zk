/*
 * Copyright (C) 2026 Midnight Contributors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

//! GPU-aware FFTs: the transforms of [`FftDomain`](crate::poly::FftDomain).
//!
//! Each function routes to the GPU NTT when the field is the BLS12-381 scalar
//! field `Fq` and the routing rule sends the size there (`MIDNIGHT_DEVICE`
//! and the calibrated NTT crossover), and otherwise runs midnight-curves' CPU
//! transform with the domain's cached twiddles, exactly as upstream does. A
//! transform routed to the GPU completes there or fails the proof: these
//! functions return nothing, so the failure leaves through
//! [`crate::gpu_accel::fail`] and the prover's public entries return it; the
//! CPU transform never runs in the GPU's place. The GPU domain always uses the
//! canonical root of the transform's size, which is the root these twiddles
//! are powers of.

use ff::PrimeField;
use midnight_curves::fft::{best_fft_with_twiddles, fft_coeff_to_extended};

use super::arithmetic::parallelize;

/// Forward transform (coefficients to evaluations) of `a`, of size `2^log_n`.
/// `twiddles` are the powers of the `2^log_n`-th root of unity
/// ([`compute_twiddles`](midnight_curves::fft::compute_twiddles)).
pub fn forward<F: PrimeField>(a: &mut [F], twiddles: &[F], log_n: u32) {
    // cpu: routed
    let cpu = |a: &mut [F]| best_fft_with_twiddles(a, twiddles, log_n);
    #[cfg(feature = "gpu")]
    crate::gpu_accel::dispatch_ntt_inplace(
        a,
        crate::gpu_accel::backend::ntt::forward_ntt_inplace_auto,
        cpu,
    )
    .unwrap_or_else(|e| crate::gpu_accel::fail(e));
    #[cfg(not(feature = "gpu"))]
    cpu(a);
}

/// Inverse transform (evaluations to coefficients) of `a`, of size `2^log_n`:
/// the forward transform with the inverse root's `twiddles`, scaled by
/// `divisor`, which must be `1 / 2^log_n` (the GPU inverse NTT applies that
/// scaling itself).
pub fn inverse<F: PrimeField>(a: &mut [F], twiddles: &[F], log_n: u32, divisor: F) {
    debug_assert!(divisor * F::from(a.len() as u64) == F::ONE);
    let cpu = |a: &mut [F]| {
        // cpu: routed
        best_fft_with_twiddles(a, twiddles, log_n);
        parallelize(a, |a, _| {
            for a in a {
                *a *= &divisor;
            }
        });
    };
    #[cfg(feature = "gpu")]
    crate::gpu_accel::dispatch_ntt_inplace(
        a,
        crate::gpu_accel::backend::ntt::inverse_ntt_inplace_auto,
        cpu,
    )
    .unwrap_or_else(|e| crate::gpu_accel::fail(e));
    #[cfg(not(feature = "gpu"))]
    cpu(a);
}

/// Forward transform of `a`, of size `2^log_n`, whose values past the first
/// `n_real` are zero (a coefficient vector padded to the extended domain). The
/// CPU transform skips the all-zero subtrees
/// ([`fft_coeff_to_extended`]); the GPU runs the full transform, which gives
/// the same values.
pub fn coeff_to_extended<F: PrimeField>(a: &mut [F], twiddles: &[F], log_n: u32, n_real: usize) {
    // cpu: routed
    let cpu = |a: &mut [F]| fft_coeff_to_extended(a, twiddles, log_n, n_real);
    #[cfg(feature = "gpu")]
    crate::gpu_accel::dispatch_ntt_inplace(
        a,
        crate::gpu_accel::backend::ntt::forward_ntt_inplace_auto,
        cpu,
    )
    .unwrap_or_else(|e| crate::gpu_accel::fail(e));
    #[cfg(not(feature = "gpu"))]
    cpu(a);
}
