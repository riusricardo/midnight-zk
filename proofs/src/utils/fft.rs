/*
 * Copyright (C) 2026 Midnight Contributors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

//! GPU-aware FFT operations
//!
//! The transforms of the BLS12-381 scalar field `Fq` run on the device the
//! routing names (`dispatch_ntt_inplace` of `gpu_accel`):
//! - another field always takes the CPU transform (it has no GPU path);
//! - `Fq` follows the routing rule (`MIDNIGHT_DEVICE` and the calibrated NTT
//!   crossover).
//!
//! A transform routed to the GPU completes there or fails the proof: these
//! functions return nothing, so the failure leaves through
//! [`crate::gpu_accel::fail`] and the prover's public entries return it. The
//! CPU transform never runs in the GPU's place.
//!
//! # Usage
//!
//! ```rust,ignore
//! use crate::utils::fft::{best_fft, ifft};
//!
//! // These automatically use GPU for Fq when beneficial
//! best_fft(&mut coeffs, omega, k);
//! ifft(&mut evals, omega_inv, k, divisor);
//! ```

use ff::PrimeField;

#[cfg(feature = "gpu")]
use crate::gpu_accel::{dispatch_ntt_inplace, fail};

/// Perform forward FFT (coefficients -> evaluations)
///
/// This is a drop-in replacement for `midnight_curves::fft::best_fft` that
/// runs `Fq` transforms on the device the routing names (the module doc).
///
/// # Arguments
/// * `a` - Input/output slice (modified in-place)
/// * `omega` - Primitive root of unity for the domain
/// * `log_n` - Log2 of the domain size
#[inline]
pub fn best_fft<F: PrimeField + 'static>(a: &mut [F], omega: F, log_n: u32) {
    #[cfg(feature = "gpu")]
    {
        let used_gpu = dispatch_ntt_inplace(
            a,
            crate::gpu_accel::backend::ntt::forward_ntt_inplace_auto,
            // cpu: routed
            |data| midnight_curves::fft::best_fft(data, omega, log_n),
        )
        .unwrap_or_else(|e| fail(e));

        if used_gpu {
            #[cfg(feature = "trace-fft")]
            tracing::debug!("GPU forward FFT completed for size 2^{}", log_n);
            return;
        }
    }

    // A build without `gpu`
    #[cfg(not(feature = "gpu"))]
    midnight_curves::fft::best_fft(a, omega, log_n); // cpu: no-gpu build
}

/// Perform inverse FFT (evaluations -> coefficients)
///
/// This performs the FFT with omega_inv and then multiplies by the divisor
/// (1/n).
///
/// # Arguments
/// * `a` - Input/output slice (modified in-place)
/// * `omega_inv` - Inverse of the primitive root of unity
/// * `log_n` - Log2 of the domain size
/// * `divisor` - Scaling factor (typically 1/n)
#[inline]
pub fn ifft<F: PrimeField + 'static>(a: &mut [F], omega_inv: F, log_n: u32, divisor: F) {
    #[cfg(feature = "gpu")]
    {
        // The GPU's inverse NTT includes the 1/n scaling.
        let used_gpu = dispatch_ntt_inplace(
            a,
            crate::gpu_accel::backend::ntt::inverse_ntt_inplace_auto,
            |data| {
                // cpu: routed
                midnight_curves::fft::best_fft(data, omega_inv, log_n);
                use super::arithmetic::parallelize;
                parallelize(data, |chunk, _| {
                    for val in chunk {
                        *val *= &divisor;
                    }
                });
            },
        )
        .unwrap_or_else(|e| fail(e));

        if used_gpu {
            #[cfg(feature = "trace-fft")]
            tracing::debug!("GPU inverse FFT completed for size 2^{}", log_n);
            return;
        }
    }

    // A build without `gpu`
    #[cfg(not(feature = "gpu"))]
    {
        midnight_curves::fft::best_fft(a, omega_inv, log_n); // cpu: no-gpu build

        // Apply divisor
        use super::arithmetic::parallelize;
        parallelize(a, |chunk, _| {
            for val in chunk {
                *val *= &divisor;
            }
        });
    }
}
