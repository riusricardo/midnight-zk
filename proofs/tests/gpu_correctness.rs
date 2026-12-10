//! GPU correctness tests (GATE 0).
//!
//! These assert that enabling GPU acceleration never changes a computed result. The
//! transforms of `FftDomain` must give exactly the values of midnight-curves' CPU
//! transforms, in every direction, at sizes the routing sends to the GPU, with the GPU
//! doing the work (op counts) and nothing falling back. Two past failures of GPU proving
//! that no test caught at the time are guarded here:
//!   * C1 — an inverse transform ran a FORWARD NTT on the GPU (it discarded the inverse
//!     root).
//!   * R1 — the GPU NTT domain was seeded with ICICLE's own root of unity, a different
//!     primitive 2^32-th root than `midnight_curves::Fq::ROOT_OF_UNITY`, so every GPU NTT
//!     was a permutation of the CPU basis.
//!
//! The CPU references call midnight-curves directly: under forced GPU mode this crate's
//! own transforms run on the GPU.
//!
//!   ICICLE_BACKEND_INSTALL_DIR=<backend install> MIDNIGHT_GPU_STRICT=1 \
//!     cargo test --test gpu_correctness --features gpu --release

#![cfg(feature = "gpu")]

mod common;

use common::{expect_gpu_ops, gpu_ntt_k, gpu_test};
use ff::{Field, WithSmallOrderMulGroup};
use midnight_curves::{fft, Fq};
use midnight_proofs::{
    gpu_accel::backend::diag::OpKind,
    poly::{EvaluationDomain, FftDomain},
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn random_values(seed: u64, n: usize) -> Vec<Fq> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n).map(|_| Fq::random(&mut rng)).collect()
}

/// R1 canary: the GPU forward NTT (`coeff_to_lagrange`) must equal curves' CPU FFT
/// element-wise. This fails if the GPU domain is seeded with a root that differs from
/// midnight_curves'.
#[test]
fn gpu_forward_ntt_matches_cpu() {
    let Some(_gpu) = gpu_test() else { return };
    let k0 = gpu_ntt_k(12);
    for k in [k0, k0 + 2, k0 + 4] {
        let domain = EvaluationDomain::<Fq>::new(1, k);
        let fft_domain = FftDomain::new(&domain);
        let coeffs = random_values(k as u64, 1 << k);

        let gpu = expect_gpu_ops(&[OpKind::Ntt], || {
            fft_domain.coeff_to_lagrange(domain.coeff_from_vec(coeffs.clone()))
        });

        let mut cpu = coeffs;
        fft::best_fft(&mut cpu, domain.get_omega(), k);
        assert_eq!(&*gpu, cpu.as_slice(), "GPU forward NTT != CPU FFT at k={k}");
    }
}

/// C1 canary: the GPU inverse NTT (`lagrange_to_coeff`) must equal a CPU inverse, and
/// the forward/inverse pair must round-trip.
#[test]
fn gpu_inverse_ntt_matches_cpu_and_roundtrips() {
    let Some(_gpu) = gpu_test() else { return };
    let k0 = gpu_ntt_k(12);
    for k in [k0, k0 + 2, k0 + 4] {
        let n = 1usize << k;
        let domain = EvaluationDomain::<Fq>::new(1, k);
        let fft_domain = FftDomain::new(&domain);
        let evals = random_values(100 + k as u64, n);

        let gpu_coeff = expect_gpu_ops(&[OpKind::Ntt], || {
            fft_domain.lagrange_to_coeff(domain.lagrange_from_vec(evals.clone()))
        });

        // CPU inverse: the FFT with the inverse root, then scaled by 1/n.
        let mut cpu = evals.clone();
        fft::best_fft(&mut cpu, domain.get_omega_inv(), k);
        let n_inv = Fq::from(n as u64).invert().unwrap();
        for v in cpu.iter_mut() {
            *v *= n_inv;
        }
        assert_eq!(&*gpu_coeff, cpu.as_slice(), "GPU inverse NTT != CPU at k={k}");

        let back = expect_gpu_ops(&[OpKind::Ntt], || fft_domain.coeff_to_lagrange(gpu_coeff));
        assert_eq!(&*back, evals.as_slice(), "GPU ifft/fft round-trip failed at k={k}");
    }
}

/// The extended-domain transforms. `coeff_to_extended` runs the full GPU NTT where the
/// CPU runs curves' pruned DIF (it skips the zero-padded subtrees); both must give the
/// same values. Then the GPU inverse over the extended domain must bring them back:
/// `extended_to_coeff` to the coefficients, `extended_to_lagrange` to the evaluations.
#[test]
fn gpu_extended_transforms_match_cpu() {
    let Some(_gpu) = gpu_test() else { return };
    let k0 = gpu_ntt_k(12);
    // j = 3 doubles the domain, j = 5 quadruples it.
    for (j, k) in [(3, k0), (5, k0), (5, k0 + 2)] {
        let n = 1usize << k;
        let domain = EvaluationDomain::<Fq>::new(j, k);
        let fft_domain = FftDomain::new(&domain);
        let extended_k = domain.extended_k();
        assert!(extended_k > k);
        let coeffs = random_values(200 + (j * 64 + k) as u64, n);

        let gpu = expect_gpu_ops(&[OpKind::Ntt], || {
            fft_domain.coeff_to_extended(domain.coeff_from_vec(coeffs.clone()))
        });

        // CPU: into the coset (coefficient i times zeta^i, and zeta^3 = 1), zero-padded,
        // then the pruned transform with the extended domain's twiddles.
        let zeta = [Fq::ONE, Fq::ZETA, Fq::ZETA.square()];
        let mut cpu: Vec<Fq> = coeffs.iter().enumerate().map(|(i, c)| c * zeta[i % 3]).collect();
        cpu.resize(domain.extended_len(), Fq::ZERO);
        let twiddles = fft::compute_twiddles(&domain.get_extended_omega(), extended_k);
        fft::fft_coeff_to_extended(&mut cpu, &twiddles, extended_k, n);
        assert_eq!(&*gpu, cpu.as_slice(), "GPU coeff_to_extended != CPU (j={j}, k={k})");

        let back = expect_gpu_ops(&[OpKind::Ntt], || fft_domain.extended_to_coeff(gpu.clone()));
        let mut padded = coeffs.clone();
        padded.resize(domain.extended_len(), Fq::ZERO);
        assert_eq!(back, padded, "GPU extended_to_coeff round-trip failed (j={j}, k={k})");

        let lagrange = expect_gpu_ops(&[OpKind::Ntt], || fft_domain.extended_to_lagrange(gpu));
        let mut cpu_lagrange = coeffs;
        fft::best_fft(&mut cpu_lagrange, domain.get_omega(), k);
        assert_eq!(
            &*lagrange,
            cpu_lagrange.as_slice(),
            "GPU extended_to_lagrange != CPU FFT (j={j}, k={k})"
        );
    }
}
