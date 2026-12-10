//! The prover's commitments over precomputed bases (`MIDNIGHT_MSM_PRECOMPUTE`
//! = 2, opt-in): the bases are uploaded with a shifted copy, and an MSM over
//! them must cover every base, so a polynomial shorter than the domain is
//! padded with zero scalars (the multi-open quotient has n - 1 coefficients,
//! on every proof). Coefficient form at the domain's size and below it, one
//! Lagrange commitment, a group, and a group of delta encodings, each compared
//! with BLST (`common::blst_commit_*`) and run on the GPU. The factor is read
//! once per process, hence a binary of its own that sets it first.
//!
//!   ICICLE_BACKEND_INSTALL_DIR=<install> MIDNIGHT_GPU_STRICT=1 \
//!     cargo test --release --features gpu --test gpu_commit_precompute
#![cfg(feature = "gpu")]

mod common;

use common::{
    blst_commit_coeffs, blst_commit_lagrange, expect_gpu_ops, gpu_msm_k, gpu_test, points,
};
use ff::Field;
use midnight_bls12_381_cuda::config::msm_precompute_factor;
use midnight_curves::{Bls12, Fq, G1Projective};
use midnight_proofs::{
    gpu_accel::backend::diag::OpKind,
    poly::{
        EvaluationDomain, LagrangeCoeff, Polynomial, PolynomialLabel, PolynomialRepresentation,
        commitment::PolynomialCommitmentScheme,
        kzg::{KZGCommitmentScheme, params::ParamsKZG},
    },
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn commit<B: PolynomialRepresentation>(
    params: &ParamsKZG<Bls12>,
    polys: &[Polynomial<Fq, B>],
) -> Vec<G1Projective> {
    let refs: Vec<&Polynomial<Fq, B>> = polys.iter().collect();
    let labels: Vec<PolynomialLabel> = (0..polys.len()).map(PolynomialLabel::Advice).collect();
    expect_gpu_ops(&[OpKind::Msm], || {
        points(&KZGCommitmentScheme::<Bls12>::commit_many(
            params, &refs, &labels,
        ))
    })
}

#[test]
fn precomputed_bases_commit_as_blst() {
    // SAFETY: set before any thread of this binary reads the environment (the
    // test takes the GPU guard only afterwards, and it is this binary's only test).
    unsafe { std::env::set_var("MIDNIGHT_MSM_PRECOMPUTE", "2") };
    let Some(_gpu) = gpu_test() else { return };
    assert_eq!(
        msm_precompute_factor(),
        2,
        "the precompute factor must be in effect"
    );
    let k = gpu_msm_k(12) + 1;
    let mut rng = ChaCha8Rng::seed_from_u64(12);
    let params = ParamsKZG::<Bls12>::unsafe_setup(k, &mut rng);
    let domain = EvaluationDomain::<Fq>::new(1, k);

    for log in [k, k - 1] {
        let coeffs: Vec<Fq> = (0..1usize << log).map(|_| Fq::random(&mut rng)).collect();
        let poly = EvaluationDomain::<Fq>::new(1, log).coeff_from_vec(coeffs.clone());
        assert_eq!(
            commit(&params, &[poly]),
            [blst_commit_coeffs(&params, &coeffs, k, domain.get_omega())],
            "commit of 2^{log} coefficients over precomputed bases"
        );
    }

    let polys: Vec<Polynomial<Fq, LagrangeCoeff>> = (0..5)
        .map(|_| domain.lagrange_from_vec((0..1usize << k).map(|_| Fq::random(&mut rng)).collect()))
        .collect();
    let want: Vec<G1Projective> = polys.iter().map(|p| blst_commit_lagrange(&params, p)).collect();
    assert_eq!(
        commit(&params, &polys[..1]),
        want[..1],
        "one Lagrange commitment over precomputed bases"
    );
    assert_eq!(
        commit(&params, &polys),
        want,
        "a group over precomputed bases"
    );
    let deltas: Vec<_> = polys.iter().map(|p| p.to_delta()).collect();
    assert_eq!(
        commit(&params, &deltas),
        want,
        "a group of delta encodings over precomputed bases"
    );
}
