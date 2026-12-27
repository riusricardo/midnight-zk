//! The KZG commitments the prover makes, all through `commit_many`: groups of
//! no polynomial, one, and several, in each basis the GPU serves (Lagrange, its
//! delta and double-delta encodings, which the GPU decodes on the host and
//! commits against the Lagrange bases, and coefficient form at the domain's
//! size and below it), and a group mixing sizes on both sides of the MSM
//! crossover. Each is compared with BLST (`common::blst_commit_*`): an encoding
//! commits to the same point as the values it encodes (a short one: as its
//! values with the last repeated to the end of the domain). Its route is
//! checked: in forced GPU mode every MSM runs on the GPU. In Auto mode a group
//! gives the CPU a share planned from costs the process measures. The first
//! group of a class is all the GPU's, while the CPU is timed on a sample of it;
//! of the next the CPU has a share if it is quick at them, as at columns of
//! zeros but for a few values. Hence a binary of its own. Below the MSM
//! crossover Auto mode commits on the CPU and forced GPU mode on the GPU.
//! Parameters downsized after a GPU commitment commit with the smaller domain's
//! bases.
//!
//!   ICICLE_BACKEND_INSTALL_DIR=<install> \
//!     cargo test --release --features gpu --test gpu_commit_paths
#![cfg(feature = "gpu")]

mod common;

use common::{blst_commit_coeffs, blst_commit_lagrange, gpu_msm_k, gpu_test, points};
use ff::Field;
use midnight_bls12_381_cuda::config::{DeviceType, device_type};
use midnight_curves::{Bls12, Fq, G1Projective};
use midnight_proofs::{
    gpu_accel::backend::{
        self,
        diag::{OpKind, gpu_op_count},
    },
    poly::{
        Coeff, EvaluationDomain, LagrangeCoeff, Polynomial, PolynomialLabel,
        PolynomialRepresentation,
        commitment::PolynomialCommitmentScheme,
        kzg::{KZGCommitmentScheme, params::ParamsKZG},
    },
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const GROUP: usize = 5;

type Kzg = KZGCommitmentScheme<Bls12>;

fn gpu_msms() -> u64 {
    gpu_op_count(backend::line_id(), OpKind::Msm)
}

/// The points `commit_many` gives for `polys`, with distinct labels.
fn commit<B: PolynomialRepresentation>(
    params: &ParamsKZG<Bls12>,
    polys: &[Polynomial<Fq, B>],
) -> Vec<G1Projective> {
    let refs: Vec<&Polynomial<Fq, B>> = polys.iter().collect();
    let labels: Vec<PolynomialLabel> = (0..polys.len()).map(PolynomialLabel::Advice).collect();
    points(&Kzg::commit_many(params, &refs, &labels))
}

/// GPU MSMs a group of `n` launches: all of them in forced GPU mode, and in
/// Auto mode those `split` leaves to the GPU (unknown once costs are measured).
fn routed(n: u64) -> Option<u64> {
    (device_type() == DeviceType::Gpu).then_some(n)
}

#[test]
fn commitments_equal_blst_on_every_path() {
    let _gpu = gpu_test();
    // One above the MSM crossover, so half the domain still goes to the GPU in Auto
    // mode.
    let k = gpu_msm_k(12) + 1;
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let params = ParamsKZG::<Bls12>::unsafe_setup(k, &mut rng);
    let domain = EvaluationDomain::<Fq>::new(1, k);
    let mut random =
        |log: u32| (0..1usize << log).map(|_| Fq::random(&mut rng)).collect::<Vec<Fq>>();

    let polys: Vec<Polynomial<Fq, LagrangeCoeff>> =
        (0..GROUP).map(|_| domain.lagrange_from_vec(random(k))).collect();
    let want: Vec<G1Projective> = polys.iter().map(|p| blst_commit_lagrange(&params, p)).collect();

    assert!(
        commit::<LagrangeCoeff>(&params, &[]).is_empty(),
        "an empty group commits nothing"
    );

    let before = gpu_msms();
    assert_eq!(commit(&params, &polys[..1]), want[..1], "a group of one");
    assert_eq!(
        gpu_msms() - before,
        1,
        "a group of one is one GPU commitment"
    );

    let before = gpu_msms();
    assert_eq!(commit(&params, &polys), want, "a group of {GROUP}");
    assert_eq!(
        gpu_msms() - before,
        GROUP as u64,
        "every MSM of the first group on the GPU"
    );

    // Zeros but for a value: the CPU is quick at them, and there are enough of
    // them for it to help however fast the GPU is.
    const SPARSE: usize = 40;
    let sparse: Vec<Polynomial<Fq, LagrangeCoeff>> = (0..SPARSE)
        .map(|i| {
            let mut values = vec![Fq::ZERO; 1 << k];
            values[7 * i + 1] = Fq::from(i as u64 + 2);
            domain.lagrange_from_vec(values)
        })
        .collect();
    let sparse_want: Vec<G1Projective> =
        sparse.iter().map(|p| blst_commit_lagrange(&params, p)).collect();

    for timed in [false, true] {
        let before = gpu_msms();
        assert_eq!(
            commit(&params, &sparse),
            sparse_want,
            "sparse, timed: {timed}"
        );
        let on_gpu = gpu_msms() - before;
        if timed && device_type() == DeviceType::Auto {
            assert!(on_gpu < SPARSE as u64, "Auto: the CPU has no share");
        } else {
            assert_eq!(on_gpu, SPARSE as u64, "sparse, timed: {timed}");
        }
    }

    // The delta encodings commit to the points of the values they encode.
    let deltas: Vec<_> = polys.iter().map(|p| p.to_delta()).collect();
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &deltas),
        want,
        "a group of {GROUP} delta encodings"
    );
    if let Some(n) = routed(GROUP as u64) {
        assert_eq!(gpu_msms() - before, n, "delta encodings on the GPU");
    }
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &deltas[..1]),
        want[..1],
        "one delta encoding"
    );
    assert_eq!(gpu_msms() - before, 1, "one delta encoding on the GPU");
    let double_deltas: Vec<_> = polys.iter().map(|p| p.to_double_delta()).collect();
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &double_deltas),
        want,
        "a group of {GROUP} double-delta encodings"
    );
    if let Some(n) = routed(GROUP as u64) {
        assert_eq!(gpu_msms() - before, n, "double-delta encodings on the GPU");
    }
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &double_deltas[..1]),
        want[..1],
        "one double-delta encoding"
    );
    assert_eq!(
        gpu_msms() - before,
        1,
        "one double-delta encoding on the GPU"
    );

    // Coefficient form: 2^k coefficients, and 2^(k-1) (an MSM over a prefix of the
    // bases).
    for log in [k, k - 1] {
        let coeffs = random(log);
        let poly = EvaluationDomain::<Fq>::new(1, log).coeff_from_vec(coeffs.clone());
        let before = gpu_msms();
        assert_eq!(
            commit(&params, &[poly]),
            [blst_commit_coeffs(&params, &coeffs, k, domain.get_omega())],
            "commit of 2^{log} coefficients"
        );
        assert_eq!(
            gpu_msms() - before,
            1,
            "commit of 2^{log} coefficients on the GPU"
        );
    }

    // Below the MSM crossover: Auto mode commits on the CPU, forced GPU mode
    // on the GPU. A group with one polynomial on each side: in Auto mode the
    // small one is committed on the CPU beside the GPU's.
    let log = midnight_bls12_381_cuda::min_gpu_size().trailing_zeros() - 1;
    let below = |msms: u64| {
        if device_type() == DeviceType::Gpu {
            msms
        } else {
            0
        }
    };
    let small_domain = EvaluationDomain::<Fq>::new(1, log);
    let small: Vec<Polynomial<Fq, LagrangeCoeff>> =
        (0..GROUP).map(|_| small_domain.lagrange_from_vec(random(log))).collect();
    let want_small: Vec<G1Projective> =
        small.iter().map(|p| blst_commit_lagrange(&params, p)).collect();
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &small),
        want_small,
        "a group of 2^{log} values each"
    );
    assert_eq!(
        gpu_msms() - before,
        below(GROUP as u64),
        "a group of 2^{log} values each"
    );
    // A delta encoding shorter than the domain stands for its values with the
    // last one repeated to the end of the domain (the delta bases sum to it).
    let want_small_deltas: Vec<G1Projective> = small
        .iter()
        .map(|p| {
            let mut values = p.to_vec();
            values.resize(1 << k, *p.last().expect("not empty"));
            blst_commit_lagrange(&params, &values)
        })
        .collect();
    let small_deltas: Vec<_> = small.iter().map(|p| p.to_delta()).collect();
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &small_deltas),
        want_small_deltas,
        "a group of 2^{log} delta encodings"
    );
    assert_eq!(
        gpu_msms() - before,
        below(GROUP as u64),
        "a group of 2^{log} delta encodings"
    );

    let (big_coeffs, small_coeffs) = (random(k), random(log));
    let mixed: Vec<Polynomial<Fq, Coeff>> = vec![
        domain.coeff_from_vec(big_coeffs.clone()),
        small_domain.coeff_from_vec(small_coeffs.clone()),
    ];
    let before = gpu_msms();
    assert_eq!(
        commit(&params, &mixed),
        [
            blst_commit_coeffs(&params, &big_coeffs, k, domain.get_omega()),
            blst_commit_coeffs(&params, &small_coeffs, k, domain.get_omega()),
        ],
        "a group of 2^{k} and 2^{log} coefficients"
    );
    // Auto: the GPU takes the large one alone (a lone MSM is never shared).
    assert_eq!(
        gpu_msms() - before,
        1 + below(1),
        "a group across the crossover"
    );
}

/// Downsizing parameters re-derives the Lagrange bases for the smaller domain
/// and drops the device copies uploaded for the larger one: a GPU commitment
/// after it uses the bases of parameters set up at the smaller size, in the
/// Lagrange form and in a delta encoding.
#[test]
fn a_commitment_after_downsizing_uses_the_smaller_domain() {
    let _gpu = gpu_test();
    let k = gpu_msm_k(12) + 1;
    let mut params = ParamsKZG::<Bls12>::unsafe_setup(k, ChaCha8Rng::seed_from_u64(12));
    let smaller = ParamsKZG::<Bls12>::unsafe_setup(k - 1, ChaCha8Rng::seed_from_u64(12));
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    let mut random = |log: u32| {
        EvaluationDomain::<Fq>::new(1, log)
            .lagrange_from_vec((0..1usize << log).map(|_| Fq::random(&mut rng)).collect())
    };
    // The larger domain's bases go to the device with this commitment.
    let large = random(k);
    assert_eq!(
        commit(&params, std::slice::from_ref(&large)),
        [blst_commit_lagrange(&params, &large)]
    );
    params.downsize(k - 1);
    assert!(
        params.g_lagrange() == smaller.g_lagrange(),
        "the downsized Lagrange bases"
    );
    let poly = random(k - 1);
    let want = [blst_commit_lagrange(&smaller, &poly)];
    let before = gpu_msms();
    assert_eq!(
        commit(&params, std::slice::from_ref(&poly)),
        want,
        "a commitment after downsizing"
    );
    assert_eq!(
        commit(&params, &[poly.to_delta()]),
        want,
        "a delta encoding after downsizing"
    );
    assert_eq!(
        gpu_msms() - before,
        2,
        "the commitments after downsizing on the GPU"
    );
}
