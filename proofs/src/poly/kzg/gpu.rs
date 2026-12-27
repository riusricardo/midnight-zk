//! The GPU branch of `KZGCommitmentScheme::commit_many`.
//!
//! A commitment group with a polynomial that routes to the GPU (by its size,
//! `should_use_gpu`) is committed against the SRS bases `g` for the coefficient
//! form, `g_lagrange` for the Lagrange form and for both delta encodings. They
//! stay on the device from one group to the next while there is room for them
//! (`GpuMsmContext::msm_over`). A delta-encoded polynomial is decoded on the
//! host first, by prefix sums: with `D_i = Σ_{j≥i} L_j` (the delta bases) and
//! `b` the deltas of the values `a`, `Σ_i b_i·D_i = Σ_j a_j·L_j`, so the GPU
//! computes the very point upstream computes against the delta bases (and the
//! double delta decodes twice). No delta bases go to the device.
//!
//! The GPU computes its MSMs one after another. In Auto mode, while the process
//! creates at most one proof, the CPU computes at the same time the share of
//! the group [`split`](super::split) plans for it, and the polynomials below
//! the crossover, exactly as upstream does: the encoded values against the
//! host's bases of their encoding. A GPU failure fails the proof
//! ([`GpuFailure`]): the CPU commits what the routing or the plan gave it
//! before the group started, never a polynomial the GPU failed.

use std::{borrow::Cow, time::Instant};

use ff::Field;
use midnight_bls12_381_cuda::config::{DeviceType, device_type};
use midnight_curves::pairing::Engine;

use super::{KZGEngine, commit_msm, params::ParamsKZG, split};
use crate::{
    gpu_accel::{
        GpuFailure, GpuMsmContext, backend, projective_to_curve, try_as_fq_slice,
        try_as_g1_affine_slice,
    },
    poly::{Polynomial, PolynomialBasis, PolynomialRepresentation},
};

/// True iff `E` is `midnight_curves::Bls12`, the only engine the GPU backend
/// supports (`pairing::Engine: 'static`, so this is an exact `TypeId`
/// comparison). Any other engine has no GPU path and commits on the CPU,
/// decided before any GPU call.
pub(crate) fn is_gpu_engine<E: Engine>() -> bool {
    std::any::TypeId::of::<E>() == std::any::TypeId::of::<midnight_curves::Bls12>()
}

/// The points of the group `polynomials` (in their order). `Ok(None)` when
/// the GPU has no part in it, by the routing: another engine, the extended
/// Lagrange basis (which upstream rejects), no polynomial at or above the
/// crossover; the caller then commits the group as upstream does. Once a
/// polynomial is routed to the GPU, a GPU failure is the group's error.
pub(crate) fn commit_many<E: KZGEngine, B: PolynomialRepresentation>(
    params: &ParamsKZG<E>,
    polynomials: &[&Polynomial<E::Fr, B>],
) -> Result<Option<Vec<E::G1>>, GpuFailure> {
    if !is_gpu_engine::<E>() {
        return Ok(None);
    }
    // How often the values are prefix-summed into Lagrange values.
    let decodes = match B::BASIS {
        PolynomialBasis::Coeff | PolynomialBasis::Lagrange => 0,
        PolynomialBasis::LagrangeDelta => 1,
        PolynomialBasis::LagrangeDoubleDelta => 2,
        PolynomialBasis::ExtendedLagrange => return Ok(None),
    };
    let on_gpu = polynomials
        .iter()
        .map(|p| backend::should_use_gpu(p.values.len()))
        .collect::<Result<Vec<bool>, _>>()?;
    if !on_gpu.contains(&true) {
        return Ok(None);
    }
    let host_bases = params.bases::<B>();
    assert!(polynomials.iter().all(|p| host_bases.len() >= p.values.len()));
    // The bases the GPU commits against, and their place on the device.
    let (points, slot) = match B::BASIS {
        PolynomialBasis::Coeff => (&params.g, &params.g_gpu),
        _ => (&params.g_lagrange, &params.g_lagrange_gpu),
    };
    let points = try_as_g1_affine_slice::<E::G1Affine>(points).expect("E is Bls12");
    let ctx = GpuMsmContext::new()?;
    // Before the group is timed: the split learns from what MSMs take.
    ctx.keep_bases(points, slot)?;

    // Upstream's commitment of a polynomial, on the CPU: for the polynomials
    // below the crossover and the CPU's planned share.
    let cpu_msm = |values: &[E::Fr], bases: &[E::G1Affine]| -> E::G1 {
        // cpu: routed
        commit_msm::<E::G1Affine>(values, bases)
    };
    let cpu_commit = |i: usize| {
        let values = &polynomials[i].values;
        cpu_msm(values, &host_bases[..values.len()])
    };
    // The GPU's commitment of a polynomial.
    let gpu_commit = |i: usize| -> Result<E::G1, GpuFailure> {
        let scalars = gpu_scalars(&polynomials[i].values, decodes, points.len());
        let fq = try_as_fq_slice(&scalars).expect("E is Bls12");
        let point = ctx.msm_over(fq, points, slot)?;
        Ok(projective_to_curve::<E::G1Affine>(point))
    };

    // The polynomials that route to the GPU, and the share of them the CPU
    // takes (planned from the encoded values, which the CPU commits).
    let gpu_indices: Vec<usize> = (0..polynomials.len()).filter(|&i| on_gpu[i]).collect();
    let classes: Vec<split::MsmClass> = gpu_indices
        .iter()
        .map(|&i| split::MsmClass::of(try_as_fq_slice(&polynomials[i].values).expect("E is Bls12")))
        .collect();
    let share = if device_type() == DeviceType::Auto && split::cpu_share_allowed() {
        split::plan(&classes)
    } else {
        split::Share::none(classes.len())
    };
    let mut on_cpu = vec![true; polynomials.len()];
    for (&i, &cpu) in gpu_indices.iter().zip(&share.on_cpu) {
        on_cpu[i] = cpu;
    }

    let mut points: Vec<Option<E::G1>> = vec![None; polynomials.len()];
    // The scope joins the CPU's thread before it returns, also when the GPU's
    // part failed.
    let ((computed, probed), gpu_time, gpu_result) = std::thread::scope(|scope| {
        let cpu_worker = (share.probe.is_some() || on_cpu.contains(&true)).then(|| {
            scope.spawn(|| {
                let computed: Vec<_> = (0..polynomials.len())
                    .filter(|&i| on_cpu[i])
                    .map(|i| {
                        let start = Instant::now();
                        (i, cpu_commit(i), start.elapsed())
                    })
                    .collect();
                let probed = share.probe.map(|k| {
                    let values = &polynomials[gpu_indices[k]].values;
                    (
                        classes[k],
                        split::time_on_sample(values, host_bases, cpu_msm),
                    )
                });
                (computed, probed)
            })
        });
        let start = Instant::now();
        let gpu_result = (0..polynomials.len())
            .filter(|&i| !on_cpu[i])
            .try_for_each(|i| gpu_commit(i).map(|point| points[i] = Some(point)));
        let gpu_time = start.elapsed();
        let cpu_done = match cpu_worker {
            Some(worker) => worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            None => (Vec::new(), None),
        };
        (cpu_done, gpu_time, gpu_result)
    });
    gpu_result?;
    // Only the planned share's CPU times feed the estimates.
    let mut cpu_times: Vec<_> = probed.into_iter().collect();
    for (i, point, time) in computed {
        points[i] = Some(point);
        if let Some(k) = gpu_indices.iter().position(|&g| g == i) {
            cpu_times.push((classes[k], time));
        }
    }
    split::record_batch(&classes, &share.on_cpu, &cpu_times, gpu_time);
    Ok(Some(
        points.into_iter().map(|p| p.expect("every polynomial was committed")).collect(),
    ))
}

/// The scalars the GPU commits for `values` (an encoding decoded `decodes`
/// times): the values themselves, or their Lagrange values over all `n` bases
/// (zero-padded first, so a short encoding keeps its meaning against the delta
/// bases, which sum to the end of the domain).
fn gpu_scalars<F: Field>(values: &[F], decodes: usize, n: usize) -> Cow<'_, [F]> {
    if decodes == 0 {
        return Cow::Borrowed(values);
    }
    let mut scalars = Vec::with_capacity(n);
    scalars.extend_from_slice(values);
    scalars.resize(n, F::ZERO);
    for _ in 0..decodes {
        prefix_sum(&mut scalars);
    }
    Cow::Owned(scalars)
}

/// `v[i] = v[0] + … + v[i]`, in place.
fn prefix_sum<F: Field>(v: &mut [F]) {
    for i in 1..v.len() {
        let previous = v[i - 1];
        v[i] += previous;
    }
}

#[cfg(test)]
mod tests {
    use ff::Field;
    use group::Curve;
    use midnight_curves::{Bls12, Fq, G1Affine};
    use rand_chacha::ChaCha8Rng;
    use rand_core::SeedableRng;

    use super::*;

    /// The decoding identity the GPU relies on, on the CPU: an encoding over
    /// its delta bases is the decoded values over the Lagrange bases, for both
    /// encodings and for an encoding shorter than the domain.
    #[test]
    fn decoded_values_commit_as_the_encoding() {
        let k = 5;
        let n = 1usize << k;
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let params = ParamsKZG::<Bls12>::unsafe_setup(k, &mut rng);
        let msm = |scalars: &[Fq], bases: &[G1Affine]| {
            G1Affine::multi_exp_affine(bases, scalars).to_affine()
        };
        for len in [n, n - 3] {
            let encoded: Vec<Fq> = (0..len).map(|_| Fq::random(&mut rng)).collect();
            for (decodes, bases) in [
                (1, &params.g_lagrange_delta),
                (2, &params.g_lagrange_double_delta),
            ] {
                let mut decoded = encoded.clone();
                decoded.resize(n, Fq::ZERO);
                for _ in 0..decodes {
                    prefix_sum(&mut decoded);
                }
                assert_eq!(
                    msm(&decoded, &params.g_lagrange),
                    msm(&encoded, &bases[..len]),
                    "{decodes} decode(s) of {len} values"
                );
            }
        }
    }

    #[test]
    fn prefix_sums_accumulate_in_place() {
        let mut v: Vec<Fq> = [1u64, 2, 3, 4].map(Fq::from).to_vec();
        prefix_sum(&mut v);
        assert_eq!(v, [1u64, 3, 6, 10].map(Fq::from));
        let mut empty: Vec<Fq> = vec![];
        prefix_sum(&mut empty);
        assert!(empty.is_empty());
    }

    #[test]
    #[cfg(feature = "dev-curves")]
    fn only_bls12_has_a_gpu_engine() {
        assert!(is_gpu_engine::<Bls12>());
        assert!(!is_gpu_engine::<midnight_curves::bn256::Bn256>());
    }
}
