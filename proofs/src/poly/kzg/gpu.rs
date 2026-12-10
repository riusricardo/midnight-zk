//! The GPU branch of `KZGCommitmentScheme::commit_many`.
//!
//! A commitment group with a polynomial that routes to the GPU (by its size,
//! `should_use_gpu`) is committed against SRS bases kept on the device: `g` for
//! the coefficient form, `g_lagrange` for the Lagrange form and for both delta
//! encodings. A delta-encoded polynomial is decoded on the host first, by
//! prefix sums: with `D_i = Σ_{j≥i} L_j` (the delta bases) and `b` the deltas
//! of the values `a`, `Σ_i b_i·D_i = Σ_j a_j·L_j`, so the GPU computes the very
//! point upstream computes against the delta bases (and the double delta
//! decodes twice). No delta bases go to the device.
//!
//! The GPU computes its MSMs one after another. In Auto mode, while the process
//! creates at most one proof, the CPU computes at the same time the share of
//! the group [`split`](super::split) plans for it, and the polynomials below
//! the crossover, exactly as upstream does: the encoded values against the
//! host's bases of their encoding. Any GPU failure (the upload, a launch or a
//! wait) is reported through `note_gpu_fallback` (fatal under
//! `MIDNIGHT_GPU_STRICT`), and the affected polynomials are committed on the
//! CPU as upstream commits them.

use std::time::Instant;

use ff::Field;
use midnight_bls12_381_cuda::config::{DeviceType, device_type, note_gpu_fallback};
use midnight_curves::pairing::Engine;

use super::{KZGEngine, commit_msm, params::ParamsKZG, split};
use crate::{
    gpu_accel::{
        GpuMsmContext, PrecomputedBases, projective_to_curve, should_use_gpu, try_as_fq_slice,
        try_as_g1_affine_slice,
    },
    poly::{Polynomial, PolynomialBasis, PolynomialRepresentation},
};

/// True iff `E` is `midnight_curves::Bls12`, the only engine the GPU backend
/// supports (`pairing::Engine: 'static`, so this is an exact `TypeId`
/// comparison). Any other engine commits on the CPU: its intended path, not a
/// GPU failure.
pub(crate) fn is_gpu_engine<E: Engine>() -> bool {
    std::any::TypeId::of::<E>() == std::any::TypeId::of::<midnight_curves::Bls12>()
}

/// The points of the group `polynomials` (in their order), or `None` when the
/// GPU has no part in it: another engine, the extended Lagrange basis (which
/// upstream rejects), no polynomial at or above the crossover, or bases that
/// could not be uploaded (reported). The caller then commits the group as
/// upstream does.
pub(crate) fn commit_many<E: KZGEngine, B: PolynomialRepresentation>(
    params: &ParamsKZG<E>,
    polynomials: &[&Polynomial<E::Fr, B>],
) -> Option<Vec<E::G1>> {
    if !is_gpu_engine::<E>() {
        return None;
    }
    // How often the values are prefix-summed into Lagrange values.
    let decodes = match B::BASIS {
        PolynomialBasis::Coeff | PolynomialBasis::Lagrange => 0,
        PolynomialBasis::LagrangeDelta => 1,
        PolynomialBasis::LagrangeDoubleDelta => 2,
        PolynomialBasis::ExtendedLagrange => return None,
    };
    let on_gpu: Vec<bool> = polynomials.iter().map(|p| should_use_gpu(p.values.len())).collect();
    if !on_gpu.contains(&true) {
        return None;
    }
    let host_bases = params.bases::<B>();
    assert!(polynomials.iter().all(|p| host_bases.len() >= p.values.len()));
    let device_bases = match device_bases(params, B::BASIS) {
        Ok(bases) => bases,
        Err(e) => {
            note_gpu_fallback("MSM (commit_many)", &format!("base upload: {e}"));
            return None;
        }
    };
    let ctx = match GpuMsmContext::new() {
        Ok(ctx) => ctx,
        Err(e) => {
            note_gpu_fallback("MSM (commit_many)", &format!("context: {e:?}"));
            return None;
        }
    };

    // Upstream's commitment of a polynomial, on the CPU.
    let cpu_commit = |i: usize| -> E::G1 {
        let values = &polynomials[i].values;
        commit_msm::<E::G1Affine>(values, &host_bases[..values.len()])
    };
    // The GPU's commitment of a polynomial, against the device bases.
    let gpu_commit = |i: usize| -> Result<E::G1, String> {
        let values = &polynomials[i].values;
        let scalars = gpu_scalars(values, decodes, params.g_lagrange.len(), device_bases);
        let fq = try_as_fq_slice(&scalars).expect("E is Bls12");
        let point = ctx
            .msm_with_device_bases_async(fq, device_bases)
            .and_then(|handle| handle.wait())
            .map_err(|e| format!("{e:?}"))?;
        Ok(projective_to_curve::<E::G1Affine>(point))
    };

    // The polynomials that route to the GPU, and the share of them the CPU
    // takes (planned from the encoded values, which the CPU commits).
    let gpu_indices: Vec<usize> = (0..polynomials.len()).filter(|&i| on_gpu[i]).collect();
    let classes: Vec<split::MsmClass> = gpu_indices
        .iter()
        .map(|&i| split::MsmClass::of(try_as_fq_slice(&polynomials[i].values).expect("E is Bls12")))
        .collect();
    let shared = if device_type() == DeviceType::Auto && split::cpu_share_allowed() {
        split::plan(&classes)
    } else {
        vec![false; classes.len()]
    };
    let mut on_cpu = vec![true; polynomials.len()];
    for (&i, &cpu) in gpu_indices.iter().zip(&shared) {
        on_cpu[i] = cpu;
    }

    let mut points: Vec<Option<E::G1>> = vec![None; polynomials.len()];
    let (cpu_done, gpu_time, gpu_failed) = std::thread::scope(|scope| {
        let cpu_worker = on_cpu.contains(&true).then(|| {
            scope.spawn(|| {
                (0..polynomials.len())
                    .filter(|&i| on_cpu[i])
                    .map(|i| {
                        let start = Instant::now();
                        (i, cpu_commit(i), start.elapsed())
                    })
                    .collect::<Vec<_>>()
            })
        });
        let start = Instant::now();
        let mut gpu_failed = false;
        for i in (0..polynomials.len()).filter(|&i| !on_cpu[i]) {
            points[i] = Some(gpu_commit(i).unwrap_or_else(|detail| {
                note_gpu_fallback("MSM (commit_many)", &detail);
                gpu_failed = true;
                cpu_commit(i)
            }));
        }
        let gpu_time = start.elapsed();
        let cpu_done = match cpu_worker {
            Some(worker) => worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            None => Vec::new(),
        };
        (cpu_done, gpu_time, gpu_failed)
    });
    // Only the planned share's CPU times feed the estimates.
    let mut cpu_times = Vec::new();
    for (i, point, time) in cpu_done {
        points[i] = Some(point);
        if let Some(k) = gpu_indices.iter().position(|&g| g == i) {
            cpu_times.push((classes[k], time));
        }
    }
    split::record_batch(&classes, &shared, &cpu_times, gpu_time, gpu_failed);
    Some(points.into_iter().map(|p| p.expect("every polynomial was committed")).collect())
}

/// The device copy of the bases a polynomial of `basis` is committed against
/// on the GPU (`g`, or `g_lagrange` for the Lagrange form and its delta
/// encodings), uploaded on first use. The upload applies
/// `MIDNIGHT_MSM_PRECOMPUTE`.
fn device_bases<E: KZGEngine>(
    params: &ParamsKZG<E>,
    basis: PolynomialBasis,
) -> Result<&PrecomputedBases, String> {
    let (cell, host) = match basis {
        PolynomialBasis::Coeff => (&params.g_gpu, &params.g),
        _ => (&params.g_lagrange_gpu, &params.g_lagrange),
    };
    cell.get_or_try_init(|| {
        let ctx = GpuMsmContext::new().map_err(|e| format!("{e:?}"))?;
        let bases = try_as_g1_affine_slice::<E::G1Affine>(host).ok_or("E is not Bls12")?;
        ctx.upload_g1_bases(bases).map_err(|e| format!("{e:?}"))
    })
}

/// The scalars the GPU commits for `values` (an encoding decoded `decodes`
/// times): the values themselves, or their Lagrange values over all `n` bases
/// (zero-padded first, so a short encoding keeps its meaning against the delta
/// bases, which sum to the end of the domain). Zero-padded to the uploaded size
/// when the bases are precomputed: such bases serve only MSMs over every base,
/// and zero scalars leave the point unchanged.
fn gpu_scalars<F: Field>(
    values: &[F],
    decodes: usize,
    n: usize,
    device_bases: &PrecomputedBases,
) -> Vec<F> {
    let mut scalars = values.to_vec();
    if decodes > 0 {
        scalars.resize(n, F::ZERO);
        for _ in 0..decodes {
            prefix_sum(&mut scalars);
        }
    }
    if device_bases.is_precomputed() && scalars.len() < device_bases.original_size() {
        scalars.resize(device_bases.original_size(), F::ZERO);
    }
    scalars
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
