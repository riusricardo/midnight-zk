#[cfg(feature = "gpu")]
use std::sync::Arc;
use std::{fmt::Debug, io};

use ff::{Field, PrimeField};
use group::{prime::PrimeCurveAffine, Curve, Group};
use midnight_curves::pairing::{Engine, MultiMillerLoop};
use rand_core::RngCore;

#[cfg(feature = "gpu")]
use super::gpu_bases::GpuBases;
use crate::{
    poly::commitment::Params,
    utils::{
        arithmetic::{g_to_lagrange, parallelize},
        helpers::ProcessedSerdeObject,
        SerdeFormat,
    },
};

/// True iff `E` is `midnight_curves::Bls12`, the only engine the GPU backend
/// supports.
///
/// The GPU MSM paths view `E::G1Affine` bases as `midnight_curves::G1Affine`,
/// `E::Fr` scalars as `midnight_curves::Fq` and the backend's `G1Projective`
/// results as `E::G1`, which is only valid for this engine. Any other engine
/// has no GPU path and takes the CPU MSM, decided here before any GPU call.
/// `pairing::Engine: 'static`, so this is an exact `TypeId` comparison.
#[cfg(feature = "gpu")]
#[inline]
pub(crate) fn is_gpu_engine<E: Engine>() -> bool {
    std::any::TypeId::of::<E>() == std::any::TypeId::of::<midnight_curves::Bls12>()
}

/// These are the public parameters for the polynomial commitment scheme.
///
/// With the `gpu` feature, the points that commitments on the GPU have used
/// are also kept in the form it takes, on the host and, while there is room,
/// on the device (`GpuBases`). Clones share them, and `downsize` drops them.
#[derive(Clone)]
#[cfg_attr(not(feature = "gpu"), derive(Debug))]
pub struct ParamsKZG<E: Engine> {
    pub(crate) g: Vec<E::G1>,
    pub(crate) g_lagrange: Vec<E::G1>,
    pub(crate) g2: E::G2,
    pub(crate) s_g2: E::G2,

    /// `g` for the GPU.
    #[cfg(feature = "gpu")]
    pub(crate) g_gpu: Arc<GpuBases<E>>,
    /// `g_lagrange` for the GPU.
    #[cfg(feature = "gpu")]
    pub(crate) g_lagrange_gpu: Arc<GpuBases<E>>,
}

// GPU builds print the host fields alone, the SRS vectors by length. Other
// builds keep upstream's derived `Debug`.
#[cfg(feature = "gpu")]
impl<E: Engine> Debug for ParamsKZG<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParamsKZG")
            .field("g_len", &self.g.len())
            .field("g_lagrange_len", &self.g_lagrange.len())
            .field("g2", &self.g2)
            .field("s_g2", &self.s_g2)
            .finish()
    }
}

impl<E: Engine> Params for ParamsKZG<E> {
    fn max_k(&self) -> u32 {
        assert_eq!(self.g.len(), self.g_lagrange.len());

        self.g.len().ilog2()
    }

    fn downsize(&mut self, new_k: u32) {
        ParamsKZG::<E>::downsize(self, new_k)
    }
}

impl<E: Engine + Debug> ParamsKZG<E> {
    /// Downsize the current parameters to match a smaller `k`.
    pub fn downsize(&mut self, new_k: u32) {
        if self.max_k() == new_k {
            return;
        }

        let n = 1 << new_k;
        assert!(n < self.g_lagrange.len());
        self.g.truncate(n);
        self.g_lagrange = g_to_lagrange(&self.g, new_k);

        // What the GPU has is the old points', and clones share it.
        #[cfg(feature = "gpu")]
        {
            self.g_gpu = Default::default();
            self.g_lagrange_gpu = Default::default();
        }
    }

    /// Initializes parameters for the curve, draws toxic secret from given rng.
    /// MUST NOT be used in production.
    pub fn unsafe_setup<R: RngCore>(k: u32, rng: R) -> Self {
        // Largest root of unity exponent of the Engine is `2^E::Fr::S`, so we can
        // only support FFTs of polynomials below degree `2^E::Fr::S`.
        assert!(k <= E::Fr::S);
        let n: u64 = 1 << k;

        // Calculate g = [G1, [s] G1, [s^2] G1, ..., [s^(n-1)] G1] in parallel.
        let g1 = E::G1::generator();
        let s = <E::Fr>::random(rng);

        let mut g = vec![E::G1::identity(); n as usize];
        parallelize(&mut g, |g, start| {
            let mut current_g: E::G1 = g1;
            current_g *= s.pow_vartime([start as u64]);
            for g in g.iter_mut() {
                *g = current_g;
                current_g *= s;
            }
        });

        let mut g_lagrange = vec![E::G1::identity(); n as usize];
        let mut root = E::Fr::ROOT_OF_UNITY;
        for _ in k..E::Fr::S {
            root = root.square();
        }
        let n_inv = E::Fr::from(n).invert().expect("inversion should be ok for n = 1<<k");
        let multiplier = (s.pow_vartime([n]) - E::Fr::ONE) * n_inv;
        parallelize(&mut g_lagrange, |g, start| {
            for (idx, g) in g.iter_mut().enumerate() {
                let offset = start + idx;
                let root_pow = root.pow_vartime([offset as u64]);
                let scalar = multiplier * root_pow * (s - root_pow).invert().unwrap();
                *g = g1 * scalar;
            }
        });

        let g2 = E::G2::generator();
        let s_g2 = g2 * s;

        Self {
            g,
            g_lagrange,
            g2,
            s_g2,
            #[cfg(feature = "gpu")]
            g_gpu: Default::default(),
            #[cfg(feature = "gpu")]
            g_lagrange_gpu: Default::default(),
        }
    }

    /// Initializes parameters for the curve through existing parameters
    /// k, g, g_lagrange (optional), g2, s_g2
    pub fn from_parts(
        k: u32,
        g: Vec<E::G1>,
        g_lagrange: Option<Vec<E::G1>>,
        g2: E::G2,
        s_g2: E::G2,
    ) -> Self {
        Self {
            g_lagrange: match g_lagrange {
                Some(g_l) => g_l,
                None => g_to_lagrange(&g, k),
            },
            g,
            g2,
            s_g2,
            #[cfg(feature = "gpu")]
            g_gpu: Default::default(),
            #[cfg(feature = "gpu")]
            g_lagrange_gpu: Default::default(),
        }
    }

    /// Commits several Lagrange polynomials as one batch.
    ///
    /// The GPU computes its MSMs one after another; in Auto mode, while the
    /// process creates at most one proof, the CPU computes at the same time the
    /// share of the batch `split` plans for it. A batch too small for the GPU
    /// is committed one polynomial at a time, as `commit_lagrange` commits it.
    ///
    /// A GPU failure fails the proof, as in `commit_lagrange`
    /// ([`crate::gpu_accel::fail`]): the CPU computes the MSMs the routing or
    /// the plan gave it before the batch started, never one the GPU failed.
    /// Engines other than `midnight_curves::Bls12` have no GPU path and take
    /// the CPU MSM.
    #[cfg(feature = "gpu")]
    pub fn commit_lagrange_batch(
        &self,
        polys: &[&crate::poly::Polynomial<E::Fr, crate::poly::LagrangeCoeff>],
    ) -> Vec<E::G1>
    where
        E::G1Affine: crate::utils::arithmetic::CurveAffine<ScalarExt = E::Fr, CurveExt = E::G1>,
    {
        use crate::{
            gpu_accel::{fail, should_use_gpu, try_as_fq_slice},
            poly::kzg::{
                msm::{msm_cpu, BLST_MAX_POINTS},
                split,
            },
        };

        // The CPU MSM of `commit_lagrange`: for an engine without a GPU path,
        // below the threshold, and for the CPU's planned share of a batch.
        let cpu_msm = |scalars: &[E::Fr], bases: &[E::G1]| -> E::G1 {
            // cpu: routed
            msm_cpu::<E::G1Affine>(scalars, bases)
        };
        let cpu_commit = |scalars: &[E::Fr]| cpu_msm(scalars, &self.g_lagrange[0..scalars.len()]);
        // On the GPU, or the proof fails.
        let gpu_commit = |scalars: &[E::Fr]| -> E::G1 {
            let committed = self.g_lagrange_gpu.commit(&self.g_lagrange, scalars);
            committed.unwrap_or_else(|e| fail(e))
        };

        if polys.is_empty() {
            return vec![];
        }
        assert!(polys.iter().all(|poly| self.g_lagrange.len() >= poly.len()));

        // Only midnight BLS12-381 has a GPU path (see `is_gpu_engine`).
        if !is_gpu_engine::<E>() {
            return polys.iter().map(|poly| cpu_commit(poly)).collect();
        }

        // A batch of several MSMs that route to the GPU (by the size of each).
        let individual_size = polys[0].len();
        let batch_count = polys.len();
        let on_gpu = batch_count > 1 && should_use_gpu(individual_size);

        #[cfg(feature = "trace-kzg")]
        if batch_count > 1 {
            eprintln!(
                "[KZG::batch] {} polys × {} points = {} total work, on_gpu={}",
                batch_count,
                individual_size,
                batch_count * individual_size,
                on_gpu
            );
        }

        let scalars: Vec<&[E::Fr]> = polys.iter().map(|poly| &***poly).collect();
        if on_gpu {
            #[cfg(feature = "trace-kzg")]
            eprintln!(
                "[KZG::batch] Using the batch path for {} Lagrange commits",
                polys.len()
            );

            // Before the batch is timed: the split learns from what MSMs take.
            self.g_lagrange_gpu.keep(&self.g_lagrange).unwrap_or_else(|e| fail(e));

            // In Auto mode, while the process creates at most one proof, the
            // CPU takes the share of the batch the split plans for it (see
            // `split`), in a thread of its own; otherwise, and in forced GPU
            // mode, every MSM stays on the GPU. So do MSMs above BLST's range:
            // the CPU has another algorithm for them, which no sample tells
            // of. The commitments do not depend on which device computes them.
            let classes: Vec<split::MsmClass> = scalars
                .iter()
                .map(|s| split::MsmClass::of(try_as_fq_slice(s).expect("E is Bls12")))
                .collect();
            let split::Share { on_cpu, probe } = if midnight_bls12_381_cuda::config::device_type()
                == midnight_bls12_381_cuda::config::DeviceType::Auto
                && split::cpu_share_allowed()
                && individual_size <= BLST_MAX_POINTS
            {
                split::plan(&classes)
            } else {
                split::Share::none(scalars.len())
            };
            #[cfg(feature = "trace-kzg")]
            eprintln!(
                "[KZG::batch] split: {} of {} MSMs on the CPU",
                on_cpu.iter().filter(|c| **c).count(),
                scalars.len()
            );
            // A GPU failure leaves this scope with the proof's failure once the
            // CPU's thread has finished its share (a scope joins its threads
            // before it lets a panic of its body continue).
            let (results, cpu_times, gpu_time) = std::thread::scope(|scope| {
                let cpu_share = (probe.is_some() || on_cpu.contains(&true)).then(|| {
                    scope.spawn(|| {
                        let computed: Vec<_> = on_cpu
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| **c)
                            .map(|(i, _)| {
                                let start = std::time::Instant::now();
                                let r = cpu_commit(scalars[i]);
                                (i, r, start.elapsed())
                            })
                            .collect();
                        let probed = probe.map(|i| {
                            let time = split::time_on_sample(scalars[i], &self.g_lagrange, cpu_msm);
                            (classes[i], time)
                        });
                        (computed, probed)
                    })
                });
                let start = std::time::Instant::now();
                let mut results: Vec<Option<E::G1>> = vec![None; scalars.len()];
                for i in (0..scalars.len()).filter(|&i| !on_cpu[i]) {
                    results[i] = Some(gpu_commit(scalars[i]));
                }
                let gpu_time = start.elapsed();
                let (computed, probed) = match cpu_share {
                    Some(worker) => {
                        worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    }
                    None => (Vec::new(), None),
                };
                let mut cpu_times: Vec<_> = probed.into_iter().collect();
                for (i, r, t) in computed {
                    results[i] = Some(r);
                    cpu_times.push((classes[i], t));
                }
                (results, cpu_times, gpu_time)
            });
            split::record_batch(&classes, &on_cpu, &cpu_times, gpu_time);
            return results
                .into_iter()
                .map(|r| r.expect("every MSM of the batch was computed"))
                .collect();
        }

        // One polynomial at a time, as `commit_lagrange` commits each.
        scalars
            .into_iter()
            .map(|scalars| {
                if should_use_gpu(scalars.len()) {
                    gpu_commit(scalars)
                } else {
                    cpu_commit(scalars)
                }
            })
            .collect()
    }

    /// Returns the committed lagrange polynomials of these KZG params.
    pub fn g_lagrange(&self) -> &[E::G1] {
        &self.g_lagrange
    }

    /// Returns generator on G2
    pub fn g2(&self) -> E::G2 {
        self.g2
    }

    /// Returns \[τ\]₂, a commitment to τ in G2.
    pub fn s_g2(&self) -> E::G2 {
        self.s_g2
    }

    /// Writes parameters to buffer
    pub fn write_custom<W: io::Write>(&self, writer: &mut W, format: SerdeFormat) -> io::Result<()>
    where
        E::G1: Curve + ProcessedSerdeObject,
        E::G2: Curve + ProcessedSerdeObject,
    {
        writer.write_all(&self.g.len().ilog2().to_le_bytes())?;
        for el in self.g.iter() {
            el.write(writer, format)?;
        }
        for el in self.g_lagrange.iter() {
            el.write(writer, format)?;
        }
        self.g2.write(writer, format)?;
        self.s_g2.write(writer, format)?;
        Ok(())
    }

    /// Reads params from a buffer.
    pub fn read_custom<R: io::Read>(reader: &mut R, format: SerdeFormat) -> io::Result<Self>
    where
        E::G1: Curve + ProcessedSerdeObject,
        E::G2: Curve + ProcessedSerdeObject,
    {
        let mut k = [0u8; 4];
        reader.read_exact(&mut k[..])?;
        let k = u32::from_le_bytes(k);
        let n = 1 << k;

        let (g, g_lagrange) = match format {
            SerdeFormat::Processed => {
                use group::GroupEncoding;
                let load_points_from_file_parallelly =
                    |reader: &mut R| -> io::Result<Vec<Option<E::G1>>> {
                        let mut points_compressed =
                            vec![<<E as Engine>::G1 as GroupEncoding>::Repr::default(); n];
                        for points_compressed in points_compressed.iter_mut() {
                            reader.read_exact((*points_compressed).as_mut())?;
                        }

                        let mut points = vec![Option::<E::G1>::None; n];
                        parallelize(&mut points, |points, chunks| {
                            for (i, point) in points.iter_mut().enumerate() {
                                *point =
                                    Option::from(E::G1::from_bytes(&points_compressed[chunks + i]));
                            }
                        });
                        Ok(points)
                    };

                let g = load_points_from_file_parallelly(reader)?;
                let g: Vec<<E as Engine>::G1> = g
                    .iter()
                    .map(|point| point.ok_or_else(|| io::Error::other("invalid point encoding")))
                    .collect::<Result<_, _>>()?;
                let g_lagrange = load_points_from_file_parallelly(reader)?;
                let g_lagrange: Vec<<E as Engine>::G1> = g_lagrange
                    .iter()
                    .map(|point| point.ok_or_else(|| io::Error::other("invalid point encoding")))
                    .collect::<Result<_, _>>()?;
                (g, g_lagrange)
            }
            SerdeFormat::RawBytes => {
                let g = (0..n)
                    .map(|_| <E::G1 as ProcessedSerdeObject>::read(reader, format))
                    .collect::<Result<Vec<_>, _>>()?;
                let g_lagrange = (0..n)
                    .map(|_| <E::G1 as ProcessedSerdeObject>::read(reader, format))
                    .collect::<Result<Vec<_>, _>>()?;
                (g, g_lagrange)
            }
            SerdeFormat::RawBytesUnchecked => {
                // avoid try branching for performance
                let g = (0..n)
                    .map(|_| <E::G1 as ProcessedSerdeObject>::read(reader, format).unwrap())
                    .collect::<Vec<_>>();
                let g_lagrange = (0..n)
                    .map(|_| <E::G1 as ProcessedSerdeObject>::read(reader, format).unwrap())
                    .collect::<Vec<_>>();
                (g, g_lagrange)
            }
        };

        let g2 = E::G2::read(reader, format)?;
        let s_g2 = E::G2::read(reader, format)?;

        Ok(Self {
            g,
            g_lagrange,
            g2,
            s_g2,
            #[cfg(feature = "gpu")]
            g_gpu: Default::default(),
            #[cfg(feature = "gpu")]
            g_lagrange_gpu: Default::default(),
        })
    }
}

// TODO: see the issue at https://github.com/appliedzkp/halo2/issues/45
// So we probably need much smaller verifier key. However for new bases in g1
// should be in verifier keys.
/// KZG multi-open verification parameters
#[derive(Clone, Debug)]
pub struct ParamsVerifierKZG<E: MultiMillerLoop> {
    pub(crate) s_g2: E::G2,
    pub(crate) n_g2_prepared: E::G2Prepared,
    pub(crate) s_g2_prepared: E::G2Prepared,
}

impl<E: MultiMillerLoop + Debug> ParamsVerifierKZG<E>
where
    E::G2: Curve + ProcessedSerdeObject,
{
    /// Returns \[τ\]₂, a commitment to τ in G2.
    pub fn s_g2(&self) -> E::G2 {
        self.s_g2
    }

    /// Writes parameters to buffer
    pub fn write<W: io::Write>(&self, writer: &mut W, format: SerdeFormat) -> io::Result<()> {
        self.s_g2.write(writer, format)?;
        Ok(())
    }

    /// Reads params from a buffer.
    pub fn read<R: io::Read>(reader: &mut R, format: SerdeFormat) -> io::Result<Self> {
        let s_g2 = E::G2::read(reader, format)?;
        let s_g2_prepared = E::G2Prepared::from(s_g2.into());
        let n_g2_prepared = E::G2Prepared::from(-E::G2Affine::generator());

        Ok(Self {
            s_g2,
            n_g2_prepared,
            s_g2_prepared,
        })
    }
}

impl<E: MultiMillerLoop + Debug> ParamsKZG<E> {
    /// Consume the prover parameters into verifier parameters. Need to specify
    /// the size of public inputs.
    pub fn verifier_params(&self) -> ParamsVerifierKZG<E> {
        let n_g2_prepared = E::G2Prepared::from((-self.g2).into());
        let s_g2_prepared = E::G2Prepared::from(self.s_g2.into());
        ParamsVerifierKZG {
            s_g2: self.s_g2,
            n_g2_prepared,
            s_g2_prepared,
        }
    }
}

#[cfg(test)]
mod test {
    use rand_core::OsRng;

    /// GPU builds print the host fields (the device caches have no `Debug`).
    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_params_print_their_host_fields() {
        let params: ParamsKZG<midnight_curves::Bls12> = ParamsKZG::unsafe_setup(2, OsRng);
        let printed = format!("{params:?}");
        assert!(
            printed.starts_with("ParamsKZG { g_len: 4, g_lagrange_len: 4, g2: "),
            "{printed}"
        );
        assert!(printed.contains(", s_g2: "), "{printed}");
    }

    use crate::{
        poly::{
            commitment::PolynomialCommitmentScheme,
            kzg::{params::ParamsKZG, KZGCommitmentScheme},
        },
        utils::SerdeFormat,
    };

    #[test]
    fn test_commit_lagrange() {
        const K: u32 = 6;

        use midnight_curves::{Bls12, Fq};

        use crate::poly::EvaluationDomain;

        let params: ParamsKZG<Bls12> = ParamsKZG::unsafe_setup(K, OsRng);
        let domain = EvaluationDomain::new(1, K);

        let mut a = domain.empty_lagrange();

        for (i, a) in a.iter_mut().enumerate() {
            *a = Fq::from(i as u64);
        }

        let b = domain.lagrange_to_coeff(a.clone());

        let tmp = KZGCommitmentScheme::commit_lagrange(&params, &a);
        let commitment = KZGCommitmentScheme::commit(&params, &b);

        assert_eq!(commitment, tmp);
    }

    #[test]
    fn test_parameter_serialisation_roundtrip() {
        const K: u32 = 4;

        use midnight_curves::Bls12;

        let params0: ParamsKZG<Bls12> = ParamsKZG::unsafe_setup(K, OsRng);
        let mut data = vec![];
        ParamsKZG::write_custom(&params0, &mut data, SerdeFormat::RawBytesUnchecked).unwrap();
        let params1 =
            ParamsKZG::<Bls12>::read_custom::<_>(&mut &data[..], SerdeFormat::RawBytesUnchecked)
                .unwrap();

        assert_eq!(params0.g.len(), params1.g.len());
        assert_eq!(params0.g_lagrange.len(), params1.g_lagrange.len());

        assert_eq!(params0.g, params1.g);
        assert_eq!(params0.g_lagrange, params1.g_lagrange);
        assert_eq!(params0.g2, params1.g2);
        assert_eq!(params0.s_g2, params1.s_g2);
    }
}
