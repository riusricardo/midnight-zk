//! GPU correctness tests (GATE 0).
//!
//! These assert that enabling GPU acceleration never changes a computed result.
//! The transforms of `FftDomain` must give exactly the values of
//! midnight-curves' CPU transforms, in every direction, at sizes the routing
//! sends to the GPU, with the GPU doing the work (op counts) and nothing
//! falling back. Two past failures of GPU proving that no test caught at the
//! time are guarded here:
//!   * C1 — an inverse transform ran a FORWARD NTT on the GPU (it discarded the
//!     inverse root).
//!   * R1 — the GPU NTT domain was seeded with ICICLE's own root of unity, a
//!     different primitive 2^32-th root than
//!     `midnight_curves::Fq::ROOT_OF_UNITY`, so every GPU NTT was a permutation
//!     of the CPU basis.
//!
//! The CPU references call midnight-curves directly: under forced GPU mode this
//! crate's own transforms run on the GPU.
//!
//!   ICICLE_BACKEND_INSTALL_DIR=<backend install> MIDNIGHT_GPU_STRICT=1 \
//!     cargo test --test gpu_correctness --features gpu --release

#![cfg(feature = "gpu")]

mod common;

use common::{expect_gpu_ops, gpu_ntt_k, gpu_test};
use ff::{Field, WithSmallOrderMulGroup};
use midnight_curves::{Fq, fft};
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

/// R1 canary: the GPU forward NTT (`coeff_to_lagrange`) must equal curves' CPU
/// FFT element-wise. This fails if the GPU domain is seeded with a root that
/// differs from midnight_curves'.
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

/// C1 canary: the GPU inverse NTT (`lagrange_to_coeff`) must equal a CPU
/// inverse, and the forward/inverse pair must round-trip.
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
        assert_eq!(
            &*gpu_coeff,
            cpu.as_slice(),
            "GPU inverse NTT != CPU at k={k}"
        );

        let back = expect_gpu_ops(&[OpKind::Ntt], || fft_domain.coeff_to_lagrange(gpu_coeff));
        assert_eq!(
            &*back,
            evals.as_slice(),
            "GPU ifft/fft round-trip failed at k={k}"
        );
    }
}

/// The extended-domain transforms. `coeff_to_extended` runs the full GPU NTT
/// where the CPU runs curves' pruned DIF (it skips the zero-padded subtrees);
/// both must give the same values. Then the GPU inverse over the extended
/// domain must bring them back: `extended_to_coeff` to the coefficients,
/// `extended_to_lagrange` to the evaluations.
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

        // CPU: into the coset (coefficient i times zeta^i, and zeta^3 = 1),
        // zero-padded, then the pruned transform with the extended domain's
        // twiddles.
        let zeta = [Fq::ONE, Fq::ZETA, Fq::ZETA.square()];
        let mut cpu: Vec<Fq> = coeffs.iter().enumerate().map(|(i, c)| c * zeta[i % 3]).collect();
        cpu.resize(domain.extended_len(), Fq::ZERO);
        let twiddles = fft::compute_twiddles(&domain.get_extended_omega(), extended_k);
        fft::fft_coeff_to_extended(&mut cpu, &twiddles, extended_k, n);
        assert_eq!(
            &*gpu,
            cpu.as_slice(),
            "GPU coeff_to_extended != CPU (j={j}, k={k})"
        );

        let back = expect_gpu_ops(&[OpKind::Ntt], || fft_domain.extended_to_coeff(gpu.clone()));
        let mut padded = coeffs.clone();
        padded.resize(domain.extended_len(), Fq::ZERO);
        assert_eq!(
            back, padded,
            "GPU extended_to_coeff round-trip failed (j={j}, k={k})"
        );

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

// =============================================================================
// End-to-end: a full GPU-accelerated proof must VERIFY.
// =============================================================================

mod e2e {
    use blake2b_simd::State as Blake2bState;
    use midnight_curves::Bls12;
    use midnight_proofs::{
        circuit::{Layouter, SimpleFloorPlanner, Value},
        plonk::{
            Advice, Circuit, Column, ConstraintSystem, Constraints, Error, Selector, TableColumn,
            create_proof as create_plonk_proof, keygen_pk, keygen_vk,
            prepare as prepare_plonk_proof,
        },
        poly::{
            Rotation,
            commitment::Guard,
            kzg::{KZGCommitmentScheme, params::ParamsKZG},
        },
        transcript::{CircuitTranscript, Transcript},
    };

    use super::*;
    use crate::common::{Verdict, gpu_msm_k, tamper_first_commitment};

    /// The size of the lookup table: column 5 holds its row modulo this.
    const TABLE: usize = 256;

    /// Domain-filling circuit: 8 advice columns over half the domain, so the
    /// polynomials have the domain's size and the GPU NTT and MSM paths run.
    /// Its gates are not identically zero (a2 = a0 * a1, and a3 on the next
    /// row = a3 + a0), a copy constraint ties a4 to a0 (the permutation
    /// argument), and a5 is looked up in a table of `TABLE` values (the
    /// LogUp argument, every table value used), so the quotient, the
    /// extended-domain NTTs, the delta and double-delta commitments and the
    /// quotient's evaluation must be right for the proof to verify.
    #[derive(Clone)]
    struct DomainFillingCircuit {
        k: u32,
        fill_ratio: f64,
    }

    #[derive(Clone, Debug)]
    struct DomainFillingConfig {
        advice_cols: Vec<Column<Advice>>,
        selector: Selector,
        table: TableColumn,
    }

    /// The witness of column `col` at `row` (rows < `rows` are constrained).
    fn witness(col: usize, row: usize) -> Fq {
        let (a0, a1) = (Fq::from(row as u64 + 1), Fq::from(row as u64 + 2));
        match col {
            0 | 4 => a0,
            1 => a1,
            2 => a0 * a1,
            3 => Fq::from((row * (row + 1) / 2) as u64), // sum of a0 over the rows before
            5 => Fq::from((row % TABLE) as u64),
            _ => Fq::from((row + col + 1) as u64),
        }
    }

    impl Circuit<Fq> for DomainFillingCircuit {
        type Config = DomainFillingConfig;
        type FloorPlanner = SimpleFloorPlanner;
        #[cfg(feature = "circuit-params")]
        type Params = ();

        fn without_witnesses(&self) -> Self {
            self.clone()
        }

        fn configure(meta: &mut ConstraintSystem<Fq>) -> Self::Config {
            let advice_cols: Vec<_> = (0..8).map(|_| meta.advice_column()).collect();
            let selector = meta.complex_selector();
            let table = meta.lookup_table_column();
            meta.enable_equality(advice_cols[0]);
            meta.enable_equality(advice_cols[4]);
            meta.create_gate("domain_fill", |vc| {
                let a0 = vc.query_advice(advice_cols[0], Rotation::cur());
                let a1 = vc.query_advice(advice_cols[1], Rotation::cur());
                let a2 = vc.query_advice(advice_cols[2], Rotation::cur());
                let a3 = vc.query_advice(advice_cols[3], Rotation::cur());
                let a3_next = vc.query_advice(advice_cols[3], Rotation::next());
                Constraints::with_selector(selector, vec![a2 - a0.clone() * a1, a3_next - a3 - a0])
            });
            meta.lookup("a5 in the table", Some(selector), |vc| {
                vec![(vc.query_advice(advice_cols[5], Rotation::cur()), table)]
            });
            DomainFillingConfig {
                advice_cols,
                selector,
                table,
            }
        }

        fn synthesize(
            &self,
            config: Self::Config,
            mut layouter: impl Layouter<Fq>,
        ) -> Result<(), Error> {
            layouter.assign_table(
                || "table",
                |mut table| {
                    for value in 0..TABLE {
                        table.assign_cell(
                            || "table value",
                            config.table,
                            value,
                            || Value::known(Fq::from(value as u64)),
                        )?;
                    }
                    Ok(())
                },
            )?;
            layouter.assign_region(
                || "domain_fill_region",
                |mut region| {
                    let domain_size = 1usize << self.k;
                    let rows_to_fill = ((domain_size as f64) * self.fill_ratio) as usize;
                    for row in 0..rows_to_fill {
                        config.selector.enable(&mut region, row)?;
                        let mut cells = Vec::with_capacity(config.advice_cols.len());
                        for (col_idx, col) in config.advice_cols.iter().enumerate() {
                            cells.push(region.assign_advice(
                                || format!("a[{col_idx}][{row}]"),
                                *col,
                                row,
                                || Value::known(witness(col_idx, row)),
                            )?);
                        }
                        if row == 0 {
                            region.constrain_equal(cells[0].cell(), cells[4].cell())?;
                        }
                    }
                    // The rotation reads a3 one row past the last constrained row.
                    region.assign_advice(
                        || "a[3] after the last row",
                        config.advice_cols[3],
                        rows_to_fill,
                        || Value::known(witness(3, rows_to_fill)),
                    )?;
                    Ok(())
                },
            )
        }
    }

    /// Proves the circuit at `k` with GPU MSMs and NTTs on this fork's backend
    /// line and no fallback, then checks the proof with BLST's pairing check
    /// (`common::Verdict`, independent of the crate's verifier code) and with
    /// the verifier itself. Both must reject the same proof with its first
    /// commitment moved to another valid point: it still parses, so the
    /// rejection comes from the pairing.
    fn prove_and_verify(k: u32) {
        let mut rng = ChaCha8Rng::seed_from_u64(42 + k as u64);
        let params = ParamsKZG::<Bls12>::unsafe_setup(k, &mut rng);
        let circuit = DomainFillingCircuit { k, fill_ratio: 0.5 };

        let vk =
            keygen_vk::<_, KZGCommitmentScheme<Bls12>, _>(&params, &circuit).expect("keygen_vk");
        let pk = keygen_pk(vk, &circuit).expect("keygen_pk");

        let mut transcript = CircuitTranscript::<Blake2bState>::init();
        expect_gpu_ops(&[OpKind::Msm, OpKind::Ntt], || {
            create_plonk_proof::<_, KZGCommitmentScheme<Bls12>, _, _>(
                &params,
                &pk,
                &circuit,
                #[cfg(feature = "committed-instances")]
                0,
                &[],
                &mut transcript,
                &mut rng,
            )
        })
        .expect("create_proof");
        let proof = transcript.finalize();

        let prepare = |bytes: &[u8]| {
            let mut vt = CircuitTranscript::<Blake2bState>::init_from_bytes(bytes);
            prepare_plonk_proof::<_, KZGCommitmentScheme<Bls12>, _>(
                pk.get_vk(),
                #[cfg(feature = "committed-instances")]
                &[],
                &[],
                &mut vt,
            )
        };
        let verifies = |bytes: &[u8]| {
            prepare(bytes)
                .expect("the proof parses")
                .verify(&params.verifier_params())
                .is_ok()
        };
        let tampered = tamper_first_commitment(&proof);
        assert_eq!(
            Verdict::of(&params, prepare(&proof)),
            Verdict::Accepted,
            "GPU-generated proof, k={k}"
        );
        assert_eq!(
            Verdict::of(&params, prepare(&tampered)),
            Verdict::Rejected,
            "a proof with a moved commitment, k={k}"
        );
        assert!(
            verifies(&proof),
            "the verifier rejects the GPU-generated proof, k={k}"
        );
        assert!(
            !verifies(&tampered),
            "the verifier accepts a proof with a moved commitment, k={k}"
        );
    }

    /// From the smallest size both crossovers send to the GPU: every proof
    /// launches GPU MSMs and NTTs on this fork's backend line, with no
    /// fallback.
    #[test]
    fn gpu_full_proof_verifies() {
        let Some(_gpu) = gpu_test() else { return };
        let k0 = gpu_msm_k(gpu_ntt_k(12));
        for k in [k0, k0 + 2, k0 + 4] {
            prove_and_verify(k);
        }
    }
}
