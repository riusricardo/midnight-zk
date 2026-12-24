//! GPU proof fidelity: a GPU-built prover must produce the same proof BYTES as
//! the CPU prover, not merely a proof that verifies.
//!
//! The GPU computes commitments, FFTs and the quotient numerator in place of
//! the CPU; that is correct only if every commitment is the same group element,
//! every polynomial the same values, and every random draw and transcript write
//! happens in upstream's order. `gpu_correctness` and `gpu_quotient` check that
//! GPU proofs verify; this test checks they are identical to CPU proofs, on one
//! circuit at a GPU size that reaches every GPU path:
//!   * copy constraints over 6 advice and both instance columns (several
//!     permutation sets, the last one partial);
//!   * three LogUp arguments: a single column, a batched lookup of 7 columns
//!     (several chunks) and a lookup of a pair of columns into two tables;
//!   * a plain gate and two additive-selector gates (two trashcans);
//!   * a committed instance column beside a plain one.
//!
//! The prover's bytes are a function of the circuit and the prover's rng
//! except for the quotient limbs' blinders, which upstream draws from `OsRng`.
//! The test-only feature `deterministic-quotient` draws them from the prover's
//! rng, a seeded ChaCha here, so this test needs it:
//!
//!   cargo test --release --features deterministic-quotient \
//!     --test gpu_proof_fidelity -- --nocapture
//!
//! Every run, on any device and with or without `gpu`, asserts that the
//! proof's blake2b-128 is `EXPECTED_DIGEST`, the bytes of the CPU prover: a
//! build without `gpu`, whose prover is upstream's apart from the blinders'
//! source. After a change that legitimately moves them (upstream's prover, a
//! dependency in `Cargo.lock`), check that pristine upstream with the
//! feature's change applied prints the same value, then regenerate the
//! constant from a build without `gpu`, which prints it.
//!
//! To locate a difference, compare CPU and GPU byte by byte across two
//! processes (the device is fixed per process):
//!
//!   MIDNIGHT_DEVICE=cpu FIDELITY_DUMP=/tmp/cpu.bin <test binary> --nocapture
//!   MIDNIGHT_DEVICE=gpu FIDELITY_EXPECT=/tmp/cpu.bin \
//!     <test binary> --nocapture
//!
//! `FIDELITY_DUMP` writes the proof bytes; `FIDELITY_EXPECT` asserts byte
//! equality with a previous dump. The proof is always checked with the
//! verifier's pairing computed with BLST alone, and a proof with a moved
//! commitment must be rejected. Byte equality also covers the verifying key:
//! the transcript starts with its hash.
//!
//! Where the routing sends the proof's operations to the GPU (forced GPU
//! mode, and Auto when the circuit reaches both crossovers), the proof must
//! also have run on it: this fork's backend line launched MSMs, NTTs and the
//! quotient evaluation (op counters). A device mode that needs a GPU it cannot
//! use fails the test; only `MIDNIGHT_DEVICE=cpu` proves on the CPU.

#![cfg(all(feature = "committed-instances", feature = "deterministic-quotient"))]

mod common;

use blake2b_simd::State as Blake2bState;
use midnight_curves::{Bls12, Fq};
use midnight_proofs::{
    circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Constraints, Error, Expression, Instance,
        Selector, TableColumn, VirtualCells, commit_to_instances, create_proof, keygen_pk,
        keygen_vk_with_k, prepare,
    },
    poly::{
        Rotation,
        commitment::Guard,
        kzg::{KZGCommitmentScheme, params::ParamsKZG},
    },
    transcript::{CircuitTranscript, Transcript},
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

type Scheme = KZGCommitmentScheme<Bls12>;

const K: u32 = 14;
/// Rows carrying the circuit (half the domain).
const ROWS: usize = 1 << (K - 1);
/// The lookup tables have this many rows, and the witnesses repeat with this
/// period.
const PERIOD: usize = 256;
/// Advice columns `x`; the first `EQ` have copy constraints.
const X: usize = 7;
const EQ: usize = 6;

/// blake2b-128 of the CPU prover's proof (see the module docs).
const EXPECTED_DIGEST: &str = "10195971303355b3637abaeeb849ea38";

#[derive(Clone, Debug)]
struct FidelityConfig {
    x: [Column<Advice>; X],
    s: Column<Advice>,
    p: [Column<Advice>; 2],
    committed: Column<Instance>,
    public: Column<Instance>,
    t0: TableColumn,
    t1: TableColumn,
    q: Selector,
    q_lookup: Selector,
    q_trash: [Selector; 2],
}

/// `x_j` on row `i` is `((i + j) * 37 + seed) mod PERIOD`: a cell equals the
/// one PERIOD rows below it and, in the next column, the one a row above it
/// (copy constraints between equal values), every value lies in the table
/// `t0 = 0..PERIOD`, and `x_1 = x_0 + 37 mod PERIOD` on every row (the pair
/// lookup into `(t0, t1)`).
#[derive(Clone, Debug)]
struct FidelityCircuit {
    seed: u64,
}

impl FidelityCircuit {
    fn x(&self, column: usize, row: usize) -> u64 {
        ((row + column) as u64 * 37 + self.seed) % PERIOD as u64
    }

    /// The committed instance column `(x_0, x_1)` of row 0 and the plain one,
    /// `x_2` of row 0.
    fn instances(&self) -> [Vec<Fq>; 2] {
        [
            vec![Fq::from(self.x(0, 0)), Fq::from(self.x(1, 0))],
            vec![Fq::from(self.x(2, 0))],
        ]
    }
}

impl Circuit<Fq> for FidelityCircuit {
    type Config = FidelityConfig;
    type FloorPlanner = SimpleFloorPlanner;
    #[cfg(feature = "circuit-params")]
    type Params = ();

    fn without_witnesses(&self) -> Self {
        self.clone()
    }

    fn configure(meta: &mut ConstraintSystem<Fq>) -> FidelityConfig {
        // Committed instance columns come first.
        let committed = meta.instance_column();
        let public = meta.instance_column();
        let x: [Column<Advice>; X] = std::array::from_fn(|_| meta.advice_column());
        let s = meta.advice_column();
        let p: [Column<Advice>; 2] = std::array::from_fn(|_| meta.advice_column());
        for &column in &x[..EQ] {
            meta.enable_equality(column);
        }
        meta.enable_equality(committed);
        meta.enable_equality(public);
        let (t0, t1) = (meta.lookup_table_column(), meta.lookup_table_column());
        let q = meta.selector();
        let q_lookup = meta.complex_selector();
        // Additive selectors (trashcans) must be complex selectors.
        let q_trash: [Selector; 2] = std::array::from_fn(|_| meta.complex_selector());

        let cur = |meta: &mut VirtualCells<'_, Fq>, column: Column<Advice>| {
            meta.query_advice(column, Rotation::cur())
        };
        meta.create_gate("s = x0 * x1", |meta| {
            let (a, b, s) = (cur(meta, x[0]), cur(meta, x[1]), cur(meta, s));
            Constraints::with_selector(q, vec![a * b - s])
        });
        for (t, (&p_t, &q_t)) in p.iter().zip(&q_trash).enumerate() {
            meta.create_gate("p = x0 * x1 + t + 1 (trashcan)", |meta| {
                let (a, b, p) = (cur(meta, x[0]), cur(meta, x[1]), cur(meta, p_t));
                let t = Expression::Constant(Fq::from(t as u64 + 1));
                Constraints::with_additive_selector(q_t, vec![a * b + t - p])
            });
        }
        meta.lookup("x0 in t0", Some(q_lookup), |meta| {
            vec![(cur(meta, x[0]), t0)]
        });
        meta.batched_lookup("x in t0", Some(q_lookup), |meta| {
            vec![(x.iter().map(|&c| cur(meta, c)).collect(), t0)]
        });
        meta.lookup("(x0, x1) in (t0, t1)", Some(q_lookup), |meta| {
            vec![(cur(meta, x[0]), t0), (cur(meta, x[1]), t1)]
        });

        FidelityConfig {
            x,
            s,
            p,
            committed,
            public,
            t0,
            t1,
            q,
            q_lookup,
            q_trash,
        }
    }

    fn synthesize(
        &self,
        config: FidelityConfig,
        mut layouter: impl Layouter<Fq>,
    ) -> Result<(), Error> {
        let v = |v: u64| Value::known(Fq::from(v));
        layouter.assign_table(
            || "tables",
            |mut table| {
                for t in 0..PERIOD {
                    table.assign_cell(|| "t0", config.t0, t, || v(t as u64))?;
                    table.assign_cell(
                        || "t1",
                        config.t1,
                        t,
                        || v((t as u64 + 37) % PERIOD as u64),
                    )?;
                }
                Ok(())
            },
        )?;
        let cells = layouter.assign_region(
            || "main",
            |mut region| {
                let mut cells: Vec<Vec<AssignedCell<Fq, Fq>>> = vec![Vec::new(); EQ];
                for i in 0..ROWS {
                    config.q.enable(&mut region, i)?;
                    config.q_lookup.enable(&mut region, i)?;
                    // The trashcans on alternate rows each, so their selectors
                    // differ.
                    config.q_trash[i % 2].enable(&mut region, i)?;
                    let x: [u64; X] = std::array::from_fn(|j| self.x(j, i));
                    for (j, &column) in config.x.iter().enumerate() {
                        let cell = region.assign_advice(|| "x", column, i, || v(x[j]))?;
                        if j < EQ {
                            cells[j].push(cell);
                        }
                    }
                    region.assign_advice(|| "s", config.s, i, || v(x[0] * x[1]))?;
                    for (t, &column) in config.p.iter().enumerate() {
                        region.assign_advice(
                            || "p",
                            column,
                            i,
                            || v(x[0] * x[1] + t as u64 + 1),
                        )?;
                    }
                }
                for j in 0..EQ {
                    for i in 0..ROWS - PERIOD {
                        region.constrain_equal(cells[j][i].cell(), cells[j][i + PERIOD].cell())?;
                    }
                    if j + 1 < EQ {
                        for i in 0..ROWS - 1 {
                            region
                                .constrain_equal(cells[j][i + 1].cell(), cells[j + 1][i].cell())?;
                        }
                    }
                }
                Ok(cells)
            },
        )?;
        layouter.constrain_instance(cells[0][0].cell(), config.committed, 0)?;
        layouter.constrain_instance(cells[1][0].cell(), config.committed, 1)?;
        layouter.constrain_instance(cells[2][0].cell(), config.public, 0)
    }
}

#[test]
fn gpu_proof_bytes_match_cpu() {
    let device = std::env::var("MIDNIGHT_DEVICE").unwrap_or_else(|_| "auto".into());
    #[cfg(feature = "gpu")]
    let on_gpu = {
        use midnight_bls12_381_cuda::{
            config::{DeviceType, device_type},
            min_gpu_size, min_ntt_gpu_size,
        };
        let mode = device_type();
        let gpu_msm = midnight_bls12_381_cuda::should_use_gpu(1 << K)
            .expect("the device mode needs a GPU that cannot be used");
        if mode == DeviceType::Cpu {
            assert!(
                !gpu_msm,
                "MIDNIGHT_DEVICE=cpu must keep every MSM on the CPU"
            );
        }
        // The proof must run on the GPU in forced GPU mode always, and in Auto
        // mode when K reaches both crossovers (the routing rule, written out).
        mode == DeviceType::Gpu
            || (mode == DeviceType::Auto && (1usize << K) >= min_gpu_size().max(min_ntt_gpu_size()))
    };

    let params = ParamsKZG::<Bls12>::unsafe_setup(K, ChaCha8Rng::seed_from_u64(0xF1DE));
    let circuit = FidelityCircuit { seed: 1 };
    let vk = keygen_vk_with_k::<_, Scheme, _>(&params, &circuit, K).expect("keygen_vk");
    let pk = keygen_pk(vk, &circuit).expect("keygen_pk");

    // The circuit reaches the shapes the module docs claim.
    let cs = pk.get_vk().cs();
    let (columns, set) = (cs.permutation().get_columns().len(), cs.degree() - 2);
    assert!(
        columns > set && columns % set != 0,
        "{columns} permutation columns in sets of {set}: not several sets, the last partial"
    );
    let chunks: Vec<usize> = cs.lookups().iter().map(|l| l.num_chunks(cs.degree())).collect();
    assert!(
        chunks.len() == 3 && chunks.iter().any(|&c| c > 1),
        "LogUp chunks per argument: {chunks:?}"
    );
    assert_eq!(cs.trashcans().len(), 2, "trashcans");

    let [committed, public] = circuit.instances();
    let prove = || {
        let mut transcript = CircuitTranscript::<Blake2bState>::init();
        create_proof::<Fq, Scheme, _, _>(
            &params,
            &pk,
            &circuit,
            1,
            &[&committed, &public],
            &mut transcript,
            ChaCha8Rng::seed_from_u64(0x5EED),
        )
        .expect("create_proof");
        transcript.finalize()
    };
    #[cfg(feature = "gpu")]
    let proof = if on_gpu {
        use midnight_proofs::gpu_accel::backend::diag::OpKind;
        let _gpu = common::gpu_test();
        let proof = common::expect_gpu_ops(&[OpKind::Msm, OpKind::Ntt, OpKind::GraphEval], prove);
        // The same bytes whatever memory the quotient gets.
        let cosets = 1 << (pk.get_vk().get_domain().extended_k() - K);
        common::down_to_cosets(1, cosets, |memory| {
            assert!(prove() == proof, "{memory}: the proof differs")
        });
        proof
    } else {
        prove()
    };
    #[cfg(not(feature = "gpu"))]
    let proof = prove();

    let digest = blake2b_simd::Params::new().hash_length(16).hash(&proof);
    println!(
        "MIDNIGHT_DEVICE={device} proof_len={} blake2b-128={}",
        proof.len(),
        digest.to_hex(),
    );

    // The committed instance column: BLST's commitment, cross-checked against the
    // helper (on the GPU under MIDNIGHT_DEVICE=gpu).
    let commitment =
        commit_to_instances::<Fq, Scheme>(&params, pk.get_vk().get_domain(), &committed, 0);
    assert_eq!(
        common::points(&commitment),
        [common::blst_commit_lagrange(&params, &committed)],
        "commit_to_instances differs from BLST's commitment"
    );
    let prepared = |bytes: &[u8]| {
        let mut transcript = CircuitTranscript::<Blake2bState>::init_from_bytes(bytes);
        prepare::<Fq, Scheme, _>(
            pk.get_vk(),
            std::slice::from_ref(&commitment),
            &[&public],
            &mut transcript,
        )
    };

    // The pairing check with BLST alone, and the verifier's own.
    assert_eq!(
        common::Verdict::of(&params, prepared(&proof)),
        common::Verdict::Accepted,
        "the proof"
    );
    assert!(
        prepared(&proof).expect("prepare").verify(&params.verifier_params()).is_ok(),
        "the verifier rejected the proof"
    );
    // Negative control: the proof with its first commitment moved to another valid
    // point still parses, and the pairing must reject it.
    assert_eq!(
        common::Verdict::of(&params, prepared(&common::tamper_first_commitment(&proof))),
        common::Verdict::Rejected,
        "a proof with a moved commitment"
    );

    if let Ok(path) = std::env::var("FIDELITY_DUMP") {
        std::fs::write(&path, &proof).expect("write FIDELITY_DUMP");
        println!("proof written to {path}");
    }
    if let Ok(path) = std::env::var("FIDELITY_EXPECT") {
        let expected = std::fs::read(&path).expect("read FIDELITY_EXPECT");
        if proof != expected {
            let first_diff = proof.iter().zip(&expected).position(|(x, y)| x != y);
            panic!(
                "proof bytes differ from {path}: {} vs {} bytes, first differing byte at {:?}",
                proof.len(),
                expected.len(),
                first_diff
            );
        }
        println!("proof bytes identical to {path}");
    }
    assert_eq!(
        digest.to_hex().as_str(),
        EXPECTED_DIGEST,
        "the proof is not the CPU prover's; if the prover legitimately changed, update \
         EXPECTED_DIGEST"
    );
}
