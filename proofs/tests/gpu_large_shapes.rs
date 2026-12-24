//! The large case (backend openspec `gpu-execution-contract`, D11): wide
//! circuits that fill their domain, proved on the GPU.
//!
//! A circuit of `FIXED` fixed columns and `ADVICE` advice columns in which a
//! gate reads every column, every advice column carries copy constraints, one
//! column is range-checked by a lookup and a gate of four advice factors makes
//! the extended domain four times the circuit. Its proving key holds `FIXED`
//! dense columns and `ADVICE` permutation columns, which is what makes the key
//! material of a contract circuit large.
//!
//! Each proof must run the quotient's evaluation on the GPU (the backend's
//! GraphEval counter), with no CPU computation in place of a GPU one, and be
//! accepted by the verifier's pairing computed with BLST alone.
//!
//! Ignored by default: the widest shape needs tens of GB of host memory and
//! minutes; run it under a memory limit, so that a host too small for it kills
//! only the test. `MIDNIGHT_LARGE_K` sets the circuits' log2 size (default 20).
//!
//!   ICICLE_BACKEND_INSTALL_DIR=<install> MIDNIGHT_DEVICE=auto \
//!     cargo test --release --features gpu --test gpu_large_shapes -- \
//!       --ignored --test-threads=1 --nocapture
#![cfg(feature = "gpu")]

mod common;

use blake2b_simd::State as Blake2bState;
use common::{expect_gpu_ops, gpu_test, Verdict};
use ff::Field;
use midnight_bls12_381_cuda::memory;
use midnight_curves::{Bls12, Fq, G1Projective};
use midnight_proofs::{
    circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value},
    gpu_accel::backend::diag::OpKind,
    plonk::{
        create_proof, keygen_pk, keygen_vk_with_k, prepare, Advice, Circuit, Column,
        ConstraintSystem, Constraints, Error, Fixed, Selector, TableColumn,
    },
    poly::{
        kzg::{params::ParamsKZG, KZGCommitmentScheme},
        Rotation,
    },
    transcript::{CircuitTranscript, Transcript},
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

type Scheme = KZGCommitmentScheme<Bls12>;

/// Advice values are `((row + column) * 37) mod PERIOD`: a cell equals the one
/// PERIOD rows below it and, in the next column, the one a row above it (the
/// copy constraints), and every value lies in the lookup table `0..PERIOD`.
const PERIOD: usize = 64;

/// Rows left to the blinding factors and the argument's last rows.
const SPARE_ROWS: usize = 64;

#[derive(Clone, Debug)]
struct WideConfig {
    x: Vec<Column<Advice>>,
    c: Vec<Column<Fixed>>,
    s: Column<Advice>,
    p: Column<Advice>,
    table: TableColumn,
    q: Selector,
    q_lookup: Selector,
}

/// `s = sum_j c_j * x_(j mod ADVICE)` over every fixed column,
/// `p = x_0 x_1 x_2 x_3`, a range lookup of `x_0`, copy constraints in every
/// `x` column. `ADVICE` is at least 4.
#[derive(Clone, Debug)]
struct WideCircuit<const FIXED: usize, const ADVICE: usize> {
    rows: usize,
}

fn x_value(column: usize, row: usize) -> u64 {
    ((row + column) as u64 * 37) % PERIOD as u64
}

/// A dense fixed column: no two columns and no two rows repeat a pattern the
/// permutation or a rotation could hide.
fn c_value(column: usize, row: usize) -> u64 {
    (row as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((column as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        >> 16
        | 1
}

impl<const FIXED: usize, const ADVICE: usize> Circuit<Fq> for WideCircuit<FIXED, ADVICE> {
    type Config = WideConfig;
    type FloorPlanner = SimpleFloorPlanner;
    #[cfg(feature = "circuit-params")]
    type Params = ();

    fn without_witnesses(&self) -> Self {
        self.clone()
    }

    fn configure(meta: &mut ConstraintSystem<Fq>) -> WideConfig {
        assert!(ADVICE >= 4 && FIXED >= 1);
        let x: Vec<Column<Advice>> = (0..ADVICE).map(|_| meta.advice_column()).collect();
        let c: Vec<Column<Fixed>> = (0..FIXED).map(|_| meta.fixed_column()).collect();
        let (s, p) = (meta.advice_column(), meta.advice_column());
        for &column in &x {
            meta.enable_equality(column);
        }
        let table = meta.lookup_table_column();
        let q = meta.selector();
        let q_lookup = meta.complex_selector();

        meta.create_gate("s = sum c_j x_j", |meta| {
            let sum = c
                .iter()
                .enumerate()
                .map(|(j, &c_j)| {
                    meta.query_fixed(c_j, Rotation::cur())
                        * meta.query_advice(x[j % ADVICE], Rotation::cur())
                })
                .reduce(|a, b| a + b)
                .expect("a fixed column");
            let s = meta.query_advice(s, Rotation::cur());
            Constraints::with_selector(q, vec![sum - s])
        });
        meta.create_gate("p = x0 x1 x2 x3", |meta| {
            let product = (0..4)
                .map(|j| meta.query_advice(x[j], Rotation::cur()))
                .reduce(|a, b| a * b)
                .expect("four factors");
            let p = meta.query_advice(p, Rotation::cur());
            Constraints::with_selector(q, vec![product - p])
        });
        let x0 = x[0];
        meta.lookup("range", |meta| {
            let q = meta.query_selector(q_lookup);
            let v = meta.query_advice(x0, Rotation::cur());
            vec![(q * v, table)]
        });
        WideConfig {
            x,
            c,
            s,
            p,
            table,
            q,
            q_lookup,
        }
    }

    fn synthesize(&self, config: WideConfig, mut layouter: impl Layouter<Fq>) -> Result<(), Error> {
        layouter.assign_table(
            || "range table",
            |mut table| {
                for v in 0..PERIOD {
                    table.assign_cell(
                        || "range",
                        config.table,
                        v,
                        || Value::known(Fq::from(v as u64)),
                    )?;
                }
                Ok(())
            },
        )?;
        layouter.assign_region(
            || "main",
            |mut region| {
                let mut cells: Vec<Vec<AssignedCell<Fq, Fq>>> = vec![Vec::new(); ADVICE];
                for i in 0..self.rows {
                    config.q.enable(&mut region, i)?;
                    config.q_lookup.enable(&mut region, i)?;
                    for (j, &column) in config.c.iter().enumerate() {
                        region.assign_fixed(
                            || "c",
                            column,
                            i,
                            || Value::known(Fq::from(c_value(j, i))),
                        )?;
                    }
                    for (j, &column) in config.x.iter().enumerate() {
                        let cell = region.assign_advice(
                            || "x",
                            column,
                            i,
                            || Value::known(Fq::from(x_value(j, i))),
                        )?;
                        cells[j].push(cell);
                    }
                    region.assign_advice(
                        || "s",
                        config.s,
                        i,
                        || {
                            Value::known((0..FIXED).fold(Fq::ZERO, |acc, j| {
                                acc + Fq::from(c_value(j, i)) * Fq::from(x_value(j % ADVICE, i))
                            }))
                        },
                    )?;
                    region.assign_advice(
                        || "p",
                        config.p,
                        i,
                        || Value::known(Fq::from((0..4).map(|j| x_value(j, i)).product::<u64>())),
                    )?;
                }
                for j in 0..ADVICE {
                    for i in 0..self.rows - PERIOD {
                        region.constrain_equal(cells[j][i].cell(), cells[j][i + PERIOD].cell())?;
                    }
                    if j + 1 < ADVICE {
                        for i in 0..self.rows - 1 {
                            region
                                .constrain_equal(cells[j][i + 1].cell(), cells[j + 1][i].cell())?;
                        }
                    }
                }
                Ok(())
            },
        )
    }
}

fn large_k() -> u32 {
    std::env::var("MIDNIGHT_LARGE_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20)
}

/// Proves the shape on the GPU and checks the proof with BLST.
fn prove_wide<const FIXED: usize, const ADVICE: usize>() {
    let _gpu = gpu_test();
    let k = large_k();
    let rows = (1usize << k) - SPARE_ROWS;
    let started = std::time::Instant::now();
    let params = ParamsKZG::<Bls12>::unsafe_setup(k, ChaCha8Rng::seed_from_u64(1));
    let circuit = WideCircuit::<FIXED, ADVICE> { rows };
    let vk = keygen_vk_with_k::<_, Scheme, _>(&params, &circuit, k).expect("keygen_vk");
    let pk = keygen_pk(vk, &circuit).expect("keygen_pk");
    let vk = pk.get_vk();
    let cs = vk.cs();
    assert_eq!(
        (
            cs.num_fixed_columns() >= FIXED,
            cs.permutation().get_columns().len(),
            cs.degree()
        ),
        (true, ADVICE, 5),
        "the shape"
    );
    eprintln!(
        "[large-shape] k={k} fixed={FIXED} advice={ADVICE}: setup and keys in {:?}",
        started.elapsed()
    );

    let instances: Vec<&[&[Fq]]> = vec![&[]];
    let started = std::time::Instant::now();
    let proof = expect_gpu_ops(&[OpKind::Msm, OpKind::Ntt, OpKind::GraphEval], || {
        let mut transcript = CircuitTranscript::<Blake2bState>::init();
        create_proof::<Fq, Scheme, _, _>(
            &params,
            &pk,
            std::slice::from_ref(&circuit),
            0,
            &instances,
            &mut transcript,
            ChaCha8Rng::seed_from_u64(2),
        )
        .expect("create_proof");
        transcript.finalize()
    });
    eprintln!(
        "[large-shape] k={k} fixed={FIXED} advice={ADVICE}: proved in {:?}, key columns {}",
        started.elapsed(),
        // Asked of the ledger: the key's `Debug` prints every column, tens of GB
        // of text at this size.
        if memory::ledger().expect("a usable GPU").held().cached > 0 {
            "cached on the device"
        } else {
            "NOT cached on the device"
        }
    );

    let committed: Vec<&[G1Projective]> = vec![&[]];
    let mut transcript = CircuitTranscript::<Blake2bState>::init_from_bytes(&proof);
    let verdict = Verdict::of(
        &params,
        prepare::<Fq, Scheme, _>(vk, &committed, &instances, &mut transcript),
    );
    assert_eq!(verdict, Verdict::Accepted, "the proof");
}

#[test]
#[ignore = "large: GB of host memory, minutes"]
fn sixteen_fixed_columns() {
    prove_wide::<16, 4>();
}

#[test]
#[ignore = "large: GB of host memory, minutes"]
fn sixty_four_fixed_columns() {
    prove_wide::<64, 8>();
}

#[test]
#[ignore = "large: tens of GB of host memory, minutes"]
fn a_hundred_and_twenty_eight_fixed_columns() {
    prove_wide::<128, 8>();
}
