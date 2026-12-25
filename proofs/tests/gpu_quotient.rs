//! The quotient numerator on the GPU (`plonk/gpu_eval.rs`) over the circuit
//! shapes its column layout and program compiler handle: no copy constraints,
//! one equality column, one permutation set, several sets with a partial last
//! one, no, one and two lookups and trashcans, and two circuits in one proof.
//! Each proof must run the GPU evaluation (the backend's GraphEval counter, no
//! fallback), leave the key's columns cached on the device, and be accepted by
//! the verifier's pairing computed with BLST alone: a wrong numerator gives a
//! quotient the verifier rejects. The same proof is then made with less and
//! less of the device's memory free, down to where the quotient is evaluated
//! one coset at a time.
//!
//!   ICICLE_BACKEND_INSTALL_DIR=<install> \
//!     cargo test --release --features gpu --test gpu_quotient
//!
//! One more test, ignored without a fault-injection build of the backend
//! libraries, fails the CUDA calls of key generation, of reading a key and of
//! a proof one at a time: each failure must be returned as the GPU failure it
//! is.
#![cfg(feature = "gpu")]

mod common;

use blake2b_simd::State as Blake2bState;
use common::{down_to_cosets, expect_gpu_ops, gpu_ntt_k, gpu_test, Verdict};
use midnight_curves::{Bls12, Fq, G1Projective};
use midnight_proofs::{
    circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value},
    gpu_accel::{
        backend::{
            diag::{gpu_op_count, release_failure_count, OpKind},
            line_id,
        },
        catch, ErrorKind, GpuFailure,
    },
    plonk::{
        create_proof, keygen_pk, keygen_vk_with_k, prepare, Advice, Circuit, Column,
        ConstraintSystem, Constraints, Error, Expression, ProvingKey, Selector, TableColumn,
    },
    poly::{
        kzg::{params::ParamsKZG, KZGCommitmentScheme},
        EvaluationDomain, Rotation,
    },
    transcript::{CircuitTranscript, Transcript},
    utils::SerdeFormat,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

type Scheme = KZGCommitmentScheme<Bls12>;

/// Witnesses are `(t * 37 + offset) mod PERIOD` of `t = row + column`: a cell
/// equals the one PERIOD rows below it and, in the next column, the one a row
/// above it (copy constraints between equal values), and every value lies in
/// the lookup table `0..PERIOD`.
const PERIOD: usize = 64;

#[derive(Clone, Debug)]
struct ShapeConfig {
    x: Vec<Column<Advice>>,
    s: Column<Advice>,
    p: Vec<Column<Advice>>,
    table: TableColumn,
    q: Selector,
    q_public: Selector,
    q_lookup: Selector,
    q_trash: Vec<Selector>,
}

/// `EQ` advice columns with copy constraints (among at least two advice columns
/// `x`), `LOOKUPS` range lookups of `x_0, x_1, ..`, `TRASH` trashcans (gates
/// with additive selectors `p_t = x_0 x_1 + t + 1`), a plain gate
/// `s = x_0 + x_1` and the public input `x_0` of row 0.
#[derive(Clone, Debug)]
struct ShapeCircuit<const EQ: usize, const LOOKUPS: usize, const TRASH: usize> {
    rows: usize,
    offset: u64,
}

impl<const EQ: usize, const LOOKUPS: usize, const TRASH: usize> ShapeCircuit<EQ, LOOKUPS, TRASH> {
    fn x(&self, column: usize, row: usize) -> u64 {
        ((row + column) as u64 * 37 + self.offset) % PERIOD as u64
    }
}

impl<const EQ: usize, const LOOKUPS: usize, const TRASH: usize> Circuit<Fq>
    for ShapeCircuit<EQ, LOOKUPS, TRASH>
{
    type Config = ShapeConfig;
    type FloorPlanner = SimpleFloorPlanner;
    #[cfg(feature = "circuit-params")]
    type Params = ();

    fn without_witnesses(&self) -> Self {
        self.clone()
    }

    fn configure(meta: &mut ConstraintSystem<Fq>) -> ShapeConfig {
        let public = meta.instance_column();
        let x: Vec<Column<Advice>> = (0..EQ.max(2)).map(|_| meta.advice_column()).collect();
        let s = meta.advice_column();
        let p: Vec<Column<Advice>> = (0..TRASH).map(|_| meta.advice_column()).collect();
        for &column in &x[..EQ] {
            meta.enable_equality(column);
        }
        let table = meta.lookup_table_column();
        let q = meta.selector();
        let q_public = meta.selector();
        let q_lookup = meta.complex_selector();
        // Additive selectors (trashcans) must be complex selectors.
        let q_trash: Vec<Selector> = (0..TRASH).map(|_| meta.complex_selector()).collect();

        let (x0, x1) = (x[0], x[1]);
        meta.create_gate("s = x0 + x1", |meta| {
            let (a, b) = (
                meta.query_advice(x0, Rotation::cur()),
                meta.query_advice(x1, Rotation::cur()),
            );
            let s = meta.query_advice(s, Rotation::cur());
            Constraints::with_selector(q, vec![a + b - s])
        });
        meta.create_gate("public = x0", |meta| {
            let public = meta.query_instance(public, Rotation::cur());
            let a = meta.query_advice(x0, Rotation::cur());
            Constraints::with_selector(q_public, vec![public - a])
        });
        for (t, (&p_t, &q_t)) in p.iter().zip(&q_trash).enumerate() {
            meta.create_gate("p = x0 * x1 + t + 1", |meta| {
                let (a, b) = (
                    meta.query_advice(x0, Rotation::cur()),
                    meta.query_advice(x1, Rotation::cur()),
                );
                let p = meta.query_advice(p_t, Rotation::cur());
                let t = Expression::Constant(Fq::from(t as u64 + 1));
                Constraints::with_additive_selector(q_t, vec![a * b + t - p])
            });
        }
        for &column in &x[..LOOKUPS] {
            meta.lookup("range", |meta| {
                let q = meta.query_selector(q_lookup);
                let v = meta.query_advice(column, Rotation::cur());
                vec![(q * v, table)]
            });
        }
        ShapeConfig {
            x,
            s,
            p,
            table,
            q,
            q_public,
            q_lookup,
            q_trash,
        }
    }

    fn synthesize(
        &self,
        config: ShapeConfig,
        mut layouter: impl Layouter<Fq>,
    ) -> Result<(), Error> {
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
                let mut cells: Vec<Vec<AssignedCell<Fq, Fq>>> = vec![Vec::new(); EQ];
                config.q_public.enable(&mut region, 0)?;
                for i in 0..self.rows {
                    config.q.enable(&mut region, i)?;
                    if LOOKUPS > 0 {
                        config.q_lookup.enable(&mut region, i)?;
                    }
                    for q_t in &config.q_trash {
                        q_t.enable(&mut region, i)?;
                    }
                    let x: Vec<u64> = (0..config.x.len()).map(|j| self.x(j, i)).collect();
                    for (j, &column) in config.x.iter().enumerate() {
                        let cell = region.assign_advice(
                            || "x",
                            column,
                            i,
                            || Value::known(Fq::from(x[j])),
                        )?;
                        if j < EQ {
                            cells[j].push(cell);
                        }
                    }
                    region.assign_advice(
                        || "s",
                        config.s,
                        i,
                        || Value::known(Fq::from(x[0] + x[1])),
                    )?;
                    for (t, &column) in config.p.iter().enumerate() {
                        let p = Fq::from(x[0] * x[1] + t as u64 + 1);
                        region.assign_advice(|| "p", column, i, || Value::known(p))?;
                    }
                }
                for j in 0..EQ {
                    for i in 0..self.rows - PERIOD {
                        region.constrain_equal(cells[j][i].cell(), cells[j][i + PERIOD].cell())?;
                    }
                    if j + 1 < EQ {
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

/// The permutation argument's sets: their number, and whether the last one is
/// partial (fewer columns than the others).
fn permutation_sets(cs: &ConstraintSystem<Fq>) -> (usize, bool) {
    let (columns, chunk) = (cs.permutation().get_columns().len(), cs.degree() - 2);
    (columns.div_ceil(chunk), columns % chunk != 0)
}

/// The key as a prover gets it: written, and read back. Reading transforms each
/// of its columns once, on the GPU: to coefficients, and nothing to the
/// extended domain.
fn read_back<C: Circuit<Fq>>(key: &ProvingKey<Fq, Scheme>) -> ProvingKey<Fq, Scheme> {
    let bytes = key.to_bytes(SerdeFormat::RawBytes);
    let transforms = || gpu_op_count(line_id(), OpKind::Ntt);
    let before = transforms();
    let key = ProvingKey::from_bytes::<C>(
        &bytes,
        SerdeFormat::RawBytes,
        #[cfg(feature = "circuit-params")]
        Default::default(),
    )
    .expect("read the key");
    let transforms = transforms() - before;
    let cs = key.get_vk().cs();
    let columns = cs.num_fixed_columns() + cs.permutation().get_columns().len();
    assert_eq!(
        transforms, columns as u64,
        "transforms, a key of {columns} columns"
    );
    key
}

/// Proves `circuits` circuits of the shape, of `2^k` rows or as many as the
/// GPU takes, and checks the proof with BLST, with all of the device's memory
/// and with less and less of it, down to where the quotient runs one coset at
/// a time; returns the shape's permutation sets for the caller's claim.
fn prove_shape<const EQ: usize, const LOOKUPS: usize, const TRASH: usize>(
    circuits: usize,
    k: u32,
) -> (usize, bool) {
    let _gpu = gpu_test();
    let k = gpu_ntt_k(k);
    let rows = 1usize << (k - 1);
    let params = ParamsKZG::<Bls12>::unsafe_setup(k, ChaCha8Rng::seed_from_u64(1));
    let shape = ShapeCircuit::<EQ, LOOKUPS, TRASH> { rows, offset: 0 };
    let vk = keygen_vk_with_k::<_, Scheme, _>(&params, &shape, k).expect("keygen_vk");
    let pk = keygen_pk(vk, &shape).expect("keygen_pk");
    let pk = read_back::<ShapeCircuit<EQ, LOOKUPS, TRASH>>(&pk);
    let vk = pk.get_vk();
    let cs = vk.cs();
    assert_eq!(
        (
            cs.permutation().get_columns().len(),
            cs.lookups().len(),
            cs.trashcans().len()
        ),
        (EQ, LOOKUPS, TRASH),
        "the shape's arguments"
    );

    let circuits: Vec<ShapeCircuit<EQ, LOOKUPS, TRASH>> = (0..circuits)
        .map(|c| ShapeCircuit {
            rows,
            offset: 5 * c as u64 + 3,
        })
        .collect();
    let publics: Vec<Vec<Fq>> = circuits.iter().map(|c| vec![Fq::from(c.x(0, 0))]).collect();
    let instances: Vec<Vec<&[Fq]>> = publics.iter().map(|p| vec![p.as_slice()]).collect();
    let instances: Vec<&[&[Fq]]> = instances.iter().map(|i| i.as_slice()).collect();
    let committed: Vec<&[G1Projective]> = vec![&[]; circuits.len()];
    let prove = |memory: &str| {
        let proof = expect_gpu_ops(&[OpKind::GraphEval], || {
            let mut transcript = CircuitTranscript::<Blake2bState>::init();
            create_proof::<Fq, Scheme, _, _>(
                &params,
                &pk,
                &circuits,
                0,
                &instances,
                &mut transcript,
                ChaCha8Rng::seed_from_u64(2),
            )
            .unwrap_or_else(|e| panic!("create_proof, {memory}: {e}"));
            transcript.finalize()
        });
        let mut transcript = CircuitTranscript::<Blake2bState>::init_from_bytes(&proof);
        let verdict = Verdict::of(
            &params,
            prepare::<Fq, Scheme, _>(vk, &committed, &instances, &mut transcript),
        );
        assert_eq!(verdict, Verdict::Accepted, "the proof, {memory}");
    };
    prove("all memory");
    let key = format!("{pk:?}");
    assert!(
        key.contains("KeyColumns { cached: true }"),
        "the key's columns are not cached"
    );
    assert!(
        key.contains("extended: OnceLock(<uninit>)"),
        "a proof on the GPU made the key's extended columns on the host"
    );
    let cosets = 1u64 << (vk.get_domain().extended_k() - k);
    down_to_cosets(circuits.len() as u64, cosets, prove);
    permutation_sets(cs)
}

/// With so few columns, only a larger circuit's quotient takes more memory
/// than the smallest batch of an MSM, which every proof needs.
#[test]
fn gates_only() {
    assert_eq!(prove_shape::<0, 0, 0>(1, 15), (0, false));
}

#[test]
fn one_equality_column_and_a_lookup() {
    assert_eq!(prove_shape::<1, 1, 0>(1, 10).0, 1);
}

#[test]
fn one_permutation_set_two_lookups_two_trashcans() {
    assert_eq!(prove_shape::<2, 2, 2>(1, 10).0, 1);
}

#[test]
fn several_permutation_sets_the_last_partial() {
    let (sets, partial) = prove_shape::<7, 1, 1>(1, 10);
    assert!(sets >= 2 && partial, "{sets} sets, last partial: {partial}");
}

#[test]
fn two_circuits_in_one_proof() {
    prove_shape::<3, 1, 1>(2, 10);
}

/// The CUDA errors a sweep injects, with whether the proof's failure must be
/// of the kind `OutOfDeviceMemory`: `cudaErrorMemoryAllocation` and an error
/// no entry knows.
const INJECTED: [(i32, bool); 2] = [(2, true), (999, false)];

/// Fails, one at a time, CUDA calls that `run` makes in each backend library
/// (every `stride`-th call, so that the sweep ends; the first calls all), and
/// requires of every run in which a call failed that it returns the GPU
/// failure, of the injected class, and never a result: nothing is computed on
/// the CPU in the failed operation's place. The class: an unknown error is
/// `Other`, and out of memory is `OutOfDeviceMemory` from the field and curve
/// libraries and from the device library's allocations (its copies and waits
/// answer failure only, which is `Other`). One failure a run survives: a
/// release of device memory in a destructor, after the values were read back;
/// the backend counts it (`release_failure_count`) and logs it, and the run's
/// result must pass `accept`. The run after a failed call, with nothing
/// injected, must succeed and pass `accept`, and leave each library holding
/// the device allocations it held before. `GPU_FAULT_SWEEP=all` fails every
/// call instead of a sample.
fn fault_sweep<T>(what: &str, run: impl Fn() -> Result<T, Error>, accept: impl Fn(&T)) {
    let libraries = common::fault::libraries();
    let disarm = || {
        for library in &libraries {
            library.arm(0, 0);
        }
    };
    // Twice: the first run fills the caches (bases, key columns).
    for _ in 0..2 {
        disarm();
        accept(&run().unwrap_or_else(|e| panic!("{what}: the reference run failed: {e}")));
    }
    let calls: Vec<_> = libraries.iter().map(|l| l.arm(0, 0)).collect();
    let held: Vec<_> = libraries.iter().map(|l| l.live()).collect();
    let mut failures = Vec::new();
    let (mut injected, mut releases) = (0usize, 0usize);
    let every_call = std::env::var("GPU_FAULT_SWEEP").is_ok_and(|v| v == "all");
    for (library, &calls) in libraries.iter().zip(&calls) {
        let stride = if every_call { 1 } else { (calls / 48).max(1) };
        let mut n = 1;
        while n <= calls {
            for (code, out_of_memory) in INJECTED {
                disarm();
                library.arm(n, code);
                let released = release_failure_count();
                let got = run();
                let fired = library.arm(0, 0) >= n;
                let at = format!(
                    "{what}: call {n} of {calls} of the {} library, CUDA error {code}",
                    library.name
                );
                match (fired, got) {
                    (true, Err(Error::Gpu(failure))) => {
                        injected += 1;
                        let kind = failure.kind();
                        let class_kept = match (out_of_memory, kind) {
                            (true, ErrorKind::OutOfDeviceMemory) | (false, ErrorKind::Other) => {
                                true
                            }
                            (true, ErrorKind::Other) => library.name == "device",
                            _ => false,
                        };
                        if !class_kept {
                            failures.push(format!("{at}: reported as {kind:?} ({failure})"));
                        }
                    }
                    (true, Ok(out)) if release_failure_count() > released => {
                        releases += 1;
                        accept(&out);
                    }
                    (true, Ok(_)) => {
                        failures.push(format!("{at}: the call failed and the run succeeded"))
                    }
                    (true, Err(e)) => failures.push(format!("{at}: not a GPU failure: {e}")),
                    (false, Ok(out)) => accept(&out),
                    (false, Err(e)) => {
                        failures.push(format!("{at}: nothing was injected, yet: {e}"))
                    }
                }
                match run() {
                    Ok(out) => accept(&out),
                    Err(e) => failures.push(format!("{at}: the next run failed: {e}")),
                }
                let now: Vec<_> = libraries.iter().map(|l| l.live()).collect();
                if now != held {
                    failures.push(format!(
                        "{at}: device allocations {held:?} before, {now:?} after"
                    ));
                }
            }
            n += if n < 16 { 1 } else { stride };
        }
    }
    disarm();
    println!(
        "[fault-sweep] {what}: CUDA calls per run {calls:?} (device, field, curve), {injected} failed runs, {releases} failed releases survived"
    );
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(injected > 0, "{what}: no call was failed");
}

/// The execution rule under failure, for key generation, for reading a key, for
/// a proof of the shape with every argument (permutation, lookups, trashcans)
/// and for the domain's forward and inverse transforms: see [`fault_sweep`].
/// Needs a FAULT_INJECTION build of the backend libraries and forced GPU mode
/// (in Auto a size below the crossover is not routed):
///
///   ICICLE_BACKEND_INSTALL_DIR=<fault build> MIDNIGHT_DEVICE=gpu \
///     cargo test --release --features gpu --test gpu_quotient -- --ignored
#[test]
#[ignore = "needs a FAULT_INJECTION build of the backend libraries"]
fn a_failed_gpu_call_fails_the_proof_and_the_next_proof_succeeds() {
    let _gpu = gpu_test();
    let k = gpu_ntt_k(10);
    let rows = 1usize << (k - 1);
    let params = ParamsKZG::<Bls12>::unsafe_setup(k, ChaCha8Rng::seed_from_u64(1));
    let shape = ShapeCircuit::<2, 2, 2> { rows, offset: 3 };
    let keygen = || {
        let vk = keygen_vk_with_k::<_, Scheme, _>(&params, &shape, k)?;
        keygen_pk(vk, &shape)
    };
    let pk = keygen().expect("keygen");
    let vk = pk.get_vk();
    let reference = format!("{:?}", vk);
    fault_sweep("keygen", keygen, |pk| {
        assert_eq!(format!("{:?}", pk.get_vk()), reference, "the verifying key")
    });

    let bytes = pk.to_bytes(SerdeFormat::RawBytes);
    let read = || {
        ProvingKey::<Fq, Scheme>::from_bytes::<ShapeCircuit<2, 2, 2>>(
            &bytes,
            SerdeFormat::RawBytes,
            #[cfg(feature = "circuit-params")]
            (),
        )
        .map_err(|e| {
            // How the ledger tells a GPU failure from a bad key.
            let source = std::error::Error::source(&e);
            assert!(source.is_some_and(|s| s.is::<GpuFailure>()), "{e:?}");
            e.downcast::<Error>().expect("the proofs crate's error")
        })
    };
    fault_sweep("reading a key", read, |pk| {
        assert!(
            pk.to_bytes(SerdeFormat::RawBytes) == bytes,
            "the key read back"
        )
    });

    let public = [Fq::from(shape.x(0, 0))];
    let instances: &[&[&[Fq]]] = &[&[&public]];
    let committed: [&[G1Projective]; 1] = [&[]];
    let prove = || {
        let mut transcript = CircuitTranscript::<Blake2bState>::init();
        create_proof::<Fq, Scheme, _, _>(
            &params,
            &pk,
            std::slice::from_ref(&shape),
            0,
            instances,
            &mut transcript,
            ChaCha8Rng::seed_from_u64(2),
        )?;
        Ok(transcript.finalize())
    };
    fault_sweep("create_proof", prove, |proof| {
        let mut transcript = CircuitTranscript::<Blake2bState>::init_from_bytes(proof);
        let prepared = prepare::<Fq, Scheme, _>(vk, &committed, instances, &mut transcript);
        assert_eq!(
            Verdict::of(&params, prepared),
            Verdict::Accepted,
            "the proof"
        );
    });

    // The transforms a caller reaches outside a proof leave through the same
    // unwind; `catch` is what a public entry does with it.
    let domain = EvaluationDomain::<Fq>::new(1, k);
    let coeffs: Vec<Fq> = (0..1u64 << k).map(|i| Fq::from(i * i + 7)).collect();
    let round_trip = || {
        catch(|| {
            let evals = domain.coeff_to_lagrange(domain.coeff_from_vec(coeffs.clone()));
            domain.lagrange_to_coeff(evals).to_vec()
        })
        .map_err(Error::Gpu)
    };
    fault_sweep("the domain's transforms", round_trip, |back| {
        assert_eq!(back, &coeffs, "the forward transform and its inverse")
    });
}
