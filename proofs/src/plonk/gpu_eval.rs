//! GPU evaluation of the quotient numerator.
//!
//! [`try_compute_nu_poly`] runs the prover's whole quotient-numerator
//! evaluation (custom gates, permutation, LogUp lookups, trash) on the GPU: one
//! straight-line program per proof, run on every row of the extended domain by
//! the CUDA backend's graph-evaluation kernel (design: the backend's
//! `docs/gpu-integration/GPU_QUOTIENT_EVALUATION.md`). The columns stay on the
//! device: the proving key's extended-domain columns (fixed cosets, permutation
//! cosets, Lagrange selectors) are uploaded once and reused by every proof with
//! the key ([`KeyColumns`], within the backend's process-wide budget), and the
//! proof's own columns (advice, instance, and the phase-1 and phase-2
//! polynomials the program reads) are moved into the extended coset on the
//! device from their coefficients.
//!
//! Field arithmetic is exact, so each row's value equals the CPU path's
//! (`Evaluator::evaluate_numerator`) bit for bit even where the program groups
//! the operations differently; the terms are folded in the CPU's order. The
//! quotient is routed here when the field is midnight's BLS12-381 scalar field
//! and the routing sends this size to the GPU (`should_use_gpu_ntt`: never in
//! CPU mode, so CPU mode does not touch the GPU); otherwise the caller computes
//! it on the CPU, as routed. Once routed here it is computed here or the proof
//! fails: a backend without the kernel, a constraint system the program does
//! not express, a device without the memory and any failed GPU call are errors
//! ([`GpuFailure`]), never a reason to compute it on the CPU.

use std::sync::{Arc, Mutex};

use ff::{Field, PrimeField};

use super::{
    Any, ConstraintSystem, Expression, ProvingKey,
    evaluation::{Calculation, Evaluator, GraphEvaluator, ValueSource},
    traces::ProverTrace,
};
use crate::{
    gpu_accel::{
        ErrorKind, GpuFailure,
        backend::{
            self,
            curves::Fq,
            graph_eval::{
                self as ge, CacheReservation, Calc, Column, DeviceColumns, GraphProgram, Limbs,
                MixedColumns, Src, op, src,
            },
        },
        is_fq, try_as_fq_slice, try_as_fq_slice_mut,
    },
    poly::{
        Coeff, EvaluationDomain, ExtendedLagrangeCoeff, Polynomial, PolynomialLabel,
        commitment::PolynomialCommitmentScheme,
    },
};

/// Device memory kept free beyond the estimate of a proof's needs.
const MEMORY_MARGIN: u64 = 128 << 20;

/// Builds a straight-line program in the kernel's encoding.
#[derive(Default)]
struct Builder {
    calcs: Vec<Calc>,
    parts: Vec<Src>,
    constants: Vec<Limbs>,
    rotations: Vec<i32>,
    num_intermediates: u32,
}

/// Where an inlined `GraphEvaluator`'s sources landed in the program.
struct Inlined {
    base: u32,
    constants: Vec<Src>,
    rotations: Vec<usize>,
    previous: Src,
    /// The evaluator's result: its last calculation (zero for an empty one, as
    /// `GraphEvaluator::evaluate` returns).
    result: Src,
}

impl Inlined {
    /// The program source of one of the evaluator's value sources.
    fn src(&self, v: &ValueSource) -> Src {
        match *v {
            ValueSource::Constant(i) => self.constants[i],
            ValueSource::Intermediate(i) => Src::indexed(src::INTERMEDIATE, self.base as usize + i),
            ValueSource::Fixed(c, r) => Src::column(src::FIXED, c, self.rotations[r]),
            ValueSource::Advice(c, r) => Src::column(src::ADVICE, c, self.rotations[r]),
            ValueSource::Instance(c, r) => Src::column(src::INSTANCE, c, self.rotations[r]),
            ValueSource::Beta() => Src::scalar(src::BETA),
            ValueSource::Theta() => Src::scalar(src::THETA),
            ValueSource::TrashChallenge() => Src::scalar(src::TRASH_CHALLENGE),
            ValueSource::Y() => Src::scalar(src::Y),
            ValueSource::PreviousValue() => self.previous,
        }
    }
}

impl Builder {
    fn constant(&mut self, c: Limbs) -> Src {
        let i = match self.constants.iter().position(|x| *x == c) {
            Some(i) => i,
            None => {
                self.constants.push(c);
                self.constants.len() - 1
            }
        };
        Src::indexed(src::CONSTANT, i)
    }

    fn rotation(&mut self, r: i32) -> usize {
        match self.rotations.iter().position(|x| *x == r) {
            Some(i) => i,
            None => {
                self.rotations.push(r);
                self.rotations.len() - 1
            }
        }
    }

    fn column(&mut self, kind: u32, index: usize, rotation: i32) -> Src {
        let r = self.rotation(rotation);
        Src::column(kind, index, r)
    }

    fn fresh(&mut self) -> u32 {
        self.num_intermediates += 1;
        self.num_intermediates - 1
    }

    fn emit(&mut self, o: u32, a: Src, b: Src) -> Src {
        let target = self.fresh();
        self.calcs.push(Calc {
            op: o,
            target,
            a,
            b,
            ..Default::default()
        });
        Src::indexed(src::INTERMEDIATE, target as usize)
    }

    fn add(&mut self, a: Src, b: Src) -> Src {
        self.emit(op::ADD, a, b)
    }
    fn sub(&mut self, a: Src, b: Src) -> Src {
        self.emit(op::SUB, a, b)
    }
    fn mul(&mut self, a: Src, b: Src) -> Src {
        self.emit(op::MUL, a, b)
    }
    fn square(&mut self, a: Src) -> Src {
        self.emit(op::SQUARE, a, Src::default())
    }

    /// `value * y + term`: one constraint folded into the running value.
    fn fold(&mut self, value: Src, term: Src) -> Src {
        let scaled = self.mul(value, Src::scalar(src::Y));
        self.add(scaled, term)
    }

    /// Inlines a `GraphEvaluator` (its constants, rotations and intermediates
    /// remapped) with `previous` for its previous value.
    fn inline(&mut self, ev: &GraphEvaluator<Fq>, previous: Src) -> Inlined {
        let base = self.num_intermediates;
        self.num_intermediates += ev.num_intermediates as u32;
        let constants: Vec<Src> =
            ev.constants.iter().map(|c| self.constant(ge::fq_limbs(c))).collect();
        let rotations: Vec<usize> = ev.rotations.iter().map(|r| self.rotation(*r)).collect();
        let zero = self.constant(ge::fq_limbs(&Fq::ZERO));
        let mut inlined = Inlined {
            base,
            constants,
            rotations,
            previous,
            result: zero,
        };
        for info in &ev.calculations {
            let map = |v: &ValueSource| inlined.src(v);
            let mut c = Calc {
                target: base + info.target as u32,
                ..Default::default()
            };
            match &info.calculation {
                Calculation::Add(a, b) => (c.op, c.a, c.b) = (op::ADD, map(a), map(b)),
                Calculation::Sub(a, b) => (c.op, c.a, c.b) = (op::SUB, map(a), map(b)),
                Calculation::Mul(a, b) => (c.op, c.a, c.b) = (op::MUL, map(a), map(b)),
                Calculation::Square(a) => (c.op, c.a) = (op::SQUARE, map(a)),
                Calculation::Double(a) => (c.op, c.a) = (op::DOUBLE, map(a)),
                Calculation::Negate(a) => (c.op, c.a) = (op::NEGATE, map(a)),
                Calculation::Store(a) => (c.op, c.a) = (op::STORE, map(a)),
                Calculation::Horner(start, ps, factor) => {
                    (c.op, c.a, c.c) = (op::HORNER, map(start), map(factor));
                    c.parts_offset = self.parts.len() as u32;
                    c.parts_len = ps.len() as u32;
                    let parts: Vec<Src> = ps.iter().map(map).collect();
                    self.parts.extend(parts);
                }
            }
            self.calcs.push(c);
        }
        if let Some(last) = ev.calculations.last() {
            inlined.result = Src::indexed(src::INTERMEDIATE, (base + last.target as u32) as usize);
        }
        inlined
    }

    /// The program, whose last calculation writes `result` (the row's value),
    /// with its intermediates packed into reused slots.
    fn finish(mut self, result: Src) -> GraphProgram {
        let last_writes_result = self
            .calcs
            .last()
            .is_some_and(|c| result.kind == src::INTERMEDIATE && c.target == result.index);
        if !last_writes_result {
            let target = self.fresh();
            self.calcs.push(Calc {
                op: op::STORE,
                target,
                a: result,
                ..Default::default()
            });
        }
        let slots = allocate_slots(&mut self.calcs, &mut self.parts, self.num_intermediates);
        GraphProgram {
            calcs: self.calcs,
            parts: self.parts,
            constants: self.constants,
            rotations: self.rotations,
            num_intermediates: slots.max(1),
        }
    }
}

/// Calls `f` on every source calculation `c` reads.
fn for_each_read(c: &mut Calc, parts: &mut [Src], mut f: impl FnMut(&mut Src)) {
    match c.op {
        op::ADD | op::SUB | op::MUL => {
            f(&mut c.a);
            f(&mut c.b);
        }
        op::HORNER => {
            f(&mut c.a);
            f(&mut c.c);
            let start = c.parts_offset as usize;
            for p in &mut parts[start..start + c.parts_len as usize] {
                f(p);
            }
        }
        _ => f(&mut c.a),
    }
}

/// Renames the intermediates so that they share slots: an intermediate's slot
/// is free again after its last read. The kernel reads all operands of a
/// calculation before it writes the target, so the target may take the slot of
/// an operand read for the last time. Fewer slots mean less scratch per row and
/// more rows in flight. Returns the number of slots. An intermediate read
/// before it is written keeps an out-of-range index, which the kernel rejects.
fn allocate_slots(calcs: &mut [Calc], parts: &mut [Src], num_intermediates: u32) -> u32 {
    const UNSET: u32 = u32::MAX;
    let n = num_intermediates as usize;
    let mut last_read = vec![usize::MAX; n];
    for (i, c) in calcs.iter_mut().enumerate() {
        for_each_read(c, parts, |s| {
            if s.kind == src::INTERMEDIATE && (s.index as usize) < n {
                last_read[s.index as usize] = i;
            }
        });
    }
    let last = calcs.len().saturating_sub(1);
    let mut slot = vec![UNSET; n];
    let mut free: Vec<u32> = Vec::new();
    let mut slots = 0u32;
    let mut released: Vec<usize> = Vec::new();
    for (i, c) in calcs.iter_mut().enumerate() {
        released.clear();
        for_each_read(c, parts, |s| {
            if s.kind == src::INTERMEDIATE && (s.index as usize) < n {
                let old = s.index as usize;
                if last_read[old] == i && slot[old] != UNSET {
                    released.push(old);
                }
                s.index = slot[old];
            }
        });
        released.sort_unstable();
        released.dedup();
        free.extend(released.iter().map(|&old| slot[old]));
        // Every target is an intermediate the builder allocated (below n).
        let target = c.target as usize;
        let s = free.pop().unwrap_or_else(|| {
            slots += 1;
            slots - 1
        });
        slot[target] = s;
        // Written but never read (and not the row's result): free at once.
        if last_read[target] == usize::MAX && i != last {
            free.push(s);
        }
        c.target = s;
    }
    slots
}

/// A proving key's extended-domain columns on the device (fixed cosets,
/// permutation cosets, l0, l_last, l_active_row), uploaded by the first proof
/// that needs them and reused by every later proof with the key, until the key
/// is dropped. Takes a share of the backend's process-wide budget
/// (`MIDNIGHT_GPU_KEY_CACHE_MB`); a key that does not fit is read from the host
/// as before.
#[derive(Default)]
pub(crate) struct KeyColumns(Mutex<Option<Arc<CachedKey>>>);

struct CachedKey {
    columns: DeviceColumns,
    _reservation: CacheReservation,
}

impl std::fmt::Debug for KeyColumns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cached = self.0.lock().map(|c| c.is_some()).unwrap_or(false);
        f.debug_struct("KeyColumns").field("cached", &cached).finish()
    }
}

/// The key's host columns in device order: fixed cosets, permutation cosets,
/// l0, l_last, l_active_row.
fn key_host_columns<F: PrimeField, PCS: PolynomialCommitmentScheme<F>>(
    pk: &ProvingKey<F, PCS>,
) -> Vec<&[Fq]> {
    pk.fixed_cosets
        .iter()
        .chain(&pk.sigmas.cosets)
        .chain([&pk.l0, &pk.l_last, &pk.l_active_row])
        .map(|p| fq(&p[..]))
        .collect()
}

/// The key's device columns, uploaded on first use: `None` when the budget
/// does not hold them (each proof then uploads the key's columns it reads from
/// the host, a decision made before any GPU call). An upload that fails is the
/// proof's failure.
fn key_columns<F: PrimeField, PCS: PolynomialCommitmentScheme<F>>(
    pk: &ProvingKey<F, PCS>,
) -> Result<Option<Arc<CachedKey>>, GpuFailure> {
    // The guarded value is replaced in one assignment, so it is whole even if
    // a holder of the lock panicked.
    let mut cached = pk.gpu_columns.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = &*cached {
        return Ok(Some(c.clone()));
    }
    let host = key_host_columns(pk);
    let Some(reservation) =
        ge::reserve_key_cache(ge::device_bytes(pk.vk.domain.extended_len(), host.len()))
    else {
        return Ok(None);
    };
    let c = Arc::new(CachedKey {
        columns: ge::upload_columns(&host)?,
        _reservation: reservation,
    });
    *cached = Some(c.clone());
    Ok(Some(c))
}

/// `F` viewed as `Fq` (the caller checked that `F` is `Fq`).
fn fq<F: PrimeField>(s: &[F]) -> &[Fq] {
    try_as_fq_slice(s).expect("F is Fq (checked by try_compute_nu_poly)")
}

fn fq_scalar<F: PrimeField>(x: &F) -> Fq {
    fq(std::slice::from_ref(x))[0]
}

/// `GraphEvaluator<F>` viewed as `GraphEvaluator<Fq>` (`F` is `Fq`, checked
/// by `try_compute_nu_poly`).
fn as_fq_graph<F: PrimeField>(ev: &GraphEvaluator<F>) -> &GraphEvaluator<Fq> {
    (ev as &dyn std::any::Any).downcast_ref().expect("F is Fq")
}

/// Where the program's auxiliary columns come from: `0..3` l0, l_last,
/// l_active_row; `pk_base..product_base` the key's permutation cosets; from
/// `product_base` the proof's polynomials `proof` (in the phase-1 or phase-2
/// group of the trace), in the order the program first reads them.
struct Layout {
    pk_base: usize,
    product_base: usize,
    proof: Vec<PolynomialLabel>,
}

impl Layout {
    fn n_aux(&self) -> usize {
        self.product_base + self.proof.len()
    }

    /// Auxiliary column of the proof's polynomial `label`, read at `rotation`.
    fn proof_column(&mut self, b: &mut Builder, label: PolynomialLabel, rotation: i32) -> Src {
        let j = match self.proof.iter().position(|l| *l == label) {
            Some(j) => j,
            None => {
                self.proof.push(label);
                self.proof.len() - 1
            }
        };
        b.column(src::AUX, self.product_base + j, rotation)
    }
}

/// Compiles the quotient-numerator iteration (as `evaluate_numerator` runs it
/// on the extended domain) into a program over the kernel's sources: custom
/// gates, permutation, LogUp lookups, trash, in that order.
fn build_program<F: PrimeField>(
    evaluator: &Evaluator<F>,
    domain: &EvaluationDomain<F>,
    cs: &ConstraintSystem<F>,
    beta: F,
    n_pk: usize,
) -> Result<(GraphProgram, Layout), GpuFailure> {
    let gates = as_fq_graph(&evaluator.custom_gates);
    let mut b = Builder::default();
    let one_c = b.constant(ge::fq_limbs(&Fq::ONE));
    let zero_c = b.constant(ge::fq_limbs(&Fq::ZERO));
    let pk_base = 3;
    let mut layout = Layout {
        pk_base,
        product_base: pk_base + n_pk,
        proof: Vec::new(),
    };
    let l0_s = b.column(src::AUX, 0, 0);
    let l_last_s = b.column(src::AUX, 1, 0);
    let l_active_s = b.column(src::AUX, 2, 0);

    // Custom gates, reading the row's running value.
    let mut value = b.inline(gates, Src::scalar(src::PREVIOUS)).result;

    // Permutations.
    let columns = p_columns(cs);
    if !columns.is_empty() {
        let n_sets = cs.permutation.num_sets(cs.degree());
        let (beta_q, g_coset, delta) = (
            fq_scalar(&beta),
            fq_scalar(&domain.g_coset),
            fq_scalar(&F::DELTA),
        );
        let last_rotation = -((cs.blinding_factors() + 1) as i32);
        let chunk_len = cs.degree() - 2;
        let z = |layout: &mut Layout, b: &mut Builder, set: usize, rot: i32| {
            layout.proof_column(b, PolynomialLabel::PermutationAccumulator(set), rot)
        };

        // l_0(X) * (1 - z_0(X))
        let z0 = z(&mut layout, &mut b, 0, 0);
        let t = b.sub(one_c, z0);
        let t = b.mul(t, l0_s);
        value = b.fold(value, t);
        // l_last(X) * (z_l(X)^2 - z_l(X))
        let zl = z(&mut layout, &mut b, n_sets - 1, 0);
        let sq = b.square(zl);
        let t = b.sub(sq, zl);
        let t = b.mul(t, l_last_s);
        value = b.fold(value, t);
        // l_0(X) * (z_i(X) - z_{i-1}(omega^last X)), i > 0
        for i in 1..n_sets {
            let zi = z(&mut layout, &mut b, i, 0);
            let zp = z(&mut layout, &mut b, i - 1, last_rotation);
            let t = b.sub(zi, zp);
            let t = b.mul(t, l0_s);
            value = b.fold(value, t);
        }
        // l_active(X) * (z_i(omega X) prod_j (p_j + beta s_j + gamma)
        //                - z_i(X) prod_j (p_j + delta^k beta g X + gamma)),
        // k counting the columns across the sets, X = omega^idx.
        let mut current_delta = beta_q * g_coset;
        // Keygen makes the key's permutation cosets one per permuted column.
        assert_eq!(
            n_pk,
            columns.len(),
            "one permutation coset per permuted column"
        );
        for (set, cols) in columns.chunks(chunk_len).enumerate() {
            let mut left = z(&mut layout, &mut b, set, 1);
            for (j, &(kind, index)) in cols.iter().enumerate() {
                let v = b.column(kind, index, 0);
                let sigma = b.column(src::AUX, pk_base + set * chunk_len + j, 0);
                let bs = b.mul(Src::scalar(src::BETA), sigma);
                let t = b.add(v, bs);
                let t = b.add(t, Src::scalar(src::GAMMA));
                left = b.mul(left, t);
            }
            let mut right = z(&mut layout, &mut b, set, 0);
            for &(kind, index) in cols {
                let v = b.column(kind, index, 0);
                let d = b.constant(ge::fq_limbs(&current_delta));
                let dx = b.mul(d, Src::scalar(src::X));
                let t = b.add(v, dx);
                let t = b.add(t, Src::scalar(src::GAMMA));
                right = b.mul(right, t);
                current_delta *= delta;
            }
            let t = b.sub(left, right);
            let t = b.mul(t, l_active_s);
            value = b.fold(value, t);
        }
    }

    // LogUp lookups: per argument n, each chunk's graph gives the product
    // prod_j (f_j + beta) and the sum of partial products
    // sum_j prod_{k != j} (f_k + beta) of its inputs; chunk 0 also gives the
    // compressed table (t + beta) and the selector.
    for (n, chunks) in evaluator.lookups.iter().enumerate() {
        let aggregator = layout.proof_column(&mut b, PolynomialLabel::LogupAggregator(n), 0);
        let aggregator_next = layout.proof_column(&mut b, PolynomialLabel::LogupAggregator(n), 1);
        // Z(X) * (l_0(X) + l_last(X))
        let ends = b.add(l0_s, l_last_s);
        let t = b.mul(aggregator, ends);
        value = b.fold(value, t);
        let (mut table, mut selector, mut sum_helpers) = (zero_c, zero_c, None);
        for (fi, chunk) in chunks.iter().enumerate() {
            let inlined = b.inline(as_fq_graph(&chunk.graph), zero_c);
            let product = inlined.src(&chunk.product);
            let sum_partial_products = inlined.src(&chunk.sum_partial_products);
            if fi == 0 {
                table = inlined.src(&chunk.table);
                selector = inlined.src(&chunk.selector);
            }
            // h_fi(X) * prod_j (f_j + beta) - sum_j prod_{k != j} (f_k + beta)
            let helper = layout.proof_column(&mut b, PolynomialLabel::LogupHelper(n, fi), 0);
            let t = b.mul(helper, product);
            let t = b.sub(t, sum_partial_products);
            value = b.fold(value, t);
            sum_helpers = Some(match sum_helpers {
                None => helper,
                Some(sum) => b.add(sum, helper),
            });
        }
        // l_active(X) * ((Z(omega X) - Z(X) - s(X) sum_i h_i(X)) (t(X) + beta) + m(X))
        let multiplicities =
            layout.proof_column(&mut b, PolynomialLabel::LogupMultiplicities(n), 0);
        let s_h = b.mul(selector, sum_helpers.unwrap_or(zero_c));
        let t = b.sub(aggregator_next, aggregator);
        let t = b.sub(t, s_h);
        let t = b.mul(t, table);
        let t = b.add(t, multiplicities);
        let t = b.mul(l_active_s, t);
        value = b.fold(value, t);
    }

    // Trashcans: compressed expression - (1 - q) * trash.
    for (n, ev) in evaluator.trashcans.iter().enumerate() {
        let Expression::Fixed(query) = cs.trashcans[n].selector() else {
            return Err(GpuFailure::new(
                ErrorKind::Unsupported,
                format!("quotient numerator: trashcan {n}'s selector is not a fixed column"),
            ));
        };
        let expr = b.inline(as_fq_graph(ev), zero_c).result;
        let q = b.column(src::FIXED, query.column_index(), 0);
        let t = layout.proof_column(&mut b, PolynomialLabel::Trash(n), 0);
        let one_minus_q = b.sub(one_c, q);
        let r = b.mul(one_minus_q, t);
        let term = b.sub(expr, r);
        value = b.fold(value, term);
    }

    Ok((b.finish(value), layout))
}

/// The permutation argument's columns as (source kind, index).
fn p_columns<F: PrimeField>(cs: &ConstraintSystem<F>) -> Vec<(u32, usize)> {
    cs.permutation
        .columns
        .iter()
        .map(|column| match column.column_type() {
            Any::Advice => (src::ADVICE, column.index()),
            Any::Fixed => (src::FIXED, column.index()),
            Any::Instance => (src::INSTANCE, column.index()),
        })
        .collect()
}

/// Which columns of each kind a program reads.
struct Used {
    fixed: Vec<bool>,
    advice: Vec<bool>,
    instance: Vec<bool>,
    aux: Vec<bool>,
}

fn used_columns(
    program: &GraphProgram,
    n_fixed: usize,
    n_advice: usize,
    n_instance: usize,
    n_aux: usize,
) -> Used {
    let mut used = Used {
        fixed: vec![false; n_fixed],
        advice: vec![false; n_advice],
        instance: vec![false; n_instance],
        aux: vec![false; n_aux],
    };
    let mut calcs = program.calcs.clone();
    let mut parts = program.parts.clone();
    for c in &mut calcs {
        for_each_read(c, &mut parts, |s| {
            let set = match s.kind {
                src::FIXED => &mut used.fixed,
                src::ADVICE => &mut used.advice,
                src::INSTANCE => &mut used.instance,
                src::AUX => &mut used.aux,
                _ => return,
            };
            // An out-of-range index stays unmarked; the kernel rejects it.
            if let Some(u) = set.get_mut(s.index as usize) {
                *u = true;
            }
        });
    }
    used
}

/// Whether the quotient is routed to the GPU: never for a field other than
/// BLS12-381's scalar field (`Fq` here), which has no GPU path and is decided
/// before the routing is asked; for `Fq`, as the routing answers for the
/// extended domain's `ext_len` rows, its error included (the process's mode
/// needs a GPU it cannot use).
fn gpu_path_applies<F: PrimeField>(ext_len: usize) -> Result<bool, GpuFailure> {
    if !is_fq::<F>() {
        return Ok(false);
    }
    Ok(backend::should_use_gpu_ntt(ext_len)?)
}

/// Device memory the GPU path needs for a domain of `ext_len` rows: the proof's
/// columns the program reads (from `product_base` on, the auxiliary ones are
/// the proof's), the key's it reads unless they are cached on the device, the
/// running values, the kernel's scratch and the NTT's batch, and a margin.
fn device_bytes_needed(ext_len: usize, used: &Used, product_base: usize, key_cached: bool) -> u64 {
    let count = |columns: &[bool]| columns.iter().filter(|u| **u).count();
    let proof = count(&used.advice) + count(&used.instance) + count(&used.aux[product_base..]);
    let key = if key_cached {
        0
    } else {
        count(&used.fixed) + count(&used.aux[..product_base])
    };
    ge::device_bytes(ext_len, proof + key + 1) + (512 << 20) + MEMORY_MARGIN
}

/// `need` bytes fit the free memory of the device (`(total, free)`), or the
/// failure that says which is short.
fn require_memory(memory: Option<(u64, u64)>, need: u64) -> Result<(), GpuFailure> {
    match memory {
        Some((_, free)) if free >= need => Ok(()),
        Some((_, free)) => Err(GpuFailure::new(
            ErrorKind::OutOfDeviceMemory,
            format!("quotient numerator: {need} bytes of device memory needed, {free} free"),
        )),
        None => Err(GpuFailure::new(
            ErrorKind::DeviceUnavailable,
            "quotient numerator: the device does not report its memory",
        )),
    }
}

/// The quotient numerator (`compute_nu_poly`'s result) computed on the GPU from
/// the coefficient-form trace. `Ok(None)` when the quotient is not routed to
/// the GPU (another field, CPU mode, Auto below the threshold): the caller
/// computes it on the CPU, as routed. Once routed here, any reason it cannot
/// be computed here is the proof's failure.
pub(crate) fn try_compute_nu_poly<F: PrimeField, PCS: PolynomialCommitmentScheme<F>>(
    pk: &ProvingKey<F, PCS>,
    trace: &ProverTrace<'_, F>,
) -> Result<Option<Polynomial<F, ExtendedLagrangeCoeff>>, GpuFailure> {
    let domain = &pk.vk.domain;
    let cs = &pk.vk.cs;
    let ext_len = domain.extended_len();
    // The routing first: in CPU mode this is false and nothing below runs.
    if !gpu_path_applies::<F>(ext_len)? {
        return Ok(None);
    }
    // A backend without the evaluation does not match this build.
    if !ge::is_available() {
        return Err(GpuFailure::new(
            ErrorKind::Unsupported,
            "quotient numerator: the CUDA backend provides no graph evaluation",
        ));
    }
    let n_pk = pk.sigmas.cosets.len();
    let (program, layout) = build_program(&pk.ev, domain, cs, trace.beta, n_pk)?;
    let advice = trace.phase1_committed.polys_of(&cs.advice_labels());
    let instance = &trace.instance_polys;
    // The prover builds them so; a mismatch is a bug to report.
    assert!(
        advice.len() == cs.num_advice_columns && instance.len() == cs.num_instance_columns,
        "the trace's columns differ from the constraint system's"
    );
    let n_fixed = pk.fixed_cosets.len();
    let used = used_columns(
        &program,
        n_fixed,
        advice.len(),
        instance.len(),
        layout.n_aux(),
    );
    let proof_aux: Vec<usize> =
        (layout.product_base..layout.n_aux()).filter(|&j| used.aux[j]).collect();
    let advice_used: Vec<usize> = (0..advice.len()).filter(|&c| used.advice[c]).collect();
    let instance_used: Vec<usize> = (0..instance.len()).filter(|&c| used.instance[c]).collect();

    let key = key_columns(pk)?;
    require_memory(
        ge::device_memory(),
        device_bytes_needed(ext_len, &used, layout.product_base, key.is_some()),
    )?;

    // Kernel order: beta, gamma, theta, trash challenge, y.
    let scalars = [
        trace.beta,
        trace.gamma,
        trace.theta,
        trace.trash_challenge,
        trace.y,
    ]
    .map(|s| fq_scalar(&s));
    let omega = fq_scalar(&domain.get_extended_omega());
    let g_coset = fq_scalar(&domain.g_coset);
    // The coset powers of coeff_to_extended: [g_coset, g_coset_inv], where the
    // domain sets g_coset_inv = g_coset^2 (g_coset is a cube root of unity).
    let zeta = [g_coset, g_coset.square()];
    let rot_scale: i32 = 1 << (domain.extended_k() - domain.k());
    let key_host = key_host_columns(pk);

    // The proof's columns into the extended coset, on the device.
    let mut coeffs: Vec<&[Fq]> = Vec::new();
    coeffs.extend(advice_used.iter().map(|&c| fq(&advice[c][..])));
    coeffs.extend(instance_used.iter().map(|&c| fq(&instance[c][..])));
    for &j in &proof_aux {
        let label = &layout.proof[j - layout.product_base];
        let poly: &Polynomial<F, Coeff> = trace
            .phase1_committed
            .poly(label)
            .or_else(|| trace.phase2_committed.poly(label))
            .expect("the trace holds every polynomial the program reads");
        coeffs.push(fq(&poly[..]));
    }
    let extended = if coeffs.is_empty() {
        None
    } else {
        Some(ge::coset_extend(&coeffs, domain.extended_k(), zeta)?)
    };
    let proof_col = |pos: usize| extended.as_ref().map(|e| Column::Device(e, pos));

    let key_col = |k: usize| match &key {
        Some(cached) => Column::Device(&cached.columns, k),
        None => Column::Host(key_host[k]),
    };
    let fixed: Vec<Option<Column>> =
        (0..n_fixed).map(|c| used.fixed[c].then(|| key_col(c))).collect();
    let mut advice_cols: Vec<Option<Column>> = vec![None; advice.len()];
    for (pos, &c) in advice_used.iter().enumerate() {
        advice_cols[c] = proof_col(pos);
    }
    let mut instance_cols: Vec<Option<Column>> = vec![None; instance.len()];
    for (pos, &c) in instance_used.iter().enumerate() {
        instance_cols[c] = proof_col(advice_used.len() + pos);
    }
    // l0, l_last, l_active_row and the permutation cosets come from the key
    // (in its device order: fixed, permutation cosets, then the three).
    let mut aux: Vec<Option<Column>> = vec![None; layout.n_aux()];
    for j in (0..layout.product_base).filter(|&j| used.aux[j]) {
        let k = if j < layout.pk_base {
            n_fixed + n_pk + j
        } else {
            n_fixed + (j - layout.pk_base)
        };
        aux[j] = Some(key_col(k));
    }
    for (pos, &j) in proof_aux.iter().enumerate() {
        aux[j] = proof_col(advice_used.len() + instance_used.len() + pos);
    }

    let mut values = domain.empty_extended();
    ge::eval_graph_mixed(
        &program,
        MixedColumns {
            fixed: &fixed,
            advice: &advice_cols,
            instance: &instance_cols,
            aux: &aux,
        },
        &[],
        scalars,
        rot_scale,
        Some(omega),
        try_as_fq_slice_mut(&mut values[..]).expect("F is Fq"),
    )?;
    Ok(Some(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interm(i: u32) -> Src {
        Src::indexed(src::INTERMEDIATE, i as usize)
    }

    /// Runs a program on one row with an interpreter over u64 (wrapping
    /// arithmetic stands in for the field: renaming must not change results).
    fn run(p: &GraphProgram, inputs: &[u64]) -> u64 {
        let mut inter = vec![0u64; p.num_intermediates as usize];
        let load = |s: &Src, inter: &[u64]| match s.kind {
            src::INTERMEDIATE => inter[s.index as usize],
            src::ADVICE => inputs[s.index as usize],
            _ => 7,
        };
        for c in &p.calcs {
            let r = match c.op {
                op::ADD => load(&c.a, &inter).wrapping_add(load(&c.b, &inter)),
                op::SUB => load(&c.a, &inter).wrapping_sub(load(&c.b, &inter)),
                op::MUL => load(&c.a, &inter).wrapping_mul(load(&c.b, &inter)),
                op::SQUARE => load(&c.a, &inter).wrapping_mul(load(&c.a, &inter)),
                op::HORNER => {
                    let f = load(&c.c, &inter);
                    let mut v = load(&c.a, &inter);
                    for k in 0..c.parts_len {
                        v = v
                            .wrapping_mul(f)
                            .wrapping_add(load(&p.parts[(c.parts_offset + k) as usize], &inter));
                    }
                    v
                }
                _ => load(&c.a, &inter),
            };
            inter[c.target as usize] = r;
        }
        inter[p.calcs.last().unwrap().target as usize]
    }

    #[test]
    fn slot_allocation_preserves_results_and_reuses_slots() {
        // A chain of 40 products of pairs, summed by a final Horner over every
        // fifth of them (long-lived), as gate programs are shaped.
        let mut b = Builder::default();
        let mut horner_parts = Vec::new();
        let mut acc = Src::column(src::ADVICE, 0, 0);
        for i in 0..40 {
            let x = b.mul(acc, Src::column(src::ADVICE, i % 4, 0));
            let y = b.add(x, Src::column(src::ADVICE, (i + 1) % 4, 0));
            acc = b.sub(y, x);
            if i % 5 == 0 {
                horner_parts.push(acc);
            }
            let _dead = b.square(y);
        }
        let target = b.fresh();
        let offset = b.parts.len() as u32;
        b.parts.extend(horner_parts.iter().copied());
        b.calcs.push(Calc {
            op: op::HORNER,
            target,
            a: acc,
            c: Src::column(src::ADVICE, 3, 0),
            parts_offset: offset,
            parts_len: horner_parts.len() as u32,
            ..Default::default()
        });
        let unpacked = GraphProgram {
            calcs: b.calcs.clone(),
            parts: b.parts.clone(),
            constants: vec![],
            rotations: vec![0],
            num_intermediates: b.num_intermediates,
        };
        let packed = b.finish(interm(target));
        assert!(
            packed.num_intermediates < unpacked.num_intermediates / 4,
            "{}",
            packed.num_intermediates
        );
        for inputs in [[1u64, 2, 3, 4], [5, 0, 9, 1 << 40], [u64::MAX, 3, 7, 11]] {
            assert_eq!(run(&packed, &inputs), run(&unpacked, &inputs));
        }
    }

    #[test]
    fn read_before_write_stays_out_of_range() {
        // An intermediate never written (1), and one past the program's (2).
        for read in [1, 2] {
            let mut calcs = vec![Calc {
                op: op::STORE,
                target: 0,
                a: interm(read),
                ..Default::default()
            }];
            let slots = allocate_slots(&mut calcs, &mut [], 2);
            assert_eq!(slots, 1);
            assert!(calcs[0].a.index >= slots, "read of {read}");
        }
    }

    #[test]
    fn a_column_read_does_not_hold_an_intermediate_slot() {
        // t0 is last read by the second calculation; the third reads advice
        // column 0, whose index is t0's: t0's slot must be free for t1.
        let a = |c| Src::column(src::ADVICE, c, 0);
        let mut b = Builder::default();
        let t0 = b.add(a(0), a(1));
        let t1 = b.mul(t0, a(2));
        let t2 = b.add(a(0), t1);
        let packed = b.finish(t2);
        assert_eq!(packed.num_intermediates, 1);
        assert_eq!(run(&packed, &[2, 3, 5]), 2 + (2 + 3) * 5);
    }

    #[test]
    fn finish_stores_a_result_no_calculation_ends_with() {
        let a = |c| Src::column(src::ADVICE, c, 0);
        let program = |result: fn(Src, Src) -> Src| {
            let mut b = Builder::default();
            let x = b.add(a(0), a(1));
            let y = b.mul(x, a(2));
            let calcs = b.calcs.len();
            let p = b.finish(result(x, y));
            (p, calcs)
        };
        // The last calculation's target: nothing appended.
        let (p, calcs) = program(|_, y| y);
        assert_eq!(p.calcs.len(), calcs);
        assert_eq!(run(&p, &[2, 3, 5]), 25);
        // An earlier intermediate, and a constant (7 to the interpreter): stored.
        let (p, calcs) = program(|x, _| x);
        assert_eq!((p.calcs.len(), run(&p, &[2, 3, 5])), (calcs + 1, 5));
        let (p, calcs) = program(|_, _| Src::default());
        assert_eq!((p.calcs.len(), run(&p, &[2, 3, 5])), (calcs + 1, 7));
    }

    /// A one-row evaluator over advice columns at rotation 0.
    fn graph(calculations: Vec<(Calculation, usize)>) -> GraphEvaluator<Fq> {
        use crate::plonk::evaluation::CalculationInfo;
        GraphEvaluator::<Fq> {
            constants: vec![],
            rotations: vec![0],
            num_intermediates: calculations.len(),
            calculations: calculations
                .into_iter()
                .map(|(calculation, target)| CalculationInfo {
                    calculation,
                    target,
                })
                .collect(),
        }
    }

    #[test]
    fn inlined_evaluators_keep_their_intermediates_apart() {
        use ValueSource as V;
        // r1 = a0 + a1; then a0 * a2 in the second evaluator's intermediate 0,
        // read with r1 (its previous value): r2 = a0 * a2 + r1.
        let first = graph(vec![(
            Calculation::Add(V::Advice(0, 0), V::Advice(1, 0)),
            0,
        )]);
        let second = graph(vec![
            (Calculation::Mul(V::Advice(0, 0), V::Advice(2, 0)), 0),
            (Calculation::Add(V::Intermediate(0), V::PreviousValue()), 1),
        ]);
        let mut b = Builder::default();
        let r1 = b.inline(&first, Src::scalar(src::PREVIOUS)).result;
        let r2 = b.inline(&second, r1).result;
        assert_eq!(b.num_intermediates, 3);
        assert_eq!(run(&b.finish(r2), &[2, 3, 5]), 2 * 5 + (2 + 3));
    }

    /// An inlined evaluator's named intermediates stay readable after later
    /// evaluators are inlined (LogUp reads chunk 0's table after the other
    /// chunks), and the slot packing keeps them alive until their last read.
    #[test]
    fn named_intermediates_of_an_inlined_evaluator_outlive_later_ones() {
        use ValueSource as V;
        // First: i0 = a0 * a1 (named, read last), i1 = a0 + a2 (its result).
        let first = graph(vec![
            (Calculation::Mul(V::Advice(0, 0), V::Advice(1, 0)), 0),
            (Calculation::Add(V::Advice(0, 0), V::Advice(2, 0)), 1),
        ]);
        // Second: a long chain that would reuse a freed slot.
        let second = graph(
            (0..8)
                .map(|i| {
                    let prev = if i == 0 {
                        V::Advice(1, 0)
                    } else {
                        V::Intermediate(i - 1)
                    };
                    (Calculation::Mul(prev, V::Advice(2, 0)), i)
                })
                .collect(),
        );
        let mut b = Builder::default();
        let first = b.inline(&first, Src::scalar(src::PREVIOUS));
        let named = first.src(&V::Intermediate(0));
        let chain = b.inline(&second, Src::scalar(src::PREVIOUS)).result;
        let t = b.add(chain, first.result);
        let r = b.sub(t, named);
        let inputs = [2u64, 3, 5];
        let chain_value = 3 * 5u64.pow(8);
        assert_eq!(run(&b.finish(r), &inputs), chain_value + (2 + 5) - 2 * 3);
    }

    #[test]
    fn device_bytes_count_the_columns_read() {
        // Read: 3 advice, 1 instance, 2 of the proof's auxiliary columns (from
        // product_base = 3), 2 fixed and 1 of the key's auxiliary columns.
        let used = Used {
            fixed: vec![true, false, true],
            advice: vec![true, true, false, true],
            instance: vec![true, false],
            aux: vec![false, true, false, true, true],
        };
        let bytes = |columns: u64| columns * 32 * 1024 + (512 << 20) + (128 << 20);
        assert_eq!(
            device_bytes_needed(1024, &used, 3, true),
            bytes(3 + 1 + 2 + 1)
        );
        assert_eq!(
            device_bytes_needed(1024, &used, 3, false),
            bytes(3 + 1 + 2 + 2 + 1 + 1)
        );
    }

    #[test]
    fn the_gpu_path_takes_fq_where_the_ntt_goes_to_the_gpu() {
        for rows in [2usize, 1 << 20] {
            assert_eq!(
                gpu_path_applies::<Fq>(rows).ok(),
                backend::should_use_gpu_ntt(rows).ok(),
                "Fq, {rows} rows"
            );
            // Another field is not routed: the routing is not asked, so it
            // needs no GPU.
            assert_eq!(
                gpu_path_applies::<midnight_curves::Fp>(rows),
                Ok(false),
                "another field, {rows} rows"
            );
        }
    }

    #[test]
    fn the_estimate_must_fit_the_free_memory() {
        assert_eq!(require_memory(Some((u64::MAX, 100)), 100), Ok(()));
        let kind = |memory, need| require_memory(memory, need).map_err(|e| e.kind());
        assert_eq!(
            kind(Some((u64::MAX, 99)), 100),
            Err(ErrorKind::OutOfDeviceMemory)
        );
        assert_eq!(kind(None, 0), Err(ErrorKind::DeviceUnavailable));
    }

    #[test]
    fn key_columns_print_whether_they_are_cached() {
        assert_eq!(
            format!("{:?}", KeyColumns::default()),
            "KeyColumns { cached: false }"
        );
    }
}

/// The GPU numerator against the CPU's (`compute_nu_poly_cpu`) on one trace,
/// bit for bit, over a circuit with every section of the program: custom gates,
/// copy constraints across advice, fixed and instance columns in several
/// permutation sets (the last one partial), three LogUp arguments (one input, a
/// batch split into several chunks, a two-column table) and a trashcan.
#[cfg(test)]
mod numerator_tests {
    use blake2b_simd::State as Blake2bState;
    use midnight_curves::Bls12;
    use rand_chacha::ChaCha8Rng;
    use rand_core::SeedableRng;

    use super::*;
    use crate::{
        circuit::{Layouter, SimpleFloorPlanner, Value},
        gpu_accel::backend::{
            self,
            diag::{OpKind, gpu_op_count},
        },
        plonk::{
            Advice, Circuit, Column, Constraints, Error, Fixed, Instance, Selector, TableColumn,
            keygen::create_domain,
            keygen_pk, keygen_vk_with_k,
            prover::{compute_nu_poly_cpu, compute_trace},
        },
        poly::{
            Rotation,
            kzg::{KZGCommitmentScheme, params::ParamsKZG},
        },
        transcript::{CircuitTranscript, Transcript},
    };

    /// Witnesses are `((row + column) * 37) mod PERIOD`: a cell equals the one
    /// a row below it in the previous column, and every value lies in the table
    /// `0..PERIOD`, whose second column holds `(t + 37) mod PERIOD`.
    const PERIOD: u64 = 64;
    const ADVICE: usize = 8;
    const LOOKED_UP: usize = 6;

    fn witness(column: usize, row: usize) -> u64 {
        ((row + column) as u64 * 37) % PERIOD
    }

    #[derive(Clone, Debug)]
    struct MixConfig {
        a: Vec<Column<Advice>>,
        f: Column<Fixed>,
        public: Column<Instance>,
        q: Selector,
        q_lookup: Selector,
        q_trash: Selector,
        t0: TableColumn,
        t1: TableColumn,
    }

    #[derive(Clone, Debug)]
    struct Mix {
        rows: usize,
    }

    impl Circuit<Fq> for Mix {
        type Config = MixConfig;
        type FloorPlanner = SimpleFloorPlanner;
        #[cfg(feature = "circuit-params")]
        type Params = ();

        fn without_witnesses(&self) -> Self {
            self.clone()
        }

        fn configure(meta: &mut ConstraintSystem<Fq>) -> MixConfig {
            let a: Vec<Column<Advice>> = (0..ADVICE).map(|_| meta.advice_column()).collect();
            let f = meta.fixed_column();
            let public = meta.instance_column();
            for &column in &a[..LOOKED_UP] {
                meta.enable_equality(column);
            }
            meta.enable_equality(f);
            meta.enable_equality(public);
            let (q, q_lookup, q_trash) = (
                meta.selector(),
                meta.complex_selector(),
                meta.complex_selector(),
            );
            let (t0, t1) = (meta.lookup_table_column(), meta.lookup_table_column());
            let cur = |meta: &mut crate::plonk::VirtualCells<'_, Fq>, c: usize| {
                meta.query_advice(a[c], Rotation::cur())
            };
            meta.create_gate("a6 = a0 * a1", |meta| {
                let (a0, a1, a6) = (cur(meta, 0), cur(meta, 1), cur(meta, 6));
                Constraints::with_selector(q, vec![a6 - a0 * a1])
            });
            meta.create_gate("a7 = a0 * a1 + 1 (trash)", |meta| {
                let (a0, a1, a7) = (cur(meta, 0), cur(meta, 1), cur(meta, 7));
                let one = Expression::Constant(Fq::ONE);
                Constraints::with_additive_selector(q_trash, vec![a0 * a1 + one - a7])
            });
            meta.lookup("a0 in t0", Some(q_lookup), |meta| vec![(cur(meta, 0), t0)]);
            meta.batched_lookup("a1..a5 in t0", Some(q_lookup), |meta| {
                vec![((1..LOOKED_UP).map(|c| cur(meta, c)).collect(), t0)]
            });
            meta.lookup("(a0, a1) in (t0, t1)", Some(q_lookup), |meta| {
                vec![(cur(meta, 0), t0), (cur(meta, 1), t1)]
            });
            MixConfig {
                a,
                f,
                public,
                q,
                q_lookup,
                q_trash,
                t0,
                t1,
            }
        }

        fn synthesize(
            &self,
            config: MixConfig,
            mut layouter: impl Layouter<Fq>,
        ) -> Result<(), Error> {
            layouter.assign_table(
                || "table",
                |mut table| {
                    for t in 0..PERIOD as usize {
                        let v = |x: u64| Value::known(Fq::from(x));
                        table.assign_cell(|| "t0", config.t0, t, || v(t as u64))?;
                        table.assign_cell(|| "t1", config.t1, t, || v((t as u64 + 37) % PERIOD))?;
                    }
                    Ok(())
                },
            )?;
            let first = layouter.assign_region(
                || "mix",
                |mut region| {
                    let mut cells: Vec<Vec<_>> = Vec::new();
                    for row in 0..self.rows {
                        config.q.enable(&mut region, row)?;
                        config.q_lookup.enable(&mut region, row)?;
                        config.q_trash.enable(&mut region, row)?;
                        let mut row_cells = Vec::new();
                        for (c, &column) in config.a.iter().enumerate() {
                            let x = match c {
                                6 => witness(0, row) * witness(1, row),
                                7 => witness(0, row) * witness(1, row) + 1,
                                _ => witness(c, row),
                            };
                            row_cells.push(region.assign_advice(
                                || "a",
                                column,
                                row,
                                || Value::known(Fq::from(x)),
                            )?);
                        }
                        let fixed = region.assign_fixed(
                            || "f",
                            config.f,
                            row,
                            || Value::known(Fq::from(witness(0, row))),
                        )?;
                        region.constrain_equal(fixed.cell(), row_cells[0].cell())?;
                        cells.push(row_cells);
                    }
                    // a_{c+1} at a row equals a_c a row below.
                    for row in 0..self.rows - 1 {
                        for c in 0..LOOKED_UP - 1 {
                            region.constrain_equal(
                                cells[row][c + 1].cell(),
                                cells[row + 1][c].cell(),
                            )?;
                        }
                    }
                    Ok(cells[0][0].clone())
                },
            )?;
            layouter.constrain_instance(first.cell(), config.public, 0)
        }
    }

    #[test]
    fn gpu_numerator_equals_the_cpu_numerator() {
        assert!(
            midnight_bls12_381_cuda::is_gpu_available(),
            "no GPU backend (ICICLE_BACKEND_INSTALL_DIR?)"
        );
        crate::init_gpu_backend().expect("a usable GPU");
        midnight_bls12_381_cuda::settle_calibration();
        // The smallest domain whose extension the routing sends to the GPU
        // (in Auto mode too), with room for the table.
        let k = (8..)
            .find(|&k| {
                let (domain, ..) = create_domain::<Fq, Mix>(
                    k,
                    #[cfg(feature = "circuit-params")]
                    (),
                );
                backend::should_use_gpu_ntt(domain.extended_len()).expect("a usable GPU")
            })
            .unwrap();
        let circuit = Mix { rows: (1 << k) / 2 };
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let params = ParamsKZG::<Bls12>::unsafe_setup(k, &mut rng);
        let vk = keygen_vk_with_k::<_, KZGCommitmentScheme<Bls12>, _>(&params, &circuit, k)
            .expect("keygen_vk");
        let pk = keygen_pk(vk, &circuit).expect("keygen_pk");

        // The shapes this test is for.
        let cs = &pk.vk.cs;
        let chunk_len = cs.degree() - 2;
        let n_perm = cs.permutation.columns.len();
        assert!(
            n_perm > chunk_len && n_perm % chunk_len != 0,
            "{n_perm} permutation columns in sets of {chunk_len}"
        );
        assert!(
            pk.ev.lookups.iter().any(|chunks| chunks.len() > 1),
            "no LogUp argument in several chunks"
        );
        assert_eq!(cs.trashcans.len(), 1);

        let public = [Fq::from(witness(0, 0))];
        let mut transcript = CircuitTranscript::<Blake2bState>::init();
        let trace = compute_trace(
            &params,
            &pk,
            &circuit,
            #[cfg(feature = "committed-instances")]
            0,
            &[&public],
            &mut transcript,
            &mut rng,
        )
        .expect("compute_trace");

        let evals = gpu_op_count(backend::line_id(), OpKind::GraphEval);
        let gpu = try_compute_nu_poly(&pk, &trace)
            .expect("the GPU numerator")
            .expect("the GPU path applies");
        assert_eq!(
            gpu_op_count(backend::line_id(), OpKind::GraphEval) - evals,
            1,
            "one graph evaluation"
        );
        let cpu = compute_nu_poly_cpu(&pk, &trace);
        assert!(
            gpu[..] == cpu[..],
            "the GPU numerator differs from the CPU's"
        );
        // The key's columns stay on the device; a second evaluation reads them.
        assert_eq!(
            format!("{:?}", pk.gpu_columns),
            "KeyColumns { cached: true }"
        );
        let again = try_compute_nu_poly(&pk, &trace)
            .expect("the GPU numerator")
            .expect("the GPU path applies");
        assert!(again[..] == cpu[..], "the second GPU numerator differs");
    }
}
