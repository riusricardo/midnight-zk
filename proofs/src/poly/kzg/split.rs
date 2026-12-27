//! Sharing a batch of commitments between the GPU and the CPU.
//!
//! A commitment group (`KZGCommitmentScheme::commit_many`, on the GPU through
//! [`super::gpu`]) runs one MSM per polynomial. The GPU runs its MSMs one after
//! another while the CPU waits; this module lets the CPU take a share. Both
//! devices compute the same group element for an MSM, so the commitments (and
//! the proof) do not depend on which device computed which.
//!
//! The share is planned from measured costs. MSMs are grouped into classes by
//! what the CPU's cost depends on beyond the size: how many scalars are zero
//! and whether the scalars are small (the CPU's Pippenger skips zero digits).
//! For each class the process keeps a running estimate of the time one MSM
//! takes on each device, updated after every batch, and the plan moves to the
//! CPU the MSMs it is relatively best at, as long as that shortens the batch. A
//! class the CPU has not run yet is measured in a batch of at least
//! [`PROBE_MIN_BATCH`] where the CPU has nothing else to do: it is timed on a
//! sample of one of the MSMs ([`time_on_sample`]) while the GPU computes them
//! all. A whole MSM is no measure to take: for a large circuit it can hold the
//! batch up for longer than the rest of the proof takes.
//!
//! The CPU takes a share only while the process creates at most one proof
//! (`create_proof` holds a [`proof_in_flight`] guard). Proofs created at once,
//! as by a proof server's workers, keep the CPU busy with their own phases, so
//! their batches stay on the GPU.

use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use ff::Field;
use midnight_curves::Fq;

/// Smallest batch in which the CPU is timed on an unmeasured class.
pub(crate) const PROBE_MIN_BATCH: usize = 4;

/// The most terms the CPU is timed on.
const SAMPLE: usize = 1 << 14;

/// Weight of a new measurement in the running estimates.
const WEIGHT: f64 = 0.3;

/// Proofs the process is creating (`create_proof`).
static PROOFS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Counts a proof as in flight until it is dropped, also when the proof fails
/// or panics.
#[must_use = "the proof counts as in flight only while this lives"]
pub(crate) struct InFlight<'a>(&'a AtomicUsize);

impl<'a> InFlight<'a> {
    fn enter(count: &'a AtomicUsize) -> Self {
        count.fetch_add(1, Ordering::Relaxed);
        InFlight(count)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Counts the calling proof as in flight while the result lives.
pub(crate) fn proof_in_flight() -> InFlight<'static> {
    InFlight::enter(&PROOFS_IN_FLIGHT)
}

/// Whether the CPU may take a share of a batch now (see the module doc).
pub(crate) fn cpu_share_allowed() -> bool {
    share_allowed(PROOFS_IN_FLIGHT.load(Ordering::Relaxed))
}

fn share_allowed(proofs_in_flight: usize) -> bool {
    proofs_in_flight <= 1
}

/// What an MSM's relative CPU cost depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MsmClass {
    log_size: u32,
    /// Share of zero scalars, in quarters (0..=3).
    zero_quarter: u8,
    /// Most sampled non-zero scalars are below 2^128.
    small: bool,
}

impl MsmClass {
    /// The class of an MSM over `scalars`.
    pub(crate) fn of(scalars: &[Fq]) -> Self {
        let n = scalars.len();
        let zeros = scalars.iter().filter(|s| s.is_zero_vartime()).count();
        let zero_quarter = ((zeros * 4) / n.max(1)).min(3) as u8;
        let step = (n / 64).max(1);
        let (mut sampled, mut small) = (0usize, 0usize);
        for s in scalars.iter().step_by(step).filter(|s| !s.is_zero_vartime()).take(64) {
            sampled += 1;
            if s.to_bytes_le()[16..].iter().all(|b| *b == 0) {
                small += 1;
            }
        }
        MsmClass {
            log_size: n.next_power_of_two().trailing_zeros(),
            zero_quarter,
            small: 2 * small > sampled,
        }
    }
}

/// Seconds one MSM of a class takes on each device, as measured so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Estimate {
    pub(crate) cpu: Option<f64>,
    pub(crate) gpu: Option<f64>,
}

static ESTIMATES: Mutex<Option<HashMap<MsmClass, Estimate>>> = Mutex::new(None);

fn estimates_of(classes: &[MsmClass]) -> Vec<Estimate> {
    let table = ESTIMATES.lock().unwrap_or_else(|e| e.into_inner());
    classes
        .iter()
        .map(|c| table.as_ref().and_then(|t| t.get(c)).copied().unwrap_or_default())
        .collect()
}

/// What the CPU does while the GPU computes a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Share {
    /// The MSMs the CPU computes (`true`); the GPU computes the others.
    pub(crate) on_cpu: Vec<bool>,
    /// The MSM of an unmeasured class that the CPU is timed on.
    pub(crate) probe: Option<usize>,
}

impl Share {
    /// Nothing: the GPU computes all `n` MSMs.
    pub(crate) fn none(n: usize) -> Self {
        Share {
            on_cpu: vec![false; n],
            probe: None,
        }
    }
}

/// The CPU's share of a batch of these classes.
pub(crate) fn plan(classes: &[MsmClass]) -> Share {
    plan_with(&estimates_of(classes))
}

/// [`plan`] for given per-MSM estimates.
pub(crate) fn plan_with(estimates: &[Estimate]) -> Share {
    let n = estimates.len();
    let mut share = Share::none(n);
    if n < 2 {
        return share;
    }
    // GPU time of each MSM; an unmeasured one counts as the batch's mean.
    let known: Vec<f64> = estimates.iter().filter_map(|e| e.gpu).collect();
    let mean = if known.is_empty() {
        None
    } else {
        Some(known.iter().sum::<f64>() / known.len() as f64)
    };
    if let Some(mean) = mean {
        let gpu: Vec<f64> = estimates.iter().map(|e| e.gpu.unwrap_or(mean)).collect();
        // Move MSMs to the CPU, lowest CPU-to-GPU ratio first, while the time
        // until both devices are done keeps dropping.
        let mut order: Vec<(f64, usize)> = (0..n)
            .filter_map(|i| estimates[i].cpu.map(|c| (c / gpu[i].max(f64::MIN_POSITIVE), i)))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut cpu_total, mut gpu_total) = (0.0f64, gpu.iter().sum::<f64>());
        for (_, i) in order {
            let cpu_cost = estimates[i].cpu.expect("ordered MSMs have a CPU estimate");
            let (c, g) = (cpu_total + cpu_cost, gpu_total - gpu[i]);
            if c.max(g) >= cpu_total.max(gpu_total) {
                break;
            }
            share.on_cpu[i] = true;
            (cpu_total, gpu_total) = (c, g);
        }
    }
    // Time the CPU on an unmeasured class when it would otherwise be idle.
    if n >= PROBE_MIN_BATCH && !share.on_cpu.contains(&true) {
        share.probe = (0..n).rev().find(|&i| estimates[i].cpu.is_none());
    }
    share
}

/// The time `msm` takes on the CPU for these terms, from a sample of at most
/// [`SAMPLE`] of them. The step between them is odd, so that a column whose
/// rows repeat with a power of two is sampled as sparse as it is.
pub(crate) fn time_on_sample<S: Copy, B: Copy, R>(
    scalars: &[S],
    bases: &[B],
    msm: impl FnOnce(&[S], &[B]) -> R,
) -> Duration {
    let step = scalars.len().div_ceil(SAMPLE) | 1;
    let terms = scalars.iter().zip(bases).step_by(step);
    let (sample, sample_bases): (Vec<S>, Vec<B>) = terms.map(|(s, b)| (*s, *b)).unzip();
    let start = Instant::now();
    std::hint::black_box(msm(&sample, &sample_bases));
    start.elapsed().mul_f64(scalars.len() as f64 / sample.len().max(1) as f64)
}

fn blend(old: Option<f64>, new: f64) -> f64 {
    old.map_or(new, |o| o + WEIGHT * (new - o))
}

/// Records a batch the plan split: the CPU's MSMs with their times, and the
/// GPU's share (the MSMs `on_cpu` leaves to it) with the time it took.
pub(crate) fn record_batch(
    classes: &[MsmClass],
    on_cpu: &[bool],
    cpu: &[(MsmClass, Duration)],
    gpu_time: Duration,
) {
    let gpu_classes: Vec<MsmClass> = classes
        .iter()
        .zip(on_cpu)
        .filter(|(_, cpu)| !**cpu)
        .map(|(class, _)| *class)
        .collect();
    record(cpu, Some((gpu_classes.as_slice(), gpu_time)));
}

/// Records a batch: the time of each CPU MSM, and the GPU's MSMs with the time
/// they took together (none when the GPU took no MSM or one of them failed).
pub(crate) fn record(cpu: &[(MsmClass, Duration)], gpu: Option<(&[MsmClass], Duration)>) {
    let mut table = ESTIMATES.lock().unwrap_or_else(|e| e.into_inner());
    let table = table.get_or_insert_with(HashMap::new);
    for (class, t) in cpu {
        let e = table.entry(*class).or_default();
        e.cpu = Some(blend(e.cpu, t.as_secs_f64()));
    }
    if let Some((classes, total)) = gpu
        && !classes.is_empty()
    {
        let each = total.as_secs_f64() / classes.len() as f64;
        for class in classes {
            let e = table.entry(*class).or_default();
            e.gpu = Some(blend(e.gpu, each));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn est(cpu: Option<f64>, gpu: Option<f64>) -> Estimate {
        Estimate { cpu, gpu }
    }

    fn cpu_count(share: &Share) -> usize {
        share.on_cpu.iter().filter(|c| **c).count()
    }

    #[test]
    fn devices_of_equal_speed_share_a_batch() {
        let plan = plan_with(&vec![est(Some(1.0), Some(1.0)); 10]);
        assert_eq!(cpu_count(&plan), 5);
    }

    #[test]
    fn a_slower_cpu_takes_a_smaller_share() {
        // CPU three times slower: the CPU's share is about a quarter.
        let plan = plan_with(&vec![est(Some(3.0), Some(1.0)); 12]);
        assert_eq!(cpu_count(&plan), 3);
        // Much slower: the CPU takes nothing (it would finish last).
        let plan = plan_with(&vec![est(Some(50.0), Some(1.0)); 12]);
        assert_eq!(cpu_count(&plan), 0);
    }

    #[test]
    fn a_faster_cpu_takes_most_of_the_batch() {
        let plan = plan_with(&vec![est(Some(0.5), Some(1.0)); 9]);
        assert_eq!(cpu_count(&plan), 6);
    }

    #[test]
    fn the_cpu_takes_the_msms_it_is_best_at() {
        let mut estimates = vec![est(Some(4.0), Some(1.0)); 6];
        estimates[2] = est(Some(1.0), Some(1.0));
        estimates[4] = est(Some(1.0), Some(1.0));
        let plan = plan_with(&estimates);
        assert!(plan.on_cpu[2] && plan.on_cpu[4]);
        assert_eq!(cpu_count(&plan), 2);
    }

    #[test]
    fn the_cpu_is_timed_on_an_unmeasured_class_in_large_enough_batches() {
        // It is timed on one MSM, and the GPU computes that one too.
        let timed_on = |i, n| Share {
            probe: Some(i),
            ..Share::none(n)
        };
        let fresh = vec![Estimate::default(); PROBE_MIN_BATCH];
        assert_eq!(
            plan_with(&fresh),
            timed_on(PROBE_MIN_BATCH - 1, PROBE_MIN_BATCH)
        );
        let small = vec![Estimate::default(); PROBE_MIN_BATCH - 1];
        assert_eq!(plan_with(&small), Share::none(PROBE_MIN_BATCH - 1));
        // GPU measured, CPU not: still.
        let gpu_only = vec![est(None, Some(1.0)); 8];
        assert_eq!(plan_with(&gpu_only), timed_on(7, 8));
        // Not a class it has a time for.
        let mut slow = vec![est(Some(50.0), Some(1.0)); 8];
        assert_eq!(plan_with(&slow), Share::none(8));
        slow[3] = est(None, Some(1.0));
        assert_eq!(plan_with(&slow), timed_on(3, 8));
        // Nor while it has MSMs to compute.
        let mut mixed = vec![est(Some(1.0), Some(1.0)); 8];
        mixed[7] = est(None, Some(1.0));
        let plan = plan_with(&mixed);
        assert!(cpu_count(&plan) > 0 && !plan.on_cpu[7]);
        assert_eq!(plan.probe, None);
    }

    #[test]
    fn a_large_msm_is_timed_on_a_sample_of_its_terms() {
        let pause = Duration::from_millis(5);
        for n in [1, 10, SAMPLE, SAMPLE + 1, 100 * SAMPLE] {
            let scalars: Vec<usize> = (0..n).collect();
            // The bases of a circuit can be more than an MSM's terms.
            let bases: Vec<usize> = (0..n + 3).collect();
            let mut taken = Vec::new();
            let time = time_on_sample(&scalars, &bases, |scalars, bases| {
                assert_eq!(scalars, bases, "each scalar with its own base");
                taken = scalars.to_vec();
                std::thread::sleep(pause);
            });
            assert!(taken.len() <= SAMPLE, "{} terms of {n}", taken.len());
            assert!(3 * taken.len() >= n.min(SAMPLE), "{} of {n}", taken.len());
            // From all of the MSM, and for all of it.
            let step = n.div_ceil(taken.len());
            assert!(taken[0] == 0 && n - taken[taken.len() - 1] <= step);
            assert!(time >= pause.mul_f64(n as f64 / taken.len() as f64));
        }
        // No term, no division by nothing.
        time_on_sample::<u8, u8, _>(&[], &[], |scalars, _| assert!(scalars.is_empty()));
    }

    #[test]
    fn a_sample_is_as_sparse_as_the_msm() {
        let n = 1 << 20;
        for period in [2, 64, 1024] {
            let scalars: Vec<bool> = (0..n).map(|i| i % period == 0).collect();
            time_on_sample(&scalars, &scalars, |sample, _| {
                let set = sample.iter().filter(|s| **s).count() * period;
                let len = sample.len();
                assert!(
                    set.abs_diff(len) * 8 <= len,
                    "one in {period}: {set} of {len}"
                );
            });
        }
    }

    #[test]
    fn proofs_count_while_in_flight() {
        let count = AtomicUsize::new(0);
        let first = InFlight::enter(&count);
        {
            let _second = InFlight::enter(&count);
            assert_eq!(count.load(Ordering::Relaxed), 2);
        }
        assert_eq!(count.load(Ordering::Relaxed), 1);
        let failed = std::panic::catch_unwind(|| {
            let _third = InFlight::enter(&count);
            panic!("a proof that panics");
        });
        assert!(failed.is_err());
        assert_eq!(
            count.load(Ordering::Relaxed),
            1,
            "a panicked proof is no longer counted"
        );
        drop(first);
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn only_a_lone_proof_shares_with_the_cpu() {
        assert!(share_allowed(0), "commitments outside a proof, e.g. keygen");
        assert!(share_allowed(1));
        assert!(!share_allowed(2));
    }

    #[test]
    fn single_msms_stay_on_the_gpu() {
        assert_eq!(plan_with(&[est(Some(0.1), Some(1.0))]), Share::none(1));
        assert_eq!(plan_with(&[]), Share::none(0));
    }

    #[test]
    fn classes_separate_sparse_small_and_dense_scalars() {
        use rand_core::OsRng;
        let n = 1 << 10;
        let dense: Vec<Fq> = (0..n).map(|_| Fq::random(OsRng)).collect();
        let sparse_small: Vec<Fq> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    Fq::from(i as u64)
                } else {
                    Fq::ZERO
                }
            })
            .collect();
        let d = MsmClass::of(&dense);
        let s = MsmClass::of(&sparse_small);
        assert_eq!((d.log_size, d.zero_quarter, d.small), (10, 0, false));
        assert_eq!((s.log_size, s.zero_quarter, s.small), (10, 3, true));
        assert_ne!(d, s);
    }

    #[test]
    fn the_zero_share_is_counted_in_quarters() {
        for (zeros, quarter) in [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 1),
            (4, 2),
            (5, 2),
            (6, 3),
            (7, 3),
            (8, 3),
        ] {
            let scalars: Vec<Fq> =
                (0..8u64).map(|i| if i < zeros { Fq::ZERO } else { Fq::from(i + 1) }).collect();
            assert_eq!(
                MsmClass::of(&scalars).zero_quarter,
                quarter,
                "{zeros} zeros of 8"
            );
        }
    }

    #[test]
    fn the_sample_spans_the_whole_batch() {
        // Small scalars at even positions, large ones at odd: the sample takes
        // every second scalar of 128 (64 samples), so it sees the small ones.
        let scalars: Vec<Fq> = (0..128u64)
            .map(|i| {
                if i % 2 == 0 {
                    Fq::from(i + 1)
                } else {
                    -Fq::from(i + 1)
                }
            })
            .collect();
        assert!(MsmClass::of(&scalars).small);
    }

    #[test]
    fn zero_scalars_are_not_sampled() {
        // One large scalar among zeros: the sample is that scalar alone.
        let mut scalars = vec![Fq::ZERO; 64];
        scalars[5] = -Fq::ONE;
        assert!(!MsmClass::of(&scalars).small);
    }

    #[test]
    fn small_means_more_than_half_of_the_sample() {
        assert!(!MsmClass::of(&[Fq::from(7u64), -Fq::from(7u64)]).small);
        assert!(MsmClass::of(&[Fq::from(7u64), Fq::from(8u64), -Fq::from(7u64)]).small);
    }

    #[test]
    fn estimates_move_by_the_weight_toward_a_new_measurement() {
        assert_eq!(blend(None, 2.0), 2.0);
        assert_eq!(blend(Some(1.0), 3.0), 1.0 + WEIGHT * 2.0);
        assert_eq!(blend(Some(3.0), 1.0), 3.0 - WEIGHT * 2.0);
    }

    #[test]
    fn a_recorded_batch_updates_the_estimates_the_plan_reads() {
        // Classes no batch of a real proof has (the table is process-wide).
        let cpu_class = MsmClass {
            log_size: 40,
            zero_quarter: 1,
            small: true,
        };
        let gpu_class = MsmClass {
            log_size: 41,
            zero_quarter: 2,
            small: false,
        };
        let two_gpu_msms = [gpu_class, gpu_class];
        record(
            &[(cpu_class, Duration::from_secs(2))],
            Some((&two_gpu_msms, Duration::from_secs(4))),
        );
        assert_eq!(
            estimates_of(&[cpu_class, gpu_class]),
            vec![est(Some(2.0), None), est(None, Some(2.0))]
        );
        let classes = [gpu_class, cpu_class, gpu_class, gpu_class];
        assert_eq!(plan(&classes), plan_with(&estimates_of(&classes)));
    }

    #[test]
    fn a_batch_records_the_gpu_time_for_its_gpu_share_only() {
        // Classes no batch of a real proof has (the table is process-wide).
        let class = |log_size| MsmClass {
            log_size,
            zero_quarter: 0,
            small: true,
        };
        let (a, b, c) = (class(42), class(43), class(44));
        record_batch(
            &[a, b, b],
            &[true, false, false],
            &[(a, Duration::from_secs(1))],
            Duration::from_secs(6),
        );
        assert_eq!(
            estimates_of(&[a, b]),
            vec![est(Some(1.0), None), est(None, Some(3.0))]
        );
        // A batch the CPU took whole records nothing for the GPU.
        record_batch(
            &[c],
            &[true],
            &[(c, Duration::from_secs(5))],
            Duration::ZERO,
        );
        assert_eq!(estimates_of(&[c]), vec![est(Some(5.0), None)]);
    }

    #[test]
    fn two_msms_are_shared() {
        assert_eq!(cpu_count(&plan_with(&[est(Some(1.0), Some(1.0)); 2])), 1);
    }

    #[test]
    fn an_unmeasured_gpu_time_counts_as_the_mean_of_the_measured() {
        let estimates = [
            est(Some(1.0), Some(1.0)),
            est(Some(1.0), Some(2.0)),
            est(Some(2.0), None),
        ];
        assert_eq!(plan_with(&estimates).on_cpu, [true, true, false]);
    }

    #[test]
    fn the_lowest_cpu_to_gpu_ratio_goes_first() {
        let estimates = [
            est(Some(1.0), Some(1.0)),
            est(Some(1.0), Some(1.0)),
            est(Some(1.0), Some(2.0)),
        ];
        assert_eq!(plan_with(&estimates).on_cpu, [false, false, true]);
    }

    #[test]
    fn proofs_at_once_keep_their_batches_on_the_gpu() {
        let (_first, _second) = (proof_in_flight(), proof_in_flight());
        assert!(!cpu_share_allowed());
    }
}
