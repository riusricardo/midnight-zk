//! Sharing a batch of commitments between the GPU and the CPU.
//!
//! A batch commit ([`super::params::ParamsKZG::commit_lagrange_batch`]) runs
//! one MSM per polynomial. The GPU runs its MSMs one after another while the
//! CPU waits; this module lets the CPU take a share. Both devices compute the
//! same group element for an MSM, so the commitments (and the proof) do not
//! depend on which device computed which.
//!
//! The share is planned from measured costs. MSMs are grouped into classes by
//! what the CPU's cost depends on beyond the size: how many scalars are zero
//! and whether the scalars are small (BLST's Pippenger skips zero digits). For
//! each class the process keeps a running estimate of the time one MSM takes on
//! each device, updated after every batch, and the plan moves to the CPU the
//! MSMs it is relatively best at, as long as that shortens the batch. A class
//! the CPU has not run yet is measured by giving the CPU one of its MSMs, in a
//! batch of at least [`PROBE_MIN_BATCH`] where the CPU has nothing else to do.
//!
//! The CPU takes a share only while the process creates at most one proof
//! (`create_proof` holds a [`proof_in_flight`] guard). Proofs created at once,
//! as by a proof server's workers, keep the CPU busy with their own phases, so
//! their batches stay on the GPU.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
    time::Duration,
};

use ff::Field;
use midnight_curves::Fq;

/// Smallest batch in which an unmeasured class is probed on the CPU.
pub(crate) const PROBE_MIN_BATCH: usize = 4;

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

/// Which MSMs of a batch of these classes the CPU computes (`true`).
pub(crate) fn plan(classes: &[MsmClass]) -> Vec<bool> {
    plan_with(&estimates_of(classes))
}

/// [`plan`] for given per-MSM estimates.
pub(crate) fn plan_with(estimates: &[Estimate]) -> Vec<bool> {
    let n = estimates.len();
    let mut on_cpu = vec![false; n];
    if n < 2 {
        return on_cpu;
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
            on_cpu[i] = true;
            (cpu_total, gpu_total) = (c, g);
        }
    }
    // Probe an unmeasured class when the CPU would otherwise be idle.
    if n >= PROBE_MIN_BATCH && !on_cpu.contains(&true) {
        if let Some(i) = (0..n).rev().find(|&i| estimates[i].cpu.is_none()) {
            on_cpu[i] = true;
        }
    }
    on_cpu
}

fn blend(old: Option<f64>, new: f64) -> f64 {
    old.map_or(new, |o| o + WEIGHT * (new - o))
}

/// Records a batch the plan split: the CPU's MSMs with their times, and the
/// GPU's share (the MSMs `on_cpu` leaves to it) with the time it took, unless
/// one of the GPU's MSMs failed and was computed on the CPU (that time is not
/// the GPU's).
pub(crate) fn record_batch(
    classes: &[MsmClass],
    on_cpu: &[bool],
    cpu: &[(MsmClass, Duration)],
    gpu_time: Duration,
    gpu_failed: bool,
) {
    let gpu_classes: Vec<MsmClass> = classes
        .iter()
        .zip(on_cpu)
        .filter(|(_, cpu)| !**cpu)
        .map(|(class, _)| *class)
        .collect();
    record(
        cpu,
        (!gpu_failed).then_some((gpu_classes.as_slice(), gpu_time)),
    );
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
    if let Some((classes, total)) = gpu {
        if !classes.is_empty() {
            let each = total.as_secs_f64() / classes.len() as f64;
            for class in classes {
                let e = table.entry(*class).or_default();
                e.gpu = Some(blend(e.gpu, each));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn est(cpu: Option<f64>, gpu: Option<f64>) -> Estimate {
        Estimate { cpu, gpu }
    }

    fn cpu_count(plan: &[bool]) -> usize {
        plan.iter().filter(|c| **c).count()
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
        assert!(plan[2] && plan[4]);
        assert_eq!(cpu_count(&plan), 2);
    }

    #[test]
    fn unmeasured_classes_are_probed_once_in_large_enough_batches() {
        let fresh = vec![Estimate::default(); PROBE_MIN_BATCH];
        assert_eq!(cpu_count(&plan_with(&fresh)), 1);
        let small = vec![Estimate::default(); PROBE_MIN_BATCH - 1];
        assert_eq!(cpu_count(&plan_with(&small)), 0);
        // GPU measured, CPU not: still one probe.
        let gpu_only = vec![est(None, Some(1.0)); 8];
        assert_eq!(cpu_count(&plan_with(&gpu_only)), 1);
        // No probe while the CPU already has work.
        let mut mixed = vec![est(Some(1.0), Some(1.0)); 8];
        mixed[7] = est(None, Some(1.0));
        let plan = plan_with(&mixed);
        assert!(!plan[7]);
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
        assert_eq!(plan_with(&[est(Some(0.1), Some(1.0))]), vec![false]);
        assert!(plan_with(&[]).is_empty());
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
            false,
        );
        assert_eq!(
            estimates_of(&[a, b]),
            vec![est(Some(1.0), None), est(None, Some(3.0))]
        );
        // One of the GPU's MSMs failed: the batch's time is not the GPU's.
        record_batch(&[c], &[false], &[], Duration::from_secs(5), true);
        assert_eq!(estimates_of(&[c]), vec![est(None, None)]);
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
        assert_eq!(plan_with(&estimates), vec![true, true, false]);
    }

    #[test]
    fn the_lowest_cpu_to_gpu_ratio_goes_first() {
        let estimates = [
            est(Some(1.0), Some(1.0)),
            est(Some(1.0), Some(1.0)),
            est(Some(1.0), Some(2.0)),
        ];
        assert_eq!(plan_with(&estimates), vec![false, false, true]);
    }

    #[test]
    fn proofs_at_once_keep_their_batches_on_the_gpu() {
        let (_first, _second) = (proof_in_flight(), proof_in_flight());
        assert!(!cpu_share_allowed());
    }
}
