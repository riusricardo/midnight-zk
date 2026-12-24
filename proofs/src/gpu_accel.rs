/*
 * Copyright (C) 2026 Midnight Contributors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

//! The GPU bridge: everything this crate takes from the CUDA backend
//! (`midnight-bls12-381-cuda`) is re-exported here, from one backend line, so
//! the rest of the crate imports GPU items from `crate::gpu_accel` only.

// =============================================================================
// Re-exports from midnight-bls12-381-cuda
// =============================================================================

pub use backend::{
    CalibrationReport,
    ErrorKind,
    GpuError,
    GpuFailure,
    // MSM context, its async handle, and SRS bases on the device
    GpuMsmContext,
    PrecomputedBases,

    Provenance,

    // Autotune calibration (GPU/CPU crossovers + MSM window, measured once per
    // machine and persisted). A server that reaches the backend only through
    // this crate mounts `autotune_cli` as a subcommand and reads the effective
    // values with `calibration_report`. `min_gpu_size` / `min_ntt_gpu_size`
    // return the crossovers this crate's prover routes by; unless pinned by
    // its env override, the first call to either loads the persisted
    // calibration into this backend instance (measuring if there is none).
    autotune_cli,
    backend_info,

    calibration_report,
    dispatch_ntt_inplace,
    // A GPU failure's way out of a proof: `fail` leaves with it through the
    // signatures that return bare values, `catch` returns it at this crate's
    // public entries
    failure::{catch, fail},
    // Type-checked views of this crate's generic types as the line's
    is_fq,
    is_g1_affine,
    min_gpu_size,
    min_ntt_gpu_size,
    msm::MsmHandle,
    projective_to_curve,
    run_calibration,
    try_as_fq_slice,
    try_as_fq_slice_mut,
    try_as_g1_affine_slice,
};
/// The backend line this fork is built on: the typed surface of
/// `midnight-bls12-381-cuda` instantiated for this fork's `midnight_curves`
/// package. The line name below is the ONLY line-specific token in this crate;
/// everything typed is reached through `backend::…`, and the curves-free core
/// (`config`, `diag`, `is_gpu_available`, …) is the same through this path or
/// the crate root. `_BACKEND_LINE_IS_THIS_FORKS_CURVES` fails the build if the
/// line's curves types are not this fork's.
pub use midnight_bls12_381_cuda::v04 as backend;

/// Compile-time wiring guard: this crate builds only if the backend line named
/// above takes this fork's `midnight_curves` types, i.e. the line's curves
/// package and this fork's are one package (the workspace `[patch.crates-io]`
/// redirect). A fork wired to the other line fails here with a type mismatch.
const _BACKEND_LINE_IS_THIS_FORKS_CURVES: fn(
    midnight_curves::Fq,
    midnight_curves::G1Affine,
    midnight_curves::G1Projective,
) -> (
    backend::curves::Fq,
    backend::curves::G1Affine,
    backend::curves::G1Projective,
) = |f, a, p| (f, a, p);

/// Whether an MSM of `size` points runs on the GPU (`MIDNIGHT_DEVICE` and the
/// calibrated crossover); `false` is the CPU, by that rule. A process whose
/// device mode needs a GPU it cannot use leaves the proof with that failure
/// ([`fail`]): nothing is routed to the CPU in the GPU's place.
pub fn should_use_gpu(size: usize) -> bool {
    backend::should_use_gpu(size).unwrap_or_else(|e| fail(e))
}

/// Whether an NTT of `size` elements runs on the GPU, as [`should_use_gpu`].
pub fn should_use_gpu_ntt(size: usize) -> bool {
    backend::should_use_gpu_ntt(size).unwrap_or_else(|e| fail(e))
}

/// Start-up: establishes what the process's device mode requires, once, so
/// that the first proof does not pay for it and a deployment without the GPU
/// it was configured for does not start. CPU mode (`MIDNIGHT_DEVICE=cpu`)
/// requires nothing and loads nothing. Auto and forced GPU mode require a
/// usable GPU: the backend libraries, the configured device, a warm-up
/// operation of every proof line and, in Auto mode, the calibration. The
/// error names the device, the cause and the CPU mode; a process that goes on
/// after it gets the same error from every proof.
pub fn init_gpu_backend() -> Result<(), GpuError> {
    backend::initialize()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runtime twin of `_BACKEND_LINE_IS_THIS_FORKS_CURVES`: the backend
    /// line's dispatch recognises this fork's curves types by `TypeId`.
    #[test]
    fn test_backend_line_is_this_forks_curves() {
        assert!(is_fq::<midnight_curves::Fq>());
        assert!(is_g1_affine::<midnight_curves::G1Affine>());
        assert!(try_as_g1_affine_slice::<midnight_curves::G1Affine>(&[]).is_some());
    }
}
