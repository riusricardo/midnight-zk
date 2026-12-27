//! The SRS points of a [`super::params::ParamsKZG`] for the GPU.

use std::sync::OnceLock;

use group::{prime::PrimeCurveAffine, Curve};
use midnight_curves::pairing::Engine;

use crate::gpu_accel::{
    projective_to_curve, try_as_fq_slice, try_as_g1_affine_slice, BasesSlot, GpuFailure,
    GpuMsmContext,
};

/// What the GPU needs of one vector of SRS points to commit against it: the
/// points in affine form, on the host, and their place on the device.
///
/// The first commitment makes both. The device's copy leaves it when another
/// operation needs the room, and the next commitment puts it back from the
/// host's, or reads the host's when there is no room for it
/// (`GpuMsmContext::msm_over`). Only for midnight BLS12-381, the engine that
/// has a GPU path (`is_gpu_engine`): for another one it panics.
pub(crate) struct GpuBases<E: Engine> {
    affine: OnceLock<Vec<E::G1Affine>>,
    slot: BasesSlot,
}

impl<E: Engine> Default for GpuBases<E> {
    fn default() -> Self {
        Self {
            affine: OnceLock::new(),
            slot: BasesSlot::new(),
        }
    }
}

impl<E: Engine> GpuBases<E> {
    /// `points` in affine form. They are the vector that these bases belong to,
    /// at every call.
    fn affine(&self, points: &[E::G1]) -> &[midnight_curves::G1Affine] {
        let affine = self.affine.get_or_init(|| {
            let mut affine = vec![E::G1Affine::identity(); points.len()];
            E::G1::batch_normalize(points, &mut affine);
            affine
        });
        assert_eq!(affine.len(), points.len(), "the bases of other points");
        try_as_g1_affine_slice(affine).expect("E is Bls12")
    }

    /// Puts `points` on the device if they are not there and there can be room.
    /// [`Self::commit`] does it too: this is for a caller that times its
    /// commitments.
    pub(crate) fn keep(&self, points: &[E::G1]) -> Result<(), GpuFailure> {
        GpuMsmContext::new()?.keep_bases(self.affine(points), &self.slot)?;
        Ok(())
    }

    /// The commitment to `scalars` against the first of `points`, computed on
    /// the GPU, or the GPU's failure.
    pub(crate) fn commit(&self, points: &[E::G1], scalars: &[E::Fr]) -> Result<E::G1, GpuFailure> {
        let scalars = try_as_fq_slice(scalars).expect("E is Bls12");
        let point = GpuMsmContext::new()?.msm_over(scalars, self.affine(points), &self.slot)?;
        Ok(projective_to_curve::<E::G1Affine>(point))
    }
}
