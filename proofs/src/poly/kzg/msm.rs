use std::{any::TypeId, fmt::Debug};

use ff::Field;
use group::{Curve, Group};
use itertools::izip;
use midnight_curves::{
    msm::msm_best,
    pairing::{Engine, MillerLoopResult, MultiMillerLoop},
    CurveAffine, Fq, G1Projective,
};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

// GPU types via bridge module (single import point)
#[cfg(feature = "gpu")]
use crate::gpu_accel::{
    fail, is_g1_affine, projective_to_curve, should_use_gpu, try_as_fq_slice,
    try_as_g1_affine_slice, GpuFailure, GpuMsmContext, MsmHandle, PrecomputedBases,
};

#[cfg(feature = "gpu")]
/// An MSM context on the process's GPU, or why the GPU cannot be used. Cheap:
/// the backend decides once per process whether the GPU can be used.
pub(crate) fn try_get_msm_context() -> Result<GpuMsmContext, GpuFailure> {
    GpuMsmContext::new().map_err(GpuFailure::from)
}

use super::params::ParamsVerifierKZG;
use crate::{
    poly::{
        commitment::{Guard, PolynomialCommitmentScheme},
        kzg::KZGCommitmentScheme,
        CommitmentLabel, Error,
    },
    utils::{
        arithmetic::{CurveExt, MSM},
        helpers::ProcessedSerdeObject,
    },
};

/// A multi-scalar multiplication in the polynomial commitment scheme.
/// For every i, term (bases_i, scalars_i) may be have an optional
/// label_i for debugging or other purposes.
#[derive(Clone, Default, Debug)]
pub struct MSMKZG<E: Engine> {
    pub(crate) scalars: Vec<E::Fr>,
    pub(crate) bases: Vec<E::G1>,
    pub(crate) labels: Vec<CommitmentLabel>,
}

impl<E: Engine> MSMKZG<E> {
    /// Create an empty MSM instance
    pub fn init() -> Self {
        MSMKZG {
            scalars: vec![],
            bases: vec![],
            labels: vec![],
        }
    }

    /// Create an MSM from various MSMs
    pub fn from_many(msms: Vec<Self>) -> Self {
        let len = msms.iter().map(|m| m.scalars.len()).sum();

        let mut scalars = Vec::with_capacity(len);
        let mut bases = Vec::with_capacity(len);
        let mut labels = Vec::with_capacity(len);

        for mut msm in msms {
            scalars.append(&mut msm.scalars);
            bases.append(&mut msm.bases);
            labels.append(&mut msm.labels);
        }

        Self {
            scalars,
            bases,
            labels,
        }
    }

    /// Create a new MSM from a given base (with scalar of 1).
    pub fn from_base(base: &E::G1) -> Self {
        MSMKZG {
            scalars: vec![E::Fr::ONE],
            bases: vec![*base],
            labels: vec![CommitmentLabel::NoLabel],
        }
    }
}

impl<E: Engine + Debug> MSMKZG<E>
where
    E::G1Affine: CurveAffine<ScalarExt = E::Fr, CurveExt = E::G1>,
{
    /// Evaluates the MSM to a single point and replaces all terms with that
    /// single point (scalar = 1, label = `NoLabel`).
    ///
    /// This mirrors `AssignedMsm::collapse` in the circuits crate.
    ///
    /// # Panics (in debug mode)
    ///
    /// If any term carries a label other than `NoLabel` or `Advice`.
    //
    // We only allow `NoLabel` or `Advice` because these types of labels are
    // not relevant for the `verifier_gadget` in `midnight-circuits` (at least for
    // now). Other types of labels may carry information that we do not want to lose
    // when "collapsing".
    pub fn collapse(&mut self) {
        debug_assert!(
            self.labels
                .iter()
                .all(|l| matches!(l, CommitmentLabel::NoLabel | CommitmentLabel::Advice(_))),
            "collapse: all labels must be NoLabel or Advice, found: {:?}",
            self.labels,
        );
        let point = self.eval();
        self.scalars = vec![E::Fr::ONE];
        self.bases = vec![point];
        self.labels = vec![CommitmentLabel::NoLabel];
    }
}

impl<E: Engine + Debug> MSM<E::G1Affine> for MSMKZG<E>
where
    E::G1Affine: CurveAffine<ScalarExt = E::Fr, CurveExt = E::G1>,
{
    fn append_term(&mut self, scalar: E::Fr, point: E::G1, label: CommitmentLabel) {
        self.scalars.push(scalar);
        self.bases.push(point);
        self.labels.push(label);
    }

    fn add_msm(&mut self, other: &Self) {
        self.scalars.reserve(other.scalars().len());
        self.scalars.extend_from_slice(&other.scalars());

        self.bases.reserve(other.bases().len());
        self.bases.extend_from_slice(&other.bases());

        self.labels.reserve(other.labels().len());
        self.labels.extend_from_slice(&other.labels());
    }

    fn scale(&mut self, factor: E::Fr) {
        self.scalars.par_iter_mut().for_each(|s| {
            *s *= &factor;
        })
    }

    fn check(&self) -> bool {
        bool::from(self.eval().is_identity())
    }

    fn eval(&self) -> E::G1 {
        if self.scalars == vec![E::Fr::ONE] {
            self.bases[0]
        } else {
            msm_specific::<E::G1Affine>(&self.scalars, &self.bases)
        }
    }

    fn bases(&self) -> Vec<E::G1> {
        self.bases.clone()
    }

    fn scalars(&self) -> Vec<E::Fr> {
        self.scalars.clone()
    }

    fn labels(&self) -> Vec<CommitmentLabel> {
        self.labels.clone()
    }
}

#[cfg(feature = "gpu")]
/// The MSM of `coeffs` over bases already on the GPU, or the GPU's failure:
/// the primitive of the commitments' GPU path. The caller routed this MSM to
/// the GPU, so `C` is midnight's G1 (anything else is a bug of the caller and
/// panics).
pub fn try_msm_with_cached_bases<C: CurveAffine + 'static>(
    coeffs: &[C::Scalar],
    device_bases: &PrecomputedBases,
) -> Result<C::Curve, GpuFailure>
where
    C::Scalar: ff::PrimeField + 'static,
{
    assert!(is_g1_affine::<C>(), "a GPU MSM over another curve");
    let fq_coeffs = try_as_fq_slice(coeffs).expect("the scalars of midnight's G1");

    let ctx = try_get_msm_context()?;
    let handle = ctx.msm_with_device_bases_async(fq_coeffs, device_bases)?;
    Ok(projective_to_curve::<C>(handle.wait()?))
}

/// Wrapper over the MSM function to use the blstrs underlying function, with
/// optional GPU acceleration.
///
/// # GPU acceleration (`gpu` feature)
///
/// This is the MSM over bases given by the caller: the verification
/// accumulator (`MSMKZG::eval()`) and the commitments the routing sends to
/// the CPU. SRS commitments routed to the GPU (`commit()` /
/// `commit_lagrange()`) use the bases already uploaded
/// (`try_msm_with_cached_bases()`).
///
/// A BLS12-381 MSM at or above the GPU threshold (`should_use_gpu`) runs on
/// the GPU, over the bases converted to affine. It completes there or fails
/// the proof ([`fail`]): the CPU computes only what the routing sent to it.
pub fn msm_specific<C: CurveAffine>(coeffs: &[C::Scalar], bases: &[C::Curve]) -> C::Curve {
    #[cfg(feature = "trace-msm")]
    let start = std::time::Instant::now();
    #[cfg(feature = "trace-msm")]
    eprintln!(
        "[MSM] Starting multi-scalar multiplication with {} points",
        coeffs.len()
    );

    // We remove zeros (keep only non-zero coefficients)
    let (coeffs, bases): (Vec<C::Scalar>, Vec<C::Curve>) = coeffs
        .iter()
        .zip(bases)
        .filter(|(s, _)| !s.is_zero_vartime())
        .map(|(s, b)| (*s, *b))
        .unzip();

    if coeffs.is_empty() {
        return C::Curve::identity();
    }

    #[cfg(feature = "gpu")]
    {
        let size = coeffs.len();

        // Midnight's G1 only: its scalars are `Fq` (both views check the exact
        // type they reinterpret). Another curve has no GPU path and is not
        // routed; the routing is asked (`MIDNIGHT_DEVICE`, the size) only for
        // midnight's.
        let midnight_g1 = is_g1_affine::<C>().then(|| try_as_fq_slice(&coeffs)).flatten();
        if let Some(fq_coeffs) = midnight_g1.filter(|_| should_use_gpu(size)) {
            #[cfg(feature = "trace-msm")]
            eprintln!("   [MSM] Using GPU backend ({} points)", size);

            // The GPU MSM takes affine bases.
            let mut affine = vec![C::identity(); bases.len()];
            C::Curve::batch_normalize(&bases, &mut affine);
            let bases_affine = try_as_g1_affine_slice(&affine).expect("C is midnight's G1Affine");

            let res = try_get_msm_context()
                .and_then(|ctx| Ok(ctx.msm(fq_coeffs, bases_affine)?))
                .unwrap_or_else(|e| fail(e));

            #[cfg(feature = "trace-msm")]
            eprintln!("✓  [MSM] Completed in {:?}", start.elapsed());

            return projective_to_curve::<C>(res);
        }
    }

    let result = msm_cpu_nonzero::<C>(&coeffs, &bases); // cpu: routed

    #[cfg(feature = "trace-msm")]
    eprintln!("✓  [MSM] Completed in {:?}", start.elapsed());

    result
}

/// The CPU multi-scalar multiplication of [`msm_specific`], which never uses
/// the GPU: zero scalars dropped, then BLST's multi-exponentiation for
/// midnight's G1, `msm_best` otherwise and above 2^19 points. For the MSMs
/// the routing or a batch's plan gave to the CPU before they started.
#[cfg(feature = "gpu")]
pub(crate) fn msm_cpu<C: CurveAffine>(coeffs: &[C::Scalar], bases: &[C::Curve]) -> C::Curve {
    let (coeffs, bases): (Vec<C::Scalar>, Vec<C::Curve>) = coeffs
        .iter()
        .zip(bases)
        .filter(|(s, _)| !s.is_zero_vartime())
        .map(|(s, b)| (*s, *b))
        .unzip();
    if coeffs.is_empty() {
        return C::Curve::identity();
    }
    msm_cpu_nonzero::<C>(&coeffs, &bases) // cpu: definition
}

/// The CPU tail of [`msm_specific`], on scalars that are all non-zero.
#[allow(unsafe_code)]
fn msm_cpu_nonzero<C: CurveAffine>(coeffs: &[C::Scalar], bases: &[C::Curve]) -> C::Curve {
    // We empirically checked that for MSMs larger than 2**18, the blstrs
    // implementation regresses.
    if coeffs.len() <= (2 << 18) && TypeId::of::<C>() == TypeId::of::<midnight_curves::G1Affine>() {
        #[cfg(feature = "trace-msm")]
        eprintln!(
            "   [MSM] Using BLST multi_exp (size: {} points)",
            coeffs.len()
        );

        // Safe: we just checked type
        let coeffs = unsafe { &*(coeffs as *const _ as *const [Fq]) };
        let bases = unsafe { &*(bases as *const _ as *const [G1Projective]) };
        let res = G1Projective::multi_exp(bases, coeffs); // cpu: definition
        unsafe { std::mem::transmute_copy(&res) }
    } else {
        let mut affine_bases = vec![C::identity(); coeffs.len()];
        C::Curve::batch_normalize(bases, &mut affine_bases);
        msm_best(coeffs, &affine_bases) // cpu: definition
    }
}

/// Two channel MSM accumulator
#[derive(Debug, Clone)]
pub struct DualMSM<E: Engine> {
    pub(crate) left: MSMKZG<E>,
    pub(crate) right: MSMKZG<E>,
}

/// A [DualMSM] split into left and right vectors of `(Scalar, Point)` tuples
pub type SplitDualMSM<'a, E> = (
    Vec<(
        &'a CommitmentLabel,
        &'a <E as Engine>::Fr,
        &'a <E as Engine>::G1,
    )>,
    Vec<(
        &'a CommitmentLabel,
        &'a <E as Engine>::Fr,
        &'a <E as Engine>::G1,
    )>,
);

impl<E: MultiMillerLoop + Debug> Default for DualMSM<E>
where
    E::G1Affine: CurveAffine<ScalarExt = E::Fr, CurveExt = E::G1>,
{
    fn default() -> Self {
        Self::init()
    }
}

impl<E: MultiMillerLoop> Guard<E::Fr, KZGCommitmentScheme<E>> for DualMSM<E>
where
    E::G1: Default + CurveExt<ScalarExt = E::Fr> + ProcessedSerdeObject,
    E::G1Affine: Default + CurveAffine<ScalarExt = E::Fr, CurveExt = E::G1>,
{
    fn verify(
        self,
        params: &<KZGCommitmentScheme<E> as PolynomialCommitmentScheme<E::Fr>>::VerifierParameters,
    ) -> Result<(), Error> {
        // In forced GPU mode the accumulator's MSMs run on the GPU: a failure
        // there is this verification's error, not a rejected proof.
        #[cfg(feature = "gpu")]
        let accepted = crate::gpu_accel::catch(|| self.check(params)).map_err(Error::Gpu)?;
        #[cfg(not(feature = "gpu"))]
        let accepted = self.check(params);
        accepted.then_some(()).ok_or(Error::OpeningError)
    }
}

impl<E: MultiMillerLoop + Debug> DualMSM<E>
where
    E::G1Affine: CurveAffine<ScalarExt = E::Fr, CurveExt = E::G1>,
{
    /// Create an empty two channel MSM accumulator instance
    pub fn init() -> Self {
        Self {
            left: MSMKZG::init(),
            right: MSMKZG::init(),
        }
    }

    /// Create a new two channel MSM accumulator instance
    pub fn new(left: MSMKZG<E>, right: MSMKZG<E>) -> Self {
        Self { left, right }
    }

    /// Split the [DualMSM] into `left` and `right`
    pub fn split(&self) -> SplitDualMSM<'_, E> {
        let left = izip!(
            self.left.labels.iter(),
            self.left.scalars.iter(),
            self.left.bases.iter()
        )
        .collect();
        let right = izip!(
            self.right.labels.iter(),
            self.right.scalars.iter(),
            self.right.bases.iter(),
        )
        .collect();
        (left, right)
    }

    /// Scale all scalars in the MSM by some scaling factor
    pub fn scale(&mut self, e: E::Fr) {
        self.left.scale(e);
        self.right.scale(e);
    }

    /// Add another multiexp into this one
    pub fn add_msm(&mut self, other: Self) {
        self.left.add_msm(&other.left);
        self.right.add_msm(&other.right);
    }

    /// Performs final pairing check with given verifier params and two channel
    /// linear combination
    pub fn check(self, params: &ParamsVerifierKZG<E>) -> bool {
        let left = if self.left.scalars.len() == 1 && self.left.scalars[0] == E::Fr::ONE {
            self.left.bases[0]
        } else {
            self.left.eval()
        };

        let right = self.right.eval();

        let (term_1, term_2) = (
            (&left.into(), &params.s_g2_prepared),
            (&right.into(), &params.n_g2_prepared),
        );
        let terms = &[term_1, term_2];

        bool::from(E::multi_miller_loop(&terms[..]).final_exponentiation().is_identity())
    }
}

// =============================================================================
// Async MSM API
// =============================================================================

#[cfg(feature = "gpu")]
/// Launch an MSM using pre-uploaded GPU bases
///
/// Returns a handle that completes to the result when waited.
/// The backend completes the MSM before the launch returns (its final window
/// combination runs on the host), so the handle defers only the copy of the
/// result back: it does not overlap CPU work with the MSM.
///
/// # Arguments
/// * `coeffs` - Scalars for MSM computation
/// * `device_bases` - Pre-uploaded GPU bases (from
///   ParamsKZG::try_get_or_upload_gpu_bases)
///
/// # Returns
/// Handle that completes to C::Curve when waited
///
/// # Example
/// ```rust,ignore
/// // Launch the MSMs
/// let handles: Vec<_> = polynomials.iter()
///     .map(|poly| msm_with_cached_bases_async(&poly.values, &device_bases))
///     .collect::<Result<_, _>>()?;
///
/// // Wait for all commitments
/// let commitments: Vec<_> = handles.into_iter()
///     .map(|h| h.wait())
///     .collect::<Result<_, _>>()?;
/// ```
pub fn msm_with_cached_bases_async<C: CurveAffine + 'static>(
    coeffs: &[C::Scalar],
    device_bases: &PrecomputedBases,
) -> Result<MsmHandle, GpuFailure>
where
    C::Scalar: ff::PrimeField + 'static,
{
    #[cfg(feature = "trace-msm")]
    eprintln!(
        "[MSM-ASYNC] Launching async MSM with {} points",
        coeffs.len()
    );

    // The caller routed this MSM to the GPU, so its scalars are midnight's.
    let fq_coeffs = try_as_fq_slice(coeffs).expect("the scalars of midnight's G1");

    let ctx = try_get_msm_context()?;
    Ok(ctx.msm_with_device_bases_async(fq_coeffs, device_bases)?)
}
