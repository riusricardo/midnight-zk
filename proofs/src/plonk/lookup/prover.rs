#[cfg(not(feature = "deterministic-lookups"))]
use std::collections::HashMap;
use std::{hash::Hash, iter};

use ff::{FromUniformBytes, PrimeField, WithSmallOrderMulGroup};
use group::ff::BatchInvert;
use rand_core::{CryptoRng, RngCore};

use super::{
    super::{circuit::Expression, Error, ProvingKey},
    Argument,
};
use crate::{
    plonk::evaluation::evaluate,
    poly::{
        commitment::PolynomialCommitmentScheme, Coeff, EvaluationDomain, LagrangeCoeff, Polynomial,
        ProverQuery, Rotation,
    },
    transcript::{Hashable, Transcript},
    utils::arithmetic::{eval_polynomial, parallelize},
};

#[cfg_attr(feature = "bench-internal", derive(Clone))]
#[derive(Debug)]
pub(crate) struct Permuted<F: PrimeField> {
    compressed_input_expression: Polynomial<F, LagrangeCoeff>,
    permuted_input_expression: Polynomial<F, LagrangeCoeff>,
    permuted_input_poly: Polynomial<F, Coeff>,
    compressed_table_expression: Polynomial<F, LagrangeCoeff>,
    permuted_table_expression: Polynomial<F, LagrangeCoeff>,
    permuted_table_poly: Polynomial<F, Coeff>,
}

#[cfg_attr(feature = "bench-internal", derive(Clone))]
#[derive(Debug)]
pub(crate) struct Committed<F: PrimeField> {
    pub(crate) permuted_input_poly: Polynomial<F, Coeff>,
    pub(crate) permuted_table_poly: Polynomial<F, Coeff>,
    pub(crate) product_poly: Polynomial<F, Coeff>,
}

/// Intermediate state after computing the product polynomial but before
/// commitment. This enables batch committing multiple lookup products together.
#[cfg_attr(feature = "bench-internal", derive(Clone))]
#[derive(Debug)]
pub(crate) struct ProductComputed<F: PrimeField> {
    pub(crate) permuted_input_poly: Polynomial<F, Coeff>,
    pub(crate) permuted_table_poly: Polynomial<F, Coeff>,
    /// Product polynomial in Lagrange form (ready for commitment)
    pub(crate) product_poly_lagrange: Polynomial<F, LagrangeCoeff>,
}

pub(crate) struct Evaluated<F: PrimeField> {
    constructed: Committed<F>,
}

impl<F: WithSmallOrderMulGroup<3> + Ord + Hash> Argument<F> {
    /// Given a Lookup with input expressions [A_0, A_1, ..., A_{m-1}] and table
    /// expressions [S_0, S_1, ..., S_{m-1}], this method
    /// - constructs A_compressed = \theta^{m-1} A_0 + theta^{m-2} A_1 + ... +
    ///   \theta A_{m-2} + A_{m-1} and S_compressed = \theta^{m-1} S_0 +
    ///   theta^{m-2} S_1 + ... + \theta S_{m-2} + S_{m-1},
    /// - permutes A_compressed and S_compressed using permute_expression_pair()
    ///   helper, obtaining A' and S', and
    /// - constructs `Permuted<C>` struct using permuted_input_value = A', and
    ///   permuted_table_expression = S'.
    ///
    /// The `Permuted<C>` struct is used to update the Lookup, and is then
    /// returned.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(feature = "gpu", allow(dead_code))]
    pub(crate) fn commit_permuted<
        'a,
        'params: 'a,
        CS: PolynomialCommitmentScheme<F>,
        T: Transcript,
    >(
        &self,
        pk: &ProvingKey<F, CS>,
        params: &'params CS::Parameters,
        domain: &EvaluationDomain<F>,
        theta: F,
        advice_values: &'a [Polynomial<F, LagrangeCoeff>],
        fixed_values: &'a [Polynomial<F, LagrangeCoeff>],
        instance_values: &'a [Polynomial<F, LagrangeCoeff>],
        challenges: &'a [F],
        rng: &mut impl RngCore,
        transcript: &mut T,
    ) -> Result<Permuted<F>, Error>
    where
        F: FromUniformBytes<64>,
        CS::Commitment: Hashable<T::Hash>,
    {
        let permuted = self.permute(
            pk,
            domain,
            theta,
            advice_values,
            fixed_values,
            instance_values,
            challenges,
            rng,
        )?;
        let [input, table] = permuted.permuted_values();
        let permuted_input_commitment = CS::commit_lagrange(params, input);
        let permuted_table_commitment = CS::commit_lagrange(params, table);
        crate::plonk::phase_trace::mark("lookup_commit");
        permuted.write_commitments(
            permuted_input_commitment,
            permuted_table_commitment,
            transcript,
        )
    }

    /// [`Self::commit_permuted`] up to the commitments: the compressed and
    /// permuted input and table columns (Lagrange and coefficient form), so
    /// that several lookups' columns can be committed in one batch before
    /// [`Permuted::write_commitments`] hashes them in order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn permute<'a, CS: PolynomialCommitmentScheme<F>>(
        &self,
        pk: &ProvingKey<F, CS>,
        domain: &EvaluationDomain<F>,
        theta: F,
        advice_values: &'a [Polynomial<F, LagrangeCoeff>],
        fixed_values: &'a [Polynomial<F, LagrangeCoeff>],
        instance_values: &'a [Polynomial<F, LagrangeCoeff>],
        challenges: &'a [F],
        rng: &mut impl RngCore,
    ) -> Result<Permuted<F>, Error>
    where
        F: FromUniformBytes<64>,
    {
        // Closure to get values of expressions and compress them
        let compress_expressions = |expressions: &[Expression<F>]| {
            let compressed_expression = expressions
                .iter()
                .map(|expression| {
                    pk.vk.domain.lagrange_from_vec(evaluate(
                        expression,
                        domain.n as usize,
                        1,
                        fixed_values,
                        advice_values,
                        instance_values,
                        challenges,
                    ))
                })
                .fold(domain.empty_lagrange(), |acc, expression| {
                    acc * theta + &expression
                });
            compressed_expression
        };

        // Get values of input expressions involved in the lookup and compress them
        let compressed_input_expression = compress_expressions(&self.input_expressions);

        // Get values of table expressions involved in the lookup and compress them
        let compressed_table_expression = compress_expressions(&self.table_expressions);
        crate::plonk::phase_trace::mark("lookup_compress");

        // Permute compressed (InputExpression, TableExpression) pair
        let (permuted_input_expression, permuted_table_expression) = permute_expression_pair(
            pk,
            domain,
            rng,
            &compressed_input_expression,
            &compressed_table_expression,
        )?;
        crate::plonk::phase_trace::mark("lookup_sort");

        // The permuted columns in coefficient form.
        let permuted_input_poly = pk.vk.domain.lagrange_to_coeff(permuted_input_expression.clone());
        let permuted_table_poly = pk.vk.domain.lagrange_to_coeff(permuted_table_expression.clone());

        Ok(Permuted {
            compressed_input_expression,
            permuted_input_expression,
            permuted_input_poly,
            compressed_table_expression,
            permuted_table_expression,
            permuted_table_poly,
        })
    }
}

impl<F: PrimeField> Permuted<F> {
    /// The permuted input and table columns in Lagrange form: what
    /// [`Argument::commit_permuted`] commits to.
    pub(crate) fn permuted_values(&self) -> [&Polynomial<F, LagrangeCoeff>; 2] {
        [
            &self.permuted_input_expression,
            &self.permuted_table_expression,
        ]
    }

    /// Hashes the commitments to the permuted input and table columns, in
    /// that order, as [`Argument::commit_permuted`] does.
    pub(crate) fn write_commitments<C: Hashable<T::Hash>, T: Transcript>(
        self,
        permuted_input_commitment: C,
        permuted_table_commitment: C,
        transcript: &mut T,
    ) -> Result<Self, Error> {
        // Hash permuted input commitment
        transcript.write(&permuted_input_commitment)?;

        // Hash permuted table commitment
        transcript.write(&permuted_table_commitment)?;

        Ok(self)
    }
}

impl<F: WithSmallOrderMulGroup<3>> Permuted<F> {
    /// Given a Lookup with input expressions, table expressions, and the
    /// permuted input expression and permuted table expression, this method
    /// constructs the grand product polynomial over the lookup. The grand
    /// product polynomial is used to populate the `Product<C>` struct. The
    /// `Product<C>` struct is added to the Lookup and finally returned by the
    /// method.
    ///
    /// The product polynomial is returned in Lagrange form without being
    /// committed, which enables batch committing multiple lookup products
    /// together. Call [`ProductComputed::finalize`] with its commitment to
    /// complete the process.
    pub(crate) fn compute_product<CS: PolynomialCommitmentScheme<F>>(
        self,
        pk: &ProvingKey<F, CS>,
        beta: F,
        gamma: F,
        rng: &mut (impl RngCore + CryptoRng),
    ) -> ProductComputed<F>
    where
        F: WithSmallOrderMulGroup<3> + FromUniformBytes<64>,
    {
        let blinding_factors = pk.vk.cs.blinding_factors();
        // Goal is to compute the products of fractions
        //
        // Numerator: (\theta^{m-1} a_0(\omega^i) + \theta^{m-2} a_1(\omega^i) + ... +
        // \theta a_{m-2}(\omega^i) + a_{m-1}(\omega^i) + \beta)
        //            * (\theta^{m-1} s_0(\omega^i) + \theta^{m-2} s_1(\omega^i) + ... +
        //              \theta s_{m-2}(\omega^i) + s_{m-1}(\omega^i) + \gamma)
        // Denominator: (a'(\omega^i) + \beta) (s'(\omega^i) + \gamma)
        //
        // where a_j(X) is the jth input expression in this lookup,
        // where a'(X) is the compression of the permuted input expressions,
        // s_j(X) is the jth table expression in this lookup,
        // s'(X) is the compression of the permuted table expressions,
        // and i is the ith row of the expression.
        let mut lookup_product = vec![F::ZERO; pk.vk.n() as usize];
        // Denominator uses the permuted input expression and permuted table expression
        parallelize(&mut lookup_product, |lookup_product, start| {
            for ((lookup_product, permuted_input_value), permuted_table_value) in lookup_product
                .iter_mut()
                .zip(self.permuted_input_expression[start..].iter())
                .zip(self.permuted_table_expression[start..].iter())
            {
                *lookup_product = (beta + permuted_input_value) * &(gamma + permuted_table_value);
            }
        });

        // Batch invert to obtain the denominators for the lookup product
        // polynomials
        lookup_product.iter_mut().batch_invert();

        // Finish the computation of the entire fraction by computing the numerators
        // (\theta^{m-1} a_0(\omega^i) + \theta^{m-2} a_1(\omega^i) + ... + \theta
        // a_{m-2}(\omega^i) + a_{m-1}(\omega^i) + \beta)
        // * (\theta^{m-1} s_0(\omega^i) + \theta^{m-2} s_1(\omega^i) + ... + \theta
        //   s_{m-2}(\omega^i) + s_{m-1}(\omega^i) + \gamma)
        parallelize(&mut lookup_product, |product, start| {
            for (i, product) in product.iter_mut().enumerate() {
                let i = i + start;

                *product *= &(self.compressed_input_expression[i] + &beta);
                *product *= &(self.compressed_table_expression[i] + &gamma);
            }
        });

        // The product vector is a vector of products of fractions of the form
        //
        // Numerator: (\theta^{m-1} a_0(\omega^i) + \theta^{m-2} a_1(\omega^i) + ... +
        // \theta a_{m-2}(\omega^i) + a_{m-1}(\omega^i) + \beta)
        //            * (\theta^{m-1} s_0(\omega^i) + \theta^{m-2} s_1(\omega^i) + ... +
        //              \theta s_{m-2}(\omega^i) + s_{m-1}(\omega^i) + \gamma)
        // Denominator: (a'(\omega^i) + \beta) (s'(\omega^i) + \gamma)
        //
        // where there are m input expressions and m table expressions,
        // a_j(\omega^i) is the jth input expression in this lookup,
        // a'j(\omega^i) is the permuted input expression,
        // s_j(\omega^i) is the jth table expression in this lookup,
        // s'(\omega^i) is the permuted table expression,
        // and i is the ith row of the expression.

        // Compute the evaluations of the lookup product polynomial
        // over our domain, starting with z[0] = 1
        let z = iter::once(F::ONE)
            .chain(lookup_product)
            .scan(F::ONE, |state, cur| {
                *state *= &cur;
                Some(*state)
            })
            // Take all rows including the "last" row which should
            // be a boolean (and ideally 1, else soundness is broken)
            .take(pk.vk.n() as usize - blinding_factors)
            // Chain random blinding factors.
            .chain((0..blinding_factors).map(|_| F::random(&mut *rng)))
            .collect::<Vec<_>>();
        assert_eq!(z.len(), pk.vk.n() as usize);
        let z = pk.vk.domain.lagrange_from_vec(z);

        #[cfg(debug_assertions)]
        // This test works only with intermediate representations in this method.
        // It can be used for debugging purposes.
        {
            // While in Lagrange representation, check that product is correctly constructed
            let u = (pk.vk.n() as usize) - (blinding_factors + 1);

            // l_0(X) * (1 - z(X)) = 0
            assert_eq!(z[0], F::ONE);

            // z(\omega X) (a'(X) + \beta) (s'(X) + \gamma)
            // - z(X) (\theta^{m-1} a_0(X) + ... + a_{m-1}(X) + \beta) (\theta^{m-1} s_0(X)
            //   + ... + s_{m-1}(X) + \gamma)
            for i in 0..u {
                let mut left = z[i + 1];
                let permuted_input_value = &self.permuted_input_expression[i];

                let permuted_table_value = &self.permuted_table_expression[i];

                left *= &(beta + permuted_input_value);
                left *= &(gamma + permuted_table_value);

                let mut right = z[i];
                let mut input_term = self.compressed_input_expression[i];
                let mut table_term = self.compressed_table_expression[i];

                input_term += &(beta);
                table_term += &(gamma);
                right *= &(input_term * &table_term);

                assert_eq!(left, right);
            }

            // l_last(X) * (z(X)^2 - z(X)) = 0
            // Assertion will fail only when soundness is broken, in which
            // case this z[u] value will be zero. (bad!)
            assert_eq!(z[u], F::ONE);
        }

        ProductComputed {
            permuted_input_poly: self.permuted_input_poly,
            permuted_table_poly: self.permuted_table_poly,
            product_poly_lagrange: z,
        }
    }

    /// Upstream-compatible single-lookup commit: [`Self::compute_product`],
    /// `CS::commit_lagrange`, then [`ProductComputed::finalize`]. Kept for
    /// the benchmark prover (`plonk/bench/prover.rs`), which commits each
    /// lookup on its own.
    #[cfg(feature = "bench-internal")]
    pub(crate) fn commit_product<CS: PolynomialCommitmentScheme<F>, T: Transcript>(
        self,
        pk: &ProvingKey<F, CS>,
        params: &CS::Parameters,
        beta: F,
        gamma: F,
        rng: &mut (impl RngCore + CryptoRng),
        transcript: &mut T,
    ) -> Result<Committed<F>, Error>
    where
        F: WithSmallOrderMulGroup<3> + FromUniformBytes<64>,
        CS::Commitment: Hashable<T::Hash>,
    {
        let product = self.compute_product(pk, beta, gamma, rng);
        let product_commitment = CS::commit_lagrange(params, &product.product_poly_lagrange);
        product.finalize::<CS, T>(pk, product_commitment, transcript)
    }
}

impl<F: PrimeField> ProductComputed<F> {
    /// Finalize the lookup product with a pre-computed commitment.
    /// This is used when batch committing multiple lookups.
    pub(crate) fn finalize<CS: PolynomialCommitmentScheme<F>, T: Transcript>(
        self,
        pk: &ProvingKey<F, CS>,
        product_commitment: CS::Commitment,
        transcript: &mut T,
    ) -> Result<Committed<F>, Error>
    where
        F: WithSmallOrderMulGroup<3>,
        CS::Commitment: Hashable<T::Hash>,
    {
        let z = pk.vk.domain.lagrange_to_coeff(self.product_poly_lagrange);

        // Hash product commitment
        transcript.write(&product_commitment)?;

        Ok(Committed::<F> {
            permuted_input_poly: self.permuted_input_poly,
            permuted_table_poly: self.permuted_table_poly,
            product_poly: z,
        })
    }
}

impl<F: WithSmallOrderMulGroup<3>> Committed<F> {
    pub(crate) fn evaluate<T: Transcript, CS: PolynomialCommitmentScheme<F>>(
        self,
        pk: &ProvingKey<F, CS>,
        x: F,
        transcript: &mut T,
    ) -> Result<Evaluated<F>, Error>
    where
        F: Hashable<T::Hash>,
    {
        let domain = &pk.vk.domain;
        let x_inv = domain.rotate_omega(x, Rotation::prev());
        let x_next = domain.rotate_omega(x, Rotation::next());

        let product_eval = eval_polynomial(&self.product_poly, x);
        let product_next_eval = eval_polynomial(&self.product_poly, x_next);
        let permuted_input_eval = eval_polynomial(&self.permuted_input_poly, x);
        let permuted_input_inv_eval = eval_polynomial(&self.permuted_input_poly, x_inv);
        let permuted_table_eval = eval_polynomial(&self.permuted_table_poly, x);

        // Hash each advice evaluation
        for eval in iter::empty()
            .chain(Some(product_eval))
            .chain(Some(product_next_eval))
            .chain(Some(permuted_input_eval))
            .chain(Some(permuted_input_inv_eval))
            .chain(Some(permuted_table_eval))
        {
            transcript.write(&eval)?;
        }

        Ok(Evaluated { constructed: self })
    }
}

impl<F: WithSmallOrderMulGroup<3>> Evaluated<F> {
    pub(crate) fn open<'a, CS: PolynomialCommitmentScheme<F>>(
        &'a self,
        pk: &'a ProvingKey<F, CS>,
        x: F,
    ) -> impl Iterator<Item = ProverQuery<'a, F>> + Clone {
        let x_inv = pk.vk.domain.rotate_omega(x, Rotation::prev());
        let x_next = pk.vk.domain.rotate_omega(x, Rotation::next());

        iter::empty()
            // Open lookup product commitments at x
            .chain(Some(ProverQuery {
                point: x,
                poly: &self.constructed.product_poly,
            }))
            // Open lookup input commitments at x
            .chain(Some(ProverQuery {
                point: x,
                poly: &self.constructed.permuted_input_poly,
            }))
            // Open lookup table commitments at x
            .chain(Some(ProverQuery {
                point: x,
                poly: &self.constructed.permuted_table_poly,
            }))
            // Open lookup input commitments at x_inv
            .chain(Some(ProverQuery {
                point: x_inv,
                poly: &self.constructed.permuted_input_poly,
            }))
            // Open lookup product commitments at x_next
            .chain(Some(ProverQuery {
                point: x_next,
                poly: &self.constructed.product_poly,
            }))
    }
}

type ExpressionPair<F> = (Polynomial<F, LagrangeCoeff>, Polynomial<F, LagrangeCoeff>);

/// Sorts lookup values in their `Ord` order, exactly as `values.sort()` does.
///
/// The `Ord` of midnight's BLS12-381 scalar field compares the canonical
/// big-endian encodings, so every comparison converts both operands out of
/// Montgomery form. For that field the encoding of each value is computed once
/// and the (encoding, value) pairs are sorted in parallel by encoding, with the
/// same byte comparison `Ord` performs. Equal values are identical, so the
/// result is the same sequence `sort` produces (stable or not). Other fields
/// keep `sort`.
fn sort_lookup_values<F: Ord + Send + Sync + 'static>(values: &mut Vec<F>) {
    use std::any::Any;

    use midnight_curves::Fq;
    use rayon::prelude::*;

    let Some(values) = (values as &mut dyn Any).downcast_mut::<Vec<Fq>>() else {
        values.sort();
        return;
    };
    let mut keyed: Vec<([u8; 32], Fq)> = values.par_iter().map(|v| (v.to_bytes_be(), *v)).collect();
    keyed.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
    values
        .par_iter_mut()
        .zip(keyed.into_par_iter())
        .for_each(|(dst, (_, v))| *dst = v);
}

/// Given a vector of input values A and a vector of table values S,
/// this method permutes A and S to produce A' and S', such that:
/// - like values in A' are vertically adjacent to each other; and
/// - the first row in a sequence of like values in A' is the row that has the
///   corresponding value in S'.
///
/// This method returns (A', S') if no errors are encountered.
fn permute_expression_pair<F, CS: PolynomialCommitmentScheme<F>>(
    pk: &ProvingKey<F, CS>,
    domain: &EvaluationDomain<F>,
    rng: &mut impl RngCore,
    input_expression: &Polynomial<F, LagrangeCoeff>,
    table_expression: &Polynomial<F, LagrangeCoeff>,
) -> Result<ExpressionPair<F>, Error>
where
    F: WithSmallOrderMulGroup<3> + Hash + Ord + FromUniformBytes<64>,
{
    let blinding_factors = pk.vk.cs.blinding_factors();
    let usable_rows = pk.vk.n() as usize - (blinding_factors + 1);

    let mut permuted_input_expression: Vec<F> = input_expression.to_vec();
    permuted_input_expression.truncate(usable_rows);

    // Sort input lookup expression values
    sort_lookup_values(&mut permuted_input_expression);

    // A map of each unique element in the table expression and its count. Its
    // iteration order decides which leftover values fill the repeated input rows;
    // any order yields a valid proof. HashMap order is random per process, so
    // `deterministic-lookups` iterates in value order to make proof bytes
    // reproducible for a seeded rng.
    #[cfg(not(feature = "deterministic-lookups"))]
    let mut leftover_table_map = HashMap::<F, u32>::with_capacity(table_expression.len());
    #[cfg(feature = "deterministic-lookups")]
    let mut leftover_table_map = std::collections::BTreeMap::<F, u32>::new();
    table_expression.iter().take(usable_rows).for_each(|coeff| {
        *leftover_table_map.entry(*coeff).or_insert(0) += 1;
    });
    let mut permuted_table_coeffs = vec![F::ZERO; usable_rows];

    let mut repeated_input_rows = permuted_input_expression
        .iter()
        .zip(permuted_table_coeffs.iter_mut())
        .enumerate()
        .filter_map(|(row, (input_value, table_value))| {
            // If this is the first occurrence of `input_value` in the input expression
            if row == 0 || *input_value != permuted_input_expression[row - 1] {
                *table_value = *input_value;
                // Remove one instance of input_value from leftover_table_map
                if let Some(count) = leftover_table_map.get_mut(input_value) {
                    assert!(*count > 0);
                    *count -= 1;
                    None
                } else {
                    // Return error if input_value not found
                    Some(Err(Error::ConstraintSystemFailure))
                }
            // If input value is repeated
            } else {
                Some(Ok(row))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Populate permuted table at unfilled rows with leftover table elements
    for (coeff, count) in leftover_table_map.iter() {
        for _ in 0..*count {
            permuted_table_coeffs[repeated_input_rows.pop().unwrap()] = *coeff;
        }
    }
    assert!(repeated_input_rows.is_empty());

    permuted_input_expression.extend((0..(blinding_factors + 1)).map(|_| F::random(&mut *rng)));
    permuted_table_coeffs.extend((0..(blinding_factors + 1)).map(|_| F::random(&mut *rng)));
    assert_eq!(permuted_input_expression.len(), pk.vk.n() as usize);
    assert_eq!(permuted_table_coeffs.len(), pk.vk.n() as usize);

    #[cfg(debug_assertions)]
    {
        let mut last = None;
        for (a, b) in permuted_input_expression
            .iter()
            .zip(permuted_table_coeffs.iter())
            .take(usable_rows)
        {
            if *a != *b {
                assert_eq!(*a, last.unwrap());
            }
            last = Some(*a);
        }
    }

    Ok((
        domain.lagrange_from_vec(permuted_input_expression),
        domain.lagrange_from_vec(permuted_table_coeffs),
    ))
}

#[cfg(test)]
mod sort_tests {
    use ff::Field;
    use midnight_curves::Fq;
    use rand_core::{OsRng, RngCore};

    use super::sort_lookup_values;

    /// The keyed parallel sort yields exactly the sequence `sort` yields:
    /// values drawn from a small pool (many duplicates, as in lookup
    /// inputs), small integers, and values next to the modulus, in random
    /// order.
    #[test]
    fn keyed_sort_matches_ord_sort() {
        let pool: Vec<Fq> = (0..257).map(|_| Fq::random(OsRng)).collect();
        for n in [0usize, 1, 2, 3, 1000, 1 << 15] {
            let values: Vec<Fq> = (0..n)
                .map(|i| match i % 4 {
                    0 => pool[(OsRng.next_u32() as usize) % pool.len()],
                    1 => Fq::from(OsRng.next_u64() % 64),
                    2 => -Fq::from(OsRng.next_u64() % 64),
                    _ => Fq::random(OsRng),
                })
                .collect();
            let mut expected = values.clone();
            expected.sort();
            let mut got = values;
            sort_lookup_values(&mut got);
            assert_eq!(got, expected, "n = {n}");
        }
    }
}
