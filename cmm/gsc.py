"""
gsc.py

Gaussian soft-core (GSC) bump term for CMM's alchemical Pauli decoupling,
following Li, Y.; Nam, K. "Repulsive Soft-Core Potentials for Efficient
Alchemical Free Energy Calculations." J. Chem. Theory Comput. 2020, 16,
4776-4789, adapted for a single-topology/parameter-interpolation (PI)
architecture per that paper's own recommendation (Section IV.E): only the
amplitude parameter (alpha) is lambda-dependent; the width/shape parameters
(beta, r_min, X) are held fixed.



The GSC bump is a separate, ADDITIVE, bounded energy term layered on top of
the existing energy. It restores enough protection at intermediate lambda 
that a finite MD timestep cannot punch through the combined (weakened-real + bump) wall.
"""

import torch


def computeGSCBumpFromPairs(
    dists_p: torch.Tensor,
    alpha_i_p: torch.Tensor,
    alpha_j_p: torch.Tensor,
    beta: float,
    r_min: float,
    X: int,
    switching_values: torch.Tensor,
) -> torch.Tensor:
    """
    Per-pair GSC bump energy: alpha_ij * exp(-beta * (r/r_min)^X), where
    alpha_ij = alpha_i + alpha_j 
    Parameters
    ----------
    dists_p : torch.Tensor, shape (n_pairs,)
        Pairwise distances (same units as r_min -- CMM internal atomic
        units, Bohr, if r_min is supplied in Bohr).
    alpha_i_p, alpha_j_p : torch.Tensor, shape (n_pairs,)
        Per-pair atomic alpha values gathered for each side of the pair
        (i.e. alpha_atomic[pairs_i], alpha_atomic[pairs_j]). Zero for every
        atom except the alchemical ion.
    beta : float
        Fixed (lambda-independent) width/decay parameter.
    r_min : float
        Fixed (lambda-independent) characteristic length scale.
    X : int
        Exponent on (r/r_min); Li & Nam report X=4 as their best-performing
        choice, X=2 as the other option they tested.
    switching_values : torch.Tensor, shape (n_pairs,)
        Same short-range switching function already computed for Pauli
        (switch_sr in system.py), applied identically here for consistency
        with the rest of the short-range energy terms.

    Returns
    -------
    torch.Tensor, shape (n_pairs,)
        Per-pair bump energies (already switched). Sum this to get the
        total GSC contribution, exactly like ene_pauli = torch.sum(pauli_pairwise).
    """
    alpha_ij = alpha_i_p + alpha_j_p
    ratio = dists_p / r_min
    bump = alpha_ij * torch.exp(-beta * ratio.pow(X))
    return bump * switching_values


def gsc_alpha_schedule(vdw_lambda: float, alpha_max: float) -> float:
    """
    Simple linear schedule
    """
    return alpha_max * (1.0 - vdw_lambda)