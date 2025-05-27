#!/usr/bin/env python3
"""
init_foil_attitudes.py

Generate initial attitude angles and rotational speeds for foil simulation.

This script provides a function to generate:
- V: speed [m/s] ~ Uniform[25, 35]
- theta_s0: initial pitch angle [rad] ~ Normal(mean=π/2, variance=π²/300)
- psi_s0: initial yaw angle [rad] ~ Normal(mean=π/2, variance=π²/500)
- omega_theta_s: pitch rotation rate [rad/s] ~ Uniform[−16π, 16π]
- omega_psi_s: yaw rotation rate [rad/s] ~ Uniform[−16π, 16π]

Function Inputs:
1. direction: initial velocity direction in ENU coordinates (default north: (0, 1, 0))
2. count: number of foil instances (default 10)
"""

import numpy as np

def generate_foil_initial_conditions(direction=(0, 1, 0), count=10):
    """
    Generate initial attitude and rotational speeds for foil simulation.

    Parameters
    ----------
    direction : tuple of float
        Initial velocity direction in ENU coordinate system. Default (0,1,0) is north.
    count : int
        Number of foil instances.

    Returns
    -------
    dict
        {
            'direction': np.ndarray of shape (3,),
            'V': np.ndarray of shape (count,),
            'theta_s0': np.ndarray of shape (count,),
            'psi_s0': np.ndarray of shape (count,),
            'omega_theta_s': np.ndarray of shape (count,),
            'omega_psi_s': np.ndarray of shape (count,)
        }
    """
    # Normalize direction vector
    direction = np.array(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("Direction vector must be non-zero")
    direction = direction / norm

    # Generate random variables
    V = np.random.uniform(25, 35, size=count)
    theta_s0 = np.random.normal(loc=np.pi/2,
                                scale=np.pi / np.sqrt(300),
                                size=count)
    psi_s0 = np.random.normal(loc=np.pi/2,
                              scale=np.pi / np.sqrt(500),
                              size=count)
    omega_theta_s = np.random.uniform(-16 * np.pi,
                                      16 * np.pi,
                                      size=count)
    omega_psi_s = np.random.uniform(-16 * np.pi,
                                    16 * np.pi,
                                    size=count)

    return {
        'direction': direction,
        'V': V,
        'theta_s0': theta_s0,
        'psi_s0': psi_s0,
        'omega_theta_s': omega_theta_s,
        'omega_psi_s': omega_psi_s
    }

def compute_fullburn_attitude(theta_s0, psi_s0,
                              omega_theta_s, omega_psi_s,
                              t):
    """
    Compute foil attitude angles during the full–burn phase,
    according to formula (15) in the reference paper.

    Parameters
    ----------
    theta_s0 : float or array_like
        Initial pitch angle θs(0) [rad].
    psi_s0 : float or array_like
        Initial yaw   angle ψs(0) [rad].
    omega_theta_s : float or array_like
        Pitch rotation rate ωθs [rad/s].
    omega_psi_s : float or array_like
        Yaw   rotation rate ωψs [rad/s].
    t : float or array_like
        Elapsed time t [s].

    Returns
    -------
    theta_s : float or np.ndarray
        Updated pitch angle θs(t) = θs0 + ωθs · t [rad].
    psi_s : float or np.ndarray
        Updated yaw   angle ψs(t) = ψs0 + ωψs · t [rad].
    """
    # Convert inputs to numpy arrays for vectorized operations
    theta_s0 = np.array(theta_s0, dtype=float)
    psi_s0   = np.array(psi_s0,   dtype=float)
    omega_theta_s = np.array(omega_theta_s, dtype=float)
    omega_psi_s   = np.array(omega_psi_s,   dtype=float)
    t = np.array(t, dtype=float)

    # Compute updated attitudes
    theta_s = theta_s0 + omega_theta_s * t
    psi_s   = psi_s0   + omega_psi_s   * t

    return theta_s, psi_s

import numpy as np

def compute_alpha_gamma(theta, psi, theta_s, psi_s, eps=1e-8):
    """
    Compute angle of attack (alpha) and roll angle (gamma) for foil simulation,
    based on formulas (10)–(13).

    Parameters
    ----------
    theta : array_like
        Flight‐path angle θ(t) [rad].
    psi : array_like
        Heading angle ψ(t) [rad].
    theta_s : array_like
        Surface pitch angle θ_s(t) [rad].
    psi_s : array_like
        Surface yaw   angle ψ_s(t) [rad].
    eps : float, optional
        Small value to avoid division by zero (default 1e-8).

    Returns
    -------
    alpha : ndarray
        Angle of attack α = arccos(n_v · n_s) − π/2 [rad].
    gamma : ndarray
        Roll angle γ computed from cross products [rad].
    """
    # ensure numpy arrays
    theta   = np.array(theta,   dtype=float)
    psi     = np.array(psi,     dtype=float)
    theta_s = np.array(theta_s, dtype=float)
    psi_s   = np.array(psi_s,   dtype=float)

    # velocity unit vector n_v in ENU
    nv = np.stack([
        np.cos(theta) * np.cos(psi),
        np.sin(theta),
        -np.cos(theta) * np.sin(psi)
    ], axis=-1)

    # surface normal unit vector n_s
    ns = np.stack([
        np.cos(theta_s) * np.cos(psi_s),
        np.sin(theta_s),
        -np.cos(theta_s) * np.sin(psi_s)
    ], axis=-1)

    # compute angle of attack α
    dot = np.sum(nv * ns, axis=-1)
    alpha = np.arccos(np.clip(dot, -1.0, 1.0)) - np.pi/2

    # sky‐up direction in ENU
    ny = np.array([0.0, 1.0, 0.0])

    # cross products
    c1 = np.cross(nv, ns)   # n_v × n_s
    c2 = np.cross(nv, ny)   # n_v × n_y

    # compute roll angle γ
    num   = np.sum(c1 * c2, axis=-1)
    norm1 = np.linalg.norm(c1, axis=-1)
    norm2 = np.linalg.norm(c2, axis=-1)
    gamma = np.arccos(np.clip(num / (norm1 * norm2 + eps), -1.0, 1.0))

    return alpha, gamma
