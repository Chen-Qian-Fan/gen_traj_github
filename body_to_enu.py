#!/usr/bin/env python3
"""
body_to_enu.py

Convert a velocity vector from the aircraft body frame (right, forward, up)
to the local East-North-Up (ENU) frame given roll, pitch, and yaw angles.
"""

import numpy as np
import argparse


def body_to_enu(v_body, roll, pitch, yaw, degrees=True):
    """
    Transform velocity vector from body frame to ENU frame.

    Parameters
    ----------
    v_body : array-like of float
        Velocity vector [vx, vy, vz] in body frame:
        vx: rightward (x)
        vy: forward (y)
        vz: upward (z)
    roll : float
        Roll angle φ (right wing down positive)
    pitch : float
        Pitch angle θ (nose up positive)
    yaw : float
        Yaw angle ψ (clockwise from North)
    degrees : bool, optional
        If True, input angles are in degrees. Otherwise in radians.

    Returns
    -------
    v_enu : ndarray of float
        Velocity vector [vE, vN, vU] in ENU frame:
        vE: eastward, vN: northward, vU: upward
    """
    if degrees:
        phi = np.deg2rad(roll)
        theta = np.deg2rad(pitch)
        psi = np.deg2rad(yaw)
    else:
        phi, theta, psi = roll, pitch, yaw

    c_phi = np.cos(phi);
    s_phi = np.sin(phi)
    c_theta = np.cos(theta);
    s_theta = np.sin(theta)
    c_psi = np.cos(psi);
    s_psi = np.sin(psi)

    # Composite rotation matrix from body to ENU
    M = np.array([
        [c_phi * c_psi - s_phi * s_theta * s_psi,
         c_phi * s_psi + s_phi * s_theta * c_psi,
         s_phi * c_theta],
        [-c_theta * s_psi,
         c_theta * c_psi,
         -s_theta],
        [-s_phi * c_psi - c_phi * s_theta * s_psi,
         -s_phi * s_psi + c_phi * s_theta * c_psi,
         c_phi * c_theta]
    ])

    return M.dot(np.asarray(v_body))

