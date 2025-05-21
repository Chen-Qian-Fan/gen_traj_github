import pandas as pd
import numpy as np

__all__ = ["load_aircraft_trajectory", "load_launch_params_csv"]


def load_aircraft_trajectory(filename: str) -> pd.DataFrame:
    """
    Load aircraft full trajectory from a whitespace-delimited TXT file.
    Expects columns: Time, East, North, Up, VE, VN, VU, Roll, Pitch, Heading
    All angles (Roll, Pitch, Heading) should be in radians.
    Returns a pandas DataFrame.
    """
    df = pd.read_csv(filename, delim_whitespace=True)
    # Optional: validate columns
    required = {"Time","East","North","Up","VE","VN","VU","Roll","Pitch","Heading"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in trajectory file: {missing}")
    return df


def load_launch_params_csv(filename: str):
    """
    Load launch parameters from a CSV file.
    Expects columns: t_launch, dirR, dirH, dirU, v_eject
    dirR, dirH, dirU are relative unit direction components in body frame.
    Returns a list of tuples: (t_launch: float, dir_body: np.ndarray, v_eject: float).
    """
    df = pd.read_csv(filename)
    required = {"t_launch","dirR","dirH","dirU","v_eject"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in launch params file: {missing}")
    params = []
    for _, row in df.iterrows():
        t_launch = float(row["t_launch"])
        dir_body = np.array([row["dirH"], row["dirR"], row["dirU"]], dtype=float)
        # Normalize direction vector
        norm = np.linalg.norm(dir_body)
        if norm < 1e-8:
            raise ValueError(f"Invalid zero direction vector at t_launch={t_launch}")
        dir_body_unit = dir_body / norm
        v_eject = float(row["v_eject"])
        params.append((t_launch, dir_body_unit, v_eject))
    return params
