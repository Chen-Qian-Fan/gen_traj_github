import numpy as np
import pandas as pd

__all__ = ["get_attitude_interpolators", "load_attitude_from_df"]

def get_attitude_interpolators(time_array: np.ndarray,
                               roll_array: np.ndarray,
                               pitch_array: np.ndarray,
                               heading_array: np.ndarray):
    """
    Given arrays of time, roll, pitch, heading (in radians), return three
    interpolation functions: interp_roll, interp_pitch, interp_heading.
    Each function takes a scalar or array of times and returns the
    corresponding angle values via linear interpolation.
    """
    def interp_roll(t_query):
        return np.interp(t_query, time_array, roll_array)

    def interp_pitch(t_query):
        return np.interp(t_query, time_array, pitch_array)

    def interp_heading(t_query):
        return np.interp(t_query, time_array, heading_array)

    return interp_roll, interp_pitch, interp_heading


def load_attitude_from_df(df: pd.DataFrame):
    """
    Load attitude interpolation functions from a DataFrame with columns:
      'Time', 'Roll', 'Pitch', 'Heading'
    Returns: interp_roll, interp_pitch, interp_heading
    """
    time_array = df['Time'].values
    roll_array = df['Roll'].values
    pitch_array = df['Pitch'].values
    heading_array = df['Heading'].values
    return get_attitude_interpolators(time_array,
                                      roll_array,
                                      pitch_array,
                                      heading_array)
