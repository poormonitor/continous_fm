import numpy as np
from numba import njit
import polars as pl


@njit
def solve_vector(m1, m2):
    return np.linalg.lstsq(np.ascontiguousarray(m1), np.ascontiguousarray(m2))


def optimize_type(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        [pl.col(pl.Float64).cast(pl.Float32), pl.col(pl.Int64).cast(pl.Int32)]
    )
    return df


def remove_nan(df: pl.DataFrame) -> pl.DataFrame:
    df = df.filter(
        pl.all_horizontal([pl.col(pl.Float32, pl.Float64).is_finite()])
    ).drop_nulls()
    return df
