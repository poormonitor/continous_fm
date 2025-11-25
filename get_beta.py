from read_file import read_high_freq_data
from const import get_time_range, njobs, factors_all
import polars as pl
from typing import Tuple, Dict
from func import solve_vector, optimize_type, remove_nan
from joblib import Parallel, delayed
import numpy as np


def get_beta_continous(
    time: str, factors: pl.DataFrame
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    print(f"Processing beta for time: {time}")
    data_15m = read_high_freq_data(time)
    data_15m = data_15m.join(factors, on="date", how="inner")
    data_15m = remove_nan(data_15m)

    columns_nc = [i for i in factors.columns if "_h" in i or "_l" in i]
    columns_c = [i for i in factors.columns if "_c" in i]

    is_nc = pl.any_horizontal([pl.col(c) != 0 for c in columns_nc])
    data_15m = data_15m.with_columns(is_nc.alias("is_nc"))
    rest_df = data_15m.filter(pl.col("is_nc"))
    data_15m = data_15m.filter(~pl.col("is_nc"))
    rest_df = rest_df.drop("is_nc")
    data_15m = data_15m.drop("is_nc")

    partitions = data_15m.partition_by("instrument", as_dict=True)
    betas_list = []
    instruments_list = []

    for instrument, data_i in partitions.items():
        A = data_i.select(columns_c).to_numpy()
        b = data_i["return"].to_numpy()
        betas = solve_vector(A, b)[0]
        betas_list.append(betas)
        instruments_list.append(instrument[0])

    beta_arr = np.array(betas_list)
    beta_df = pl.DataFrame(beta_arr, schema=columns_c)
    beta_df = beta_df.with_columns(pl.Series("instrument", instruments_list))
    beta_df = optimize_type(beta_df)

    return beta_df, rest_df


def get_beta_uncontinous(rest_df: pl.DataFrame) -> pl.DataFrame:
    columns_nc = [i for i in rest_df.columns if "_h" in i or "_l" in i]
    rest_df = remove_nan(rest_df)

    partitions = rest_df.partition_by("instrument", as_dict=True)
    betas_list = []
    instruments_list = []

    for instrument, data_i in partitions.items():
        beta_col = []
        for col in columns_nc:
            data_col = data_i.filter(pl.col(col) != 0.0)
            if data_col.height == 0:
                beta = 0.0
            else:
                A = data_col.select(pl.col(col)).to_numpy()
                b = data_col["return"].to_numpy()
                beta = solve_vector(A, b)[0][0]
            beta_col.append(beta)
        betas_list.append(np.array(beta_col).flatten())
        instruments_list.append(instrument[0])

    beta_arr = np.stack(betas_list)
    beta_df = pl.DataFrame(beta_arr, schema=columns_nc)
    beta_df = beta_df.with_columns(pl.Series("instrument", instruments_list))

    return beta_df


def recover_monthly(data: pl.DataFrame) -> Dict[str, pl.DataFrame]:
    data = data.with_columns(pl.col("date").dt.strftime("%Y%m").alias("month"))
    partitions = data.partition_by("month", as_dict=True)
    ordered = {t[0]: e.drop("month") for t, e in partitions.items()}
    return ordered


def get_beta(factors, factor_cnt):
    beta_values = []
    rest_values = []

    factors_columns = []
    for f in factors.columns:
        if f.split("_")[0] in factors_all[:factor_cnt]:
            factors_columns.append(f)

    factors = factors.select(["date"] + factors_columns)
    factors = recover_monthly(factors)

    vals = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_beta_continous)(time, factors[time]) for time in get_time_range()
    )

    for i, time in enumerate(get_time_range()):
        beta, rest = vals[i]
        beta = beta.with_columns(pl.lit(time).alias("date"))
        beta_values.append(beta)
        rest_values.append(rest)

    beta_value_c = pl.concat(beta_values)
    rest_df = pl.concat(rest_values)

    if len(rest_df) > 0:
        beta_value_nc = get_beta_uncontinous(rest_df)
        beta_value = beta_value_c.join(beta_value_nc, on="instrument", how="left")
    else:
        beta_value = beta_value_c

    beta_value = remove_nan(beta_value)
    beta_value = optimize_type(beta_value)
    beta_value = beta_value.with_columns(pl.col("date").str.to_datetime("%Y%m"))

    return beta_value
