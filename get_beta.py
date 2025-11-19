from read_file import read_high_freq_data
from const import get_time_range, njobs, factors_all
import pandas as pd
from typing import Tuple, Dict
from func import solve_vector, optimize_type, remove_nan
from joblib import Parallel, delayed
import numpy as np


def get_beta_continous(
    time: str, factors: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"Processing beta for time: {time}")
    data_15m = read_high_freq_data(time)
    data_15m = data_15m.join(factors, on="date", how="inner")
    data_15m = remove_nan(data_15m)

    columns_nc = [i for i in factors.columns if "_h" in i or "_l" in i]
    columns_c = [i for i in factors.columns if "_c" in i]

    index_nc = data_15m[columns_nc].any(axis=1)
    rest_df = data_15m[index_nc]
    data_15m = data_15m[~index_nc]

    grouped = data_15m.groupby("instrument", observed=True)
    betas_arr = np.empty((len(grouped), len(columns_c)), dtype="float32")

    for i, (_, data_i) in enumerate(grouped):
        A = data_i[columns_c].to_numpy()
        b = data_i["return"].to_numpy()

        betas = solve_vector(A, b)[0]
        betas_arr[i, :] = betas

    beta_df = pd.DataFrame(betas_arr, columns=columns_c)
    beta_df["instrument"] = list(grouped.groups.keys())

    return beta_df, rest_df


def get_beta_uncontinous(rest_df: pd.DataFrame) -> pd.DataFrame:
    columns_nc = [i for i in rest_df.columns if "_h" in i or "_l" in i]
    rest_df = remove_nan(rest_df)

    grouped = rest_df.groupby("instrument", observed=True)
    beta_arr = np.empty((len(grouped), len(columns_nc)), dtype="float32")
    
    for i, (_, data_i) in enumerate(grouped):

        A = data_i[columns_nc].to_numpy()
        b = data_i["return"].to_numpy()

        betas = solve_vector(A, b)[0]
        beta_arr[i, :] = betas

    beta_df = pd.DataFrame(beta_arr, columns=columns_nc)
    beta_df["instrument"] = list(grouped.groups.keys())

    return beta_df


def recover_monthly(data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    grouped = data.groupby(data.index.to_period("M"))
    monthly = {p.strftime("%Y%m"): group.copy() for p, group in grouped}
    ordered = {t: monthly[t] for t in get_time_range() if t in monthly}
    return ordered


def get_beta(factors, factor_cnt):
    beta_values = []
    rest_values = []

    factors_columns = []
    for f in factors.columns.to_list():
        if f.split("_")[0] in factors_all[:factor_cnt]:
            factors_columns.append(f)
    factors = factors[factors_columns]
    factors = recover_monthly(factors)

    vals = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_beta_continous)(time, factors[time]) for time in get_time_range()
    )

    for i, time in enumerate(get_time_range()):
        beta, rest = vals[i]
        beta["date"] = time
        beta_values.append(beta)
        rest_values.append(rest)

    beta_value_c = pd.concat(beta_values)
    beta_value_c = beta_value_c.set_index(["instrument", "date"])

    rest_df = pd.concat(rest_values)
    beta_value_nc = get_beta_uncontinous(rest_df)
    beta_value_nc = beta_value_nc.set_index("instrument")

    beta_value = beta_value_c.join(beta_value_nc, on="instrument", how="left")
    beta_value = beta_value.reset_index()
    beta_value = remove_nan(beta_value)
    beta_value = optimize_type(beta_value)
    beta_value["date"] = pd.to_datetime(beta_value["date"], format="%Y%m")

    return beta_value
