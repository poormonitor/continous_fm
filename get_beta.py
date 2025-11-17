from read_file import read_15m_data
from const import get_time_range, njobs
import pandas as pd
from typing import Tuple
from func import solve_vector, optimize_type
from joblib import Parallel, delayed


def get_beta_continous(
    time: str, factors: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"Processing beta for time: {time}")
    data_15m = read_15m_data(time)
    data_15m = data_15m.join(factors, on="date", how="inner")
    data_15m = data_15m.dropna()

    columns_nc = [i for i in factors.columns if "_h" in i or "_l" in i]
    columns_c = [i for i in factors.columns if "_c" in i]

    rest = []
    for key in columns_nc:
        data_0 = data_15m[key] != 0
        rest.append(data_15m[data_0])
        data_15m = data_15m[~data_0]

    data = {key: [] for key in columns_c}
    instruments = data_15m["instrument"].unique()
    for instrument in instruments:
        data_i = data_15m[data_15m["instrument"] == instrument]

        A = data_i[columns_c].to_numpy()
        b = data_i["return"].to_numpy()

        betas = solve_vector(A, b)[0]

        for i, key in enumerate(columns_c):
            data[key].append(betas[i])

    beta_df = pd.DataFrame(data)
    beta_df["instrument"] = instruments

    rest_df = pd.concat(rest)

    return beta_df, rest_df


def get_beta_uncontinous(rest_df: pd.DataFrame) -> pd.DataFrame:
    columns_nc = [i for i in rest_df.columns if "_h" in i or "_l" in i]
    rest_df = rest_df.dropna()

    data = {key: [] for key in columns_nc}
    instruments = rest_df["instrument"].unique()
    for instrument in instruments:
        data_i = rest_df[rest_df["instrument"] == instrument]

        A = data_i[columns_nc].to_numpy()
        b = data_i["return"].to_numpy()

        betas = solve_vector(A, b)[0]

        for i, key in enumerate(columns_nc):
            data[key].append(betas[i])

    beta_df = pd.DataFrame(data)
    beta_df["instrument"] = instruments

    return beta_df


def get_beta(factors):
    beta_values = []
    rest_values = []

    vals = Parallel(n_jobs=njobs * 2, backend="loky")(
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
    beta_value = optimize_type(beta_value)

    return beta_value
