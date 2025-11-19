from const import get_time_range
from joblib import Parallel, delayed
from read_file import read_high_freq_data
from func import solve_vector, remove_nan
from const import njobs
import pandas as pd
import numpy as np


def get_error_helper(time, beta):
    print(f"Processing error for time: {time}")
    data_15m = read_high_freq_data(time)

    beta = beta[beta["date"] == pd.to_datetime(time, format="%Y%m")]
    beta = beta.drop("date", axis=1)
    beta = beta.set_index("instrument")

    beta["alpha"] = 1.0
    beta["alpha"] = beta["alpha"].astype("float32")

    beta_columns = beta.columns.difference(["instrument"])

    returns = data_15m[["date", "instrument", "return"]]
    data_merged = returns.join(beta, on="instrument", how="left")
    data_merged = remove_nan(data_merged)

    grouped = data_merged.groupby("date")
    lambdas = np.empty((len(grouped), len(beta_columns)), dtype="float32")

    for i, (_, data_now) in enumerate(grouped):

        A = data_now[beta_columns].to_numpy()
        b = data_now["return"].to_numpy()

        lambdas[i, :] = solve_vector(A, b)[0]

    beta_columns = beta.columns.difference(["instrument", "date"])
    lambda_df = pd.DataFrame(lambdas, columns=beta_columns)
    lambda_df.index = grouped.groups.keys()

    return lambda_df


def get_error(beta):
    results = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_error_helper)(time, beta) for time in get_time_range()
    )

    # stack results
    all_lambdas = []
    for lambdas_list in results:
        all_lambdas.append(lambdas_list)

    all_lambdas = pd.concat(all_lambdas)
    sigma_2_lambda = all_lambdas.var()

    return sigma_2_lambda
