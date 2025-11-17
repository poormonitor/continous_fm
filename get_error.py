from const import get_time_range
from joblib import Parallel, delayed
from read_file import read_15m_data
from func import solve_vector
from const import njobs
import pandas as pd


def get_error_helper(time, beta):
    print(f"Processing error for time: {time}")
    data_15m = read_15m_data(time)
    data_15m = data_15m.dropna(subset=["return"])

    beta = beta[beta["date"] == time]
    beta = beta.drop("date", axis=1)
    beta = beta.set_index("instrument")

    beta["alpha"] = 1.0
    beta["alpha"] = beta["alpha"].astype("float32")

    beta_columns = beta.columns.difference(["instrument"])

    returns = data_15m[["date", "instrument", "return"]]
    data_merged = returns.join(beta, on="instrument", how="left")
    data_merged = data_merged.dropna()

    lambdas_list = []

    for datetime in data_merged["date"].unique():
        data_merged_now = data_merged[data_merged["date"] == datetime]

        A = data_merged_now[beta_columns].to_numpy()
        b = data_merged_now["return"].to_numpy()

        lambdas = solve_vector(A, b)[0]
        lambdas_list.append(lambdas)

    beta_columns = beta.columns.difference(["instrument", "date"])
    lambda_df = pd.DataFrame(lambdas_list, columns=beta_columns)

    return lambda_df


def get_error(beta):
    results = Parallel(n_jobs=njobs * 2, backend="loky")(
        delayed(get_error_helper)(time, beta) for time in get_time_range()
    )

    # stack results
    all_lambdas = []
    for lambdas_list in results:
        all_lambdas.append(lambdas_list)

    all_lambdas = pd.concat(all_lambdas)
    sigma_2_lambda = all_lambdas.var()

    return sigma_2_lambda
