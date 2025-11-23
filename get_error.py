from const import get_time_range
from joblib import Parallel, delayed
from read_file import read_high_freq_data
from func import solve_vector, remove_nan, optimize_type
from const import njobs
from scipy.stats import chi2
import polars as pl
import numpy as np


def get_lambda_helper(time, beta):
    print(f"Processing lambdas for time: {time}")
    data_15m = read_high_freq_data(time)

    target_date = pl.lit(time).str.to_datetime("%Y%m")
    beta = beta.filter(pl.col("date") == target_date)
    beta = beta.drop("date")
    beta = beta.with_columns(pl.lit(1.0).cast(pl.Float32).alias("alpha"))
    beta_columns = [c for c in beta.columns if c != "instrument"]

    returns = data_15m.select(["date", "instrument", "return"])
    data_merged = returns.join(beta, on="instrument", how="left")
    data_merged = remove_nan(data_merged)

    partitions = data_merged.partition_by("date", as_dict=True)
    lambdas_list = []

    for _, data_now in partitions.items():
        A = data_now.select(beta_columns).to_numpy()
        b = data_now["return"].to_numpy()
        lambdas_list.append(solve_vector(A, b)[0])

    lambda_arr = np.array(lambdas_list)
    lambda_df = pl.DataFrame(lambda_arr, schema=beta_columns)
    lambda_df = optimize_type(lambda_df)
    lambda_df = lambda_df.with_columns(
        pl.lit(time).str.to_datetime("%Y%m").alias("date")
    )

    return lambda_df


def get_lambdas(beta):
    results = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_lambda_helper)(time, beta) for time in get_time_range()
    )

    all_lambdas = pl.concat(results)

    return all_lambdas


def get_tstats(lambdas: pl.DataFrame) -> pl.DataFrame:
    cols = [c for c in lambdas.columns if c != "date"]
    T = lambdas.height
    tstats = (
        lambdas.with_columns(
            [
                (pl.col(c).mean() / pl.col(c).std() * (np.sqrt(T))).alias(f"{c}_tstat")
                for c in cols
            ]
        )
        .select([pl.col("^.*_tstat$")])
        .limit(1)
    )

    return tstats


def get_wald(lambdas: pl.DataFrame) -> pl.DataFrame:
    cols = [i.replace("_c", "") for i in lambdas.columns if "_c" in i]
    T = lambdas.height

    res = []

    for c in cols:
        data = lambdas.select(pl.col(f"^{c}_[clh]$")).to_numpy()
        cov = np.cov(data, rowvar=False) / data.shape[0]
        data = data.mean(axis=0)
        r = np.array([[1, -1, 0], [0, 1, -1]])
        w = (r @ data).T @ np.linalg.inv(r @ cov @ r.T) @ (r @ data)
        wald_val_1 = np.sum(w)
        p_val_1 = 1 - chi2.cdf(wald_val_1, df=2)

        r = np.array([[0, 1, -1]])
        w = (r @ data).T @ np.linalg.inv(r @ cov @ r.T) @ (r @ data)
        wald_val_2 = np.sum(w)
        p_val_2 = 1 - chi2.cdf(wald_val_2, df=1)

        res.append((c, wald_val_1, p_val_1, wald_val_2, p_val_2))

    wald_df = pl.DataFrame(
        res,
        orient="row",
        schema=["factor", "wald_val_1", "p_val_1", "wald_val_2", "p_val_2"],
    )

    return wald_df


def get_error(lambdas: pl.DataFrame) -> pl.DataFrame:
    tstats = get_tstats(lambdas)
    wald = get_wald(lambdas)

    return tstats, wald
