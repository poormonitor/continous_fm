from const import get_time_range
from joblib import Parallel, delayed
from read_file import read_daily_data
from func import remove_nan, optimize_type
from typing import List, Tuple
from const import njobs
from scipy.stats import chi2
import polars as pl
import polars_ols as pls
import numpy as np


def get_lambda_calculation(
    time: str, beta: pl.DataFrame, data_df: pl.DataFrame
) -> Tuple[pl.DataFrame, float]:
    target_date = pl.lit(time).str.to_datetime("%Y%m")
    beta = beta.filter(pl.col("date") == target_date)
    beta = beta.drop("date")

    beta_columns = [c for c in beta.columns if c != "instrument"]

    data_merged = (
        data_df.sort(["instrument", "date"])
        .group_by("instrument")
        .agg(((pl.col("close").last() / pl.col("open").first() - 1)).alias("return"))
        .join(beta, on="instrument", how="left")
        .pipe(remove_nan)
    )

    lambda_df = (
        data_merged.select(
            (
                pls.compute_least_squares(
                    pl.col("return"),
                    pl.col(beta_columns),
                    mode="statistics",
                    ols_kwargs=pls.OLSKwargs(null_policy="drop"),
                ).struct.field(["coefficients", "feature_names", "r2"])
            ),
        )
        .explode(["coefficients", "feature_names"])
        .pivot(on="feature_names", values="coefficients")
    )

    r2 = lambda_df.select(pl.col("r2")).to_series().item()
    lambda_df = lambda_df.drop("r2").with_columns(
        pl.lit(time).str.to_datetime("%Y%m").alias("date")
    )

    return lambda_df, r2


def get_lambda_helper(
    time: str, betas: List[pl.DataFrame]
) -> List[Tuple[pl.DataFrame, pl.DataFrame]]:
    print(f"Processing lambdas for time: {time}")
    returns = read_daily_data(time)
    res = []

    for beta in betas:
        lambda_df, r2 = get_lambda_calculation(time, beta, returns)
        res.append((lambda_df, r2))

    return res


def get_lambdas(
    betas: List[pl.DataFrame],
) -> Tuple[List[pl.DataFrame], List[pl.DataFrame]]:
    results = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_lambda_helper)(time, betas) for time in get_time_range()
    )

    lambdas, r2s = [], []

    for i in range(len(betas)):
        lambdas_i, r2s_i = [], []

        for j in range(len(get_time_range())):
            lambda_df_t, r2_t = results[j][i]
            lambdas_i.append(lambda_df_t)
            r2s_i.append(r2_t)

        all_lambdas = pl.concat(lambdas_i).pipe(optimize_type)
        all_r2s = pl.Series(r2s_i)

        lambdas.append(all_lambdas)
        r2s.append(all_r2s)

    return lambdas, r2s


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


def do_wald(r: np.ndarray, cov: np.ndarray, data: np.ndarray):
    if r.shape[1] == 1:
        t_val = np.sum(data) / np.sqrt(np.sum(cov))
        wald_val = t_val**2
    else:
        w = (r @ data).T @ np.linalg.inv(r @ cov @ r.T) @ (r @ data)
        wald_val = np.sum(w)

    p_val = 1 - chi2.cdf(wald_val, df=r.shape[0])

    return wald_val, p_val


def get_wald(lambdas: pl.DataFrame) -> pl.DataFrame:
    cols = [i.replace("_c", "") for i in lambdas.columns if "_c" in i]

    res = []

    for c in cols:
        data = lambdas.select(pl.col(f"^{c}_[clh]$")).to_numpy()
        cov = np.cov(data, rowvar=False) / data.shape[0]
        data = data.mean(axis=0)

        r = np.array([[1, -1, 0], [0, 1, -1]])
        wald_val_1, p_val_1 = do_wald(r, cov, data)

        r = np.array([[0, 1, -1]])
        wald_val_2, p_val_2 = do_wald(r, cov, data)

        res.append((c, wald_val_1, p_val_1, wald_val_2, p_val_2))

    data = lambdas.select(pl.col("^.*_c$")).to_numpy()
    cov = np.cov(data, rowvar=False) / data.shape[0]
    r = np.identity(data.shape[1])
    data = data.mean(axis=0)
    wald_val_c, p_val_c = do_wald(r, cov, data)

    data = lambdas.select(pl.col("^.*_[lh]$")).to_numpy()
    cov = np.cov(data, rowvar=False) / data.shape[0]
    r = np.identity(data.shape[1])
    data = data.mean(axis=0)
    wald_val_lh, p_val_lh = do_wald(r, cov, data)

    res.append(("ALL", wald_val_c, p_val_c, wald_val_lh, p_val_lh))

    wald_df = pl.DataFrame(
        res,
        orient="row",
        schema=["factor", "wald_val_1", "p_val_1", "wald_val_2", "p_val_2"],
    )

    return wald_df


def get_error_helper(lambdas: pl.DataFrame) -> pl.DataFrame:
    tstats = get_tstats(lambdas)
    wald = get_wald(lambdas)

    return tstats, wald


def get_error(
    lambdas_list: List[pl.DataFrame],
) -> Tuple[List[pl.DataFrame], List[pl.DataFrame]]:
    results = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_error_helper)(lambdas) for lambdas in lambdas_list
    )

    tstats_list, wald_list = [], []

    for tstats, wald in results:
        tstats_list.append(tstats)
        wald_list.append(wald)

    return tstats_list, wald_list
