from read_file import read_high_freq_data, read_valuation_data, read_daily_data
from get_factors import get_factors_helper
from const import get_time_range, njobs, factors_all
import polars as pl
from typing import Tuple, List
from func import optimize_type, remove_nan
from joblib import Parallel, delayed
import polars_ols as pls


def get_beta_continous_helper(
    factors: pl.DataFrame, returns: pl.DataFrame
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    data_df = returns.join(factors, on="date", how="inner").pipe(remove_nan)

    columns_nc = [i for i in factors.columns if "_h" in i or "_l" in i]
    columns_c = [i for i in factors.columns if "_c" in i]

    is_nc = pl.any_horizontal([pl.col(c) != 0 for c in columns_nc])
    data_df = data_df.with_columns(is_nc.alias("is_nc"))
    rest_df = data_df.filter(pl.col("is_nc"))
    data_df = data_df.filter(~pl.col("is_nc"))
    rest_df = rest_df.drop("is_nc")
    data_df = data_df.drop("is_nc")

    beta_df = (
        data_df.select(
            pl.col("instrument"),
            (
                pls.compute_least_squares(
                    pl.col("return"),
                    pl.col(columns_c),
                    mode="coefficients",
                )
                .over("instrument")
                .struct.field("*")
            ),
        )
        .unique(subset=["instrument"])
        .pipe(optimize_type)
    )

    return beta_df, rest_df


def get_beta_continous(time: str) -> List[Tuple[pl.DataFrame, pl.DataFrame]]:
    print(f"Processing betas for time: {time}")
    returns = read_high_freq_data(time)
    factors = get_factors_helper(time, returns)
    res = []

    for factor_cnt in range(1, len(factors_all) + 1):
        factors_columns = []
        for f in factors.columns:
            if f.split("_")[0] in factors_all[:factor_cnt]:
                factors_columns.append(f)
        factors_now = factors.select(["date"] + factors_columns)

        beta_df, rest_df = get_beta_continous_helper(factors_now, returns)
        beta_df = beta_df.with_columns(pl.lit(time).alias("date"))
        res.append((beta_df, rest_df))

    return res


def get_beta_uncontinous_helper(rest_df: pl.DataFrame) -> pl.DataFrame:
    columns_nc = [i for i in rest_df.columns if "_h" in i or "_l" in i]

    beta_df = (
        rest_df.pipe(remove_nan)
        .group_by("instrument")
        .agg(
            pls.compute_least_squares(
                pl.col("return"),
                pl.col(col).replace(0.0, None),
                mode="coefficients",
                ols_kwargs=pls.OLSKwargs(null_policy="drop"),
            ).struct.field(col)
            for col in columns_nc
        )
        .unique(subset=["instrument"])
        .pipe(optimize_type)
    )

    return beta_df


def get_beta() -> Tuple[List[pl.DataFrame], pl.DataFrame]:
    vals = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_beta_continous)(time) for time in get_time_range()
    )

    read_daily_data.cache_clear()
    read_valuation_data.cache_clear()

    beta_values = []

    for i in range(len(factors_all)):
        betas, rests = [], []
        for j in range(len(get_time_range())):
            beta_df_t, rest_df_t = vals[j][i]
            betas.append(beta_df_t)
            rests.append(rest_df_t)

        beta_df = pl.concat(betas)
        rest_df = pl.concat(rests)
        beta_df_nc = get_beta_uncontinous_helper(rest_df)

        beta_df = (
            beta_df.join(beta_df_nc, on="instrument", how="left")
            .with_columns(pl.col("date").str.to_datetime("%Y%m"))
            .pipe(remove_nan)
            .pipe(optimize_type)
            .sort(["date", "instrument"])
        )

        beta_values.append(beta_df)

    return beta_values
