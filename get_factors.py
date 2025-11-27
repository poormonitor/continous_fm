import polars as pl
from datetime import datetime
from dateutil.relativedelta import relativedelta
from read_file import read_daily_data, read_valuation_data
from const import std_cnt
from func import optimize_type, remove_nan


def build_smb_and_vmg(returns, val):
    ep_df = val.select(["instrument", "pe_ttm"])
    ep1, ep2 = val["pe_ttm"].quantile(0.3), val["pe_ttm"].quantile(0.7)

    returns = (
        returns.join(ep_df, on="instrument", how="inner")
        .with_columns(
            pl.when(pl.col("pe_ttm") <= ep1)
            .then(0)
            .when(pl.col("pe_ttm") <= ep2)
            .then(1)
            .otherwise(2)
            .alias("ep_g")
        )
        .drop_nulls(subset=["cap_g", "ep_g"])
        .group_by(["cap_g", "ep_g", "date"])
        .agg([pl.col("total").sum(), pl.col("count").sum()])
        .with_columns(
            [
                (pl.col("total") / pl.col("count")).alias("res"),
                (
                    pl.col("cap_g").cast(pl.String) + pl.col("ep_g").cast(pl.String)
                ).alias("g"),
            ]
        )
        .pivot(values="res", index="date", columns="g")
        .with_columns(
            [
                (
                    (pl.col("00") + pl.col("01") + pl.col("02")) / 3
                    - (pl.col("10") + pl.col("11") + pl.col("12")) / 3
                ).alias("SMB"),
                (
                    (pl.col("00") + pl.col("10")) / 2
                    - (pl.col("02") + pl.col("12")) / 2
                ).alias("VMG"),
            ]
        )
    )

    return returns.select(["date", "SMB"]), returns.select(["date", "VMG"])


def build_pmo(returns, daily):
    turn = daily.group_by("instrument").agg(pl.col("turn").mean())
    returns = returns

    turn_t1, turn_t2 = turn["turn"].quantile(0.3), turn["turn"].quantile(0.7)
    returns = (
        returns.join(turn.select(["instrument", "turn"]), on="instrument", how="inner")
        .with_columns(
            pl.when(pl.col("turn") <= turn_t1)
            .then(0)
            .when(pl.col("turn") <= turn_t2)
            .then(1)
            .otherwise(2)
            .alias("turn_g")
        )
        .drop_nulls(subset=["cap_g", "turn_g"])
        .group_by(["cap_g", "turn_g", "date"])
        .agg([pl.col("total").sum(), pl.col("count").sum()])
        .with_columns(
            [
                (pl.col("total") / pl.col("count")).alias("res"),
                (
                    pl.col("cap_g").cast(pl.String) + pl.col("turn_g").cast(pl.String)
                ).alias("g"),
            ]
        )
        .pivot(values="res", index="date", columns="g")
        .with_columns(
            (
                (pl.col("00") + pl.col("10")) / 2 - (pl.col("02") + pl.col("12")) / 2
            ).alias("PMO")
        )
    )

    return returns.select(["date", "PMO"])


def build_mkt(returns):
    mkt = returns.group_by("date").agg([pl.col("total").sum(), pl.col("count").sum()])
    mkt = mkt.with_columns((pl.col("total") / pl.col("count")).alias("MKT"))
    return mkt.select(["date", "MKT"])


def build_mom(returns, mom):
    mom_t0, mom_t1 = mom["mom"].quantile(0.3), mom["mom"].quantile(0.7)

    returns = (
        returns.with_columns(
            pl.when(pl.col("mom") <= mom_t0)
            .then(0)
            .when(pl.col("mom") <= mom_t1)
            .then(1)
            .otherwise(2)
            .alias("mom_g")
        )
        .drop_nulls(subset=["mom_g"])
        .group_by(["cap_g", "mom_g", "date"])
        .agg([pl.col("total").sum(), pl.col("count").sum()])
        .with_columns(
            [
                (pl.col("total") / pl.col("count")).alias("res"),
                (
                    pl.col("cap_g").cast(pl.String) + pl.col("mom_g").cast(pl.String)
                ).alias("g"),
            ]
        )
        .pivot(values="res", index="date", columns="g")
        .with_columns(
            (
                (pl.col("02") + pl.col("12")) / 2 - (pl.col("00") + pl.col("10")) / 2
            ).alias("MOM")
        )
    )

    return returns.select(["date", "MOM"])


def calculate_mom(time):
    dt = datetime.strptime(time, "%Y%m")

    dt_1m = dt.replace(day=1) - relativedelta(months=1)
    time_1m = dt_1m.strftime("%Y%m")
    daily_1m = read_daily_data(time_1m)
    close_1m = (
        daily_1m.sort("date")
        .group_by("instrument")
        .mean()
        .select(["instrument", "close"])
    )

    dt_1y = dt.replace(day=1) - relativedelta(years=1)
    time_1y = dt_1y.strftime("%Y%m")
    daily_1y = read_daily_data(time_1y)
    close_1y = (
        daily_1y.sort("date")
        .group_by("instrument")
        .mean()
        .select(["instrument", "close"])
    )

    mom = close_1m.join(close_1y, on="instrument", suffix="_1y")
    mom = mom.with_columns(
        ((pl.col("close") - pl.col("close_1y")) / pl.col("close_1y")).alias("mom")
    )

    return mom.select(["instrument", "mom"])


def get_factors_helper(time: str, returns: pl.DataFrame) -> pl.DataFrame:
    val = read_valuation_data(time)
    daily = read_daily_data(time)

    cap_t = val["total_market_cap"].quantile(0.3)
    instruments_keep = val.filter(pl.col("total_market_cap") > cap_t)["instrument"]
    data_df = returns.filter(pl.col("instrument").is_in(instruments_keep))

    mom = calculate_mom(time)
    data_df = data_df.join(mom, on="instrument", how="inner")
    data_df = data_df.join(val, on="instrument", how="inner")
    data_df = data_df.drop_nulls(subset=["total_market_cap", "mom"])

    data_df = data_df.with_columns(
        (pl.col("total_market_cap") * pl.col("return")).alias("total"),
        pl.col("total_market_cap").alias("count"),
    )

    cap_median = val["total_market_cap"].median()
    data_df = data_df.with_columns(
        pl.when(pl.col("total_market_cap") <= cap_median)
        .then(0)
        .otherwise(1)
        .alias("cap_g")
    )

    mkt = build_mkt(data_df)
    smb, vmg = build_smb_and_vmg(data_df, val)
    mom_factor = build_mom(data_df, mom)
    pmo = build_pmo(data_df, daily)

    factors = (
        mkt.lazy()
        .join(smb.lazy(), on="date", how="left")
        .join(vmg.lazy(), on="date", how="left")
        .join(pmo.lazy(), on="date", how="left")
        .join(mom_factor.lazy(), on="date", how="left")
        .collect()
        .pipe(remove_nan)
        .pipe(detach_factor)
        .pipe(optimize_type)
    )

    return factors


def detach_factor(factors: pl.DataFrame) -> pl.DataFrame:
    factor_cols = [c for c in factors.columns if c != "date"]
    exprs = []

    for key in factor_cols:
        std = factors[key].std()
        col = pl.col(key)
        thres = std_cnt * std
        exprs.extend(
            [
                pl.when((col >= -thres) & (col <= thres))
                .then(col)
                .otherwise(0.0)
                .alias(f"{key}_c"),
                pl.when(col < -thres).then(col).otherwise(0.0).alias(f"{key}_l"),
                pl.when(col > thres).then(col).otherwise(0.0).alias(f"{key}_h"),
            ]
        )

    return factors.select(["date"] + exprs)
