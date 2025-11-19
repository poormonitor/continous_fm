import pandas as pd
from datetime import datetime
from read_file import read_daily_data, read_high_freq_data, read_valuation_data
from const import get_time_range, njobs, std_cnt
from func import optimize_type, remove_nan
from joblib import Parallel, delayed


def build_smb_and_vmg(returns, val):
    ep_df = val[["instrument", "pe_ttm"]].set_index("instrument")
    returns = returns.join(ep_df, on="instrument", how="inner")

    ep1, ep2 = val["pe_ttm"].quantile(0.3), val["pe_ttm"].quantile(0.7)
    ep_bin = [float("-inf"), ep1, ep2, float("inf")]
    returns["ep_g"] = pd.cut(returns["pe_ttm"], bins=ep_bin, labels=[0, 1, 2])

    returns = returns.dropna(subset=["cap_g", "ep_g"])
    returns = returns.groupby(["cap_g", "ep_g", "date"], observed=True)
    returns = returns.agg({"total": "sum", "count": "sum"})
    returns["res"] = returns["total"] / returns["count"]

    r00 = returns.xs((0, 0))["res"]
    r01 = returns.xs((0, 1))["res"]
    r02 = returns.xs((0, 2))["res"]
    r10 = returns.xs((1, 0))["res"]
    r11 = returns.xs((1, 1))["res"]
    r12 = returns.xs((1, 2))["res"]

    smb = (r00 + r01 + r02) / 3 - (r10 + r11 + r12) / 3
    vmg = (r00 + r10) / 2 - (r02 + r12) / 2

    return smb, vmg


def build_pmo(returns, daily):
    turn = daily.groupby("instrument", as_index=False, observed=True)["turn"].mean()
    turn_df = turn[["instrument", "turn"]].set_index("instrument")
    returns = returns.join(turn_df, on="instrument", how="inner")

    turn_threshold = turn["turn"].quantile(0.3)
    turn_bin = [float("-inf"), turn_threshold, float("inf")]
    returns["turn_g"] = pd.cut(returns["turn"], bins=turn_bin, labels=[0, 1])

    returns = returns.dropna(subset=["cap_g", "turn_g"])
    returns = returns.groupby(["cap_g", "turn_g", "date"], observed=True)
    returns = returns.agg({"total": "sum", "count": "sum"})
    returns["res"] = returns["total"] / returns["count"]

    r00 = returns.xs((0, 0))["res"]
    r01 = returns.xs((0, 1))["res"]
    r10 = returns.xs((1, 0))["res"]
    r11 = returns.xs((1, 1))["res"]

    pmo = (r00 + r10) / 2 - (r01 + r11) / 2

    return pmo


def build_mkt(returns):
    mkt = returns.groupby("date").agg({"total": "sum", "count": "sum"})
    mkt = mkt["total"] / mkt["count"]
    return mkt


def build_mom(returns, mom):
    mom_t0, mom_t1 = mom["mom"].quantile(0.3), mom["mom"].quantile(0.7)
    mom_bin = [float("-inf"), mom_t0, mom_t1, float("inf")]
    returns["mom_g"] = pd.cut(returns["mom"], bins=mom_bin, labels=[0, 1, 2])

    returns = returns.dropna(subset=["mom_g"])
    returns = returns.groupby(["cap_g", "mom_g", "date"], observed=True)
    returns = returns.agg({"total": "sum", "count": "sum"})
    returns["res"] = returns["total"] / returns["count"]

    r00 = returns.xs((0, 0))["res"]
    r02 = returns.xs((0, 2))["res"]
    r10 = returns.xs((1, 0))["res"]
    r12 = returns.xs((1, 2))["res"]

    mom = (r00 + r10) / 2 - (r02 + r12) / 2

    return mom


def calculate_mom(time):
    dt = datetime.strptime(time, "%Y%m")

    dt_1m = dt.replace(day=1) - pd.DateOffset(months=1)
    time_1m = dt_1m.strftime("%Y%m")
    daily_1m = read_daily_data(time_1m)
    close_1m = daily_1m.groupby("instrument", observed=True)["close"].last()
    close_1m = close_1m.reset_index()

    dt_1y = dt.replace(day=1) - pd.DateOffset(years=1)
    time_1y = dt_1y.strftime("%Y%m")
    daily_1y = read_daily_data(time_1y)
    close_1y = daily_1y.groupby("instrument", observed=True)["close"].last()
    close_1y = close_1y.reset_index()

    mom = pd.merge(close_1m, close_1y, on="instrument", suffixes=("_1m", "_1y"))
    mom["mom"] = (mom["close_1m"] - mom["close_1y"]) / mom["close_1y"]
    mom = mom[["instrument", "mom"]]

    return mom


def get_factors_helper(time) -> pd.DataFrame:
    print(f"Processing factors for time: {time}")

    returns = read_high_freq_data(time)
    val = read_valuation_data(time)
    daily = read_daily_data(time)

    cap_threshold = val["total_market_cap"].quantile(0.3)
    instruments_keep = val[val["total_market_cap"] > cap_threshold]["instrument"]
    returns = returns[returns["instrument"].isin(instruments_keep)]

    df_cap = val[["instrument", "total_market_cap"]].set_index("instrument")
    returns = returns.join(df_cap, on="instrument", how="inner")

    mom = calculate_mom(time)
    df_mom = mom.set_index("instrument")
    returns = returns.join(df_mom, on="instrument", how="inner")

    returns = returns.dropna(subset=["total_market_cap", "mom"])
    returns["total"] = returns["total_market_cap"] * returns["return"]
    returns["count"] = returns["total_market_cap"]

    cap_bin = [float("-inf"), val["total_market_cap"].median(), float("inf")]
    returns["cap_g"] = pd.cut(returns["total_market_cap"], bins=cap_bin, labels=[0, 1])

    mkt = build_mkt(returns)
    smb, vmg = build_smb_and_vmg(returns, val)
    mom = build_mom(returns, mom)
    pmo = build_pmo(returns, daily)

    factors = {
        "MKT": mkt,
        "SMB": smb,
        "VMG": vmg,
        "PMO": pmo,
        "MOM": mom,
    }

    return pd.DataFrame(factors)


def detach_factor(factors: pd.DataFrame) -> pd.DataFrame:
    detached = {}
    for key in factors.columns:
        series = factors[key].astype("float32")
        std = series.std()
        low_mask = series < -std * std_cnt
        high_mask = series > std * std_cnt
        cont_mask = ~(low_mask | high_mask)

        detached[f"{key}_c"] = series.where(cont_mask, 0.0).values
        detached[f"{key}_l"] = series.where(low_mask, 0.0).values
        detached[f"{key}_h"] = series.where(high_mask, 0.0).values

    index = factors[list(factors.keys())[0]].index
    detached = pd.DataFrame(detached, index=index)
    detached = detached.dropna()

    return detached


def get_factors() -> pd.DataFrame:
    results = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_factors_helper)(time) for time in get_time_range()
    )

    df = pd.concat(results).sort_index()
    df = remove_nan(df)
    df = detach_factor(df)
    df = optimize_type(df)

    return df
