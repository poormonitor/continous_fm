import pandas as pd
from datetime import datetime
from read_file import read_daily_data, read_15m_data, read_valuation_data
from collections import defaultdict
from const import get_time_range, njobs, std_cnt
from func import optimize_type
from joblib import Parallel, delayed
from typing import Dict


def build_smb_and_vmg(returns, val):
    median_market_cap = val["total_market_cap"].median()
    ep1, ep2 = val["pe_ttm"].quantile(0.3), val["pe_ttm"].quantile(0.7)

    ep_df = val[["instrument", "pe_ttm"]].set_index("instrument")
    returns = returns.join(ep_df, on="instrument", how="inner")

    returns["total"] = returns["total_market_cap"] * returns["return"]
    returns["count"] = returns["total_market_cap"]

    cap0 = returns["total_market_cap"] <= median_market_cap
    cap1 = returns["total_market_cap"] > median_market_cap
    ep0 = returns["pe_ttm"] <= ep1
    ep1 = (returns["pe_ttm"] > ep1) & (returns["pe_ttm"] <= ep2)
    ep2 = returns["pe_ttm"] > ep2

    group00 = returns[cap0 & ep0]
    group01 = returns[cap0 & ep1]
    group02 = returns[cap0 & ep2]
    group10 = returns[cap1 & ep0]
    group11 = returns[cap1 & ep1]
    group12 = returns[cap1 & ep2]

    rev00 = group00.groupby("date").agg({"total": "sum", "count": "sum"})
    rev01 = group01.groupby("date").agg({"total": "sum", "count": "sum"})
    rev02 = group02.groupby("date").agg({"total": "sum", "count": "sum"})
    rev10 = group10.groupby("date").agg({"total": "sum", "count": "sum"})
    rev11 = group11.groupby("date").agg({"total": "sum", "count": "sum"})
    rev12 = group12.groupby("date").agg({"total": "sum", "count": "sum"})

    return00 = rev00["total"] / rev00["count"]
    return01 = rev01["total"] / rev01["count"]
    return02 = rev02["total"] / rev02["count"]
    return10 = rev10["total"] / rev10["count"]
    return11 = rev11["total"] / rev11["count"]
    return12 = rev12["total"] / rev12["count"]

    smb = (return00 + return01 + return02) / 3 - (return10 + return11 + return12) / 3
    vmg = (return00 + return10) / 2 - (return02 + return12) / 2

    return smb, vmg


def build_pmo(returns, daily, val):
    turn = daily.groupby("instrument", as_index=False, observed=True)["turn"].mean()
    turn_threshold = turn["turn"].quantile(0.3)
    median_market_cap = val["total_market_cap"].median()

    turn_df = turn.set_index("instrument")
    returns = returns.join(turn_df, on="instrument", how="inner")

    returns["total"] = returns["total_market_cap"] * returns["return"]
    returns["count"] = returns["total_market_cap"]

    turn0 = returns["turn"] <= turn_threshold
    turn1 = returns["turn"] > turn_threshold
    cap0 = returns["total_market_cap"] <= median_market_cap
    cap1 = returns["total_market_cap"] > median_market_cap

    group00 = returns[turn0 & cap0]
    group01 = returns[turn0 & cap1]
    group10 = returns[turn1 & cap0]
    group11 = returns[turn1 & cap1]

    rev00 = group00.groupby("date").agg({"total": "sum", "count": "sum"})
    rev01 = group01.groupby("date").agg({"total": "sum", "count": "sum"})
    rev10 = group10.groupby("date").agg({"total": "sum", "count": "sum"})
    rev11 = group11.groupby("date").agg({"total": "sum", "count": "sum"})

    return00 = rev00["total"] / rev00["count"]
    return01 = rev01["total"] / rev01["count"]
    return10 = rev10["total"] / rev10["count"]
    return11 = rev11["total"] / rev11["count"]

    pmo = (return00 + return01) / 2 - (return10 + return11) / 2

    return pmo


def build_mkt(returns):
    returns["total"] = returns["total_market_cap"] * returns["return"]
    returns["count"] = returns["total_market_cap"]
    mkt = returns.groupby("date").agg({"total": "sum", "count": "sum"})
    mkt = mkt["total"] / mkt["count"]
    return mkt


def build_mom(returns, mom, val):
    median_market_cap = val["total_market_cap"].median()
    mom_t0, mom_t1 = mom["mom"].quantile(0.3), mom["mom"].quantile(0.7)

    returns["total"] = returns["total_market_cap"] * returns["return"]
    returns["count"] = returns["total_market_cap"]

    mom0 = returns["mom"] <= mom_t0
    mom2 = returns["mom"] > mom_t1
    cap0 = returns["total_market_cap"] <= median_market_cap
    cap1 = returns["total_market_cap"] > median_market_cap

    group00 = returns[mom0 & cap0]
    group01 = returns[mom0 & cap1]
    group10 = returns[mom2 & cap0]
    group11 = returns[mom2 & cap1]

    rev00 = group00.groupby("date").agg({"total": "sum", "count": "sum"})
    rev01 = group01.groupby("date").agg({"total": "sum", "count": "sum"})
    rev10 = group10.groupby("date").agg({"total": "sum", "count": "sum"})
    rev11 = group11.groupby("date").agg({"total": "sum", "count": "sum"})

    return00 = rev00["total"] / rev00["count"]
    return01 = rev01["total"] / rev01["count"]
    return10 = rev10["total"] / rev10["count"]
    return11 = rev11["total"] / rev11["count"]

    mom = (return10 + return11) / 2 - (return00 + return01) / 2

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


def get_factors_helper(time):
    print(f"Processing factors for time: {time}")

    returns = read_15m_data(time)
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

    returns = returns.dropna(subset=["return", "total_market_cap", "mom"])

    smb, vmg = build_smb_and_vmg(returns, val)
    mkt = build_mkt(returns)
    pmo = build_pmo(returns, daily, val)
    mom = build_mom(returns, mom, val)

    factors = {
        "SMB": smb,
        "VMG": vmg,
        "MKT": mkt,
        "PMO": pmo,
        "MOM": mom,
    }

    return factors


def detach_factor(factors: pd.DataFrame) -> pd.DataFrame:
    detached = {}
    for key in factors.columns:
        std = factors[key].std()
        series = factors[key].astype(float)
        std = series.std()
        low_mask = series < -std * std_cnt
        high_mask = series > std * std_cnt
        cont_mask = ~(low_mask | high_mask)

        detached[f"{key}_c"] = series.where(cont_mask, 0.0).values
        detached[f"{key}_l"] = series.where(low_mask, 0.0).values
        detached[f"{key}_h"] = series.where(high_mask, 0.0).values

    index = factors[list(factors.keys())[0]].index
    detached = pd.DataFrame(detached, index=index)
    detached = detached.fillna(0.0)

    return detached


def recover_monthly(data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    grouped = data.groupby(data.index.strftime("%Y%m"))
    monthly_data = {name: group.copy() for name, group in grouped}
    ordered = {}
    for t in get_time_range():
        if t in monthly_data:
            ordered[t] = monthly_data[t]
    return ordered


def get_factors() -> pd.DataFrame:
    factors = defaultdict(list)
    
    factors_now = Parallel(n_jobs=njobs, backend="loky")(
        delayed(get_factors_helper)(time) for time in get_time_range()
    )

    for e in factors_now:
        for key in e:
            factors[key].append(e[key])

    for key in factors:
        factors[key] = pd.concat(factors[key])

    index = factors[list(factors.keys())[0]].index
    df = pd.DataFrame(factors, index=index)
    df_detached = detach_factor(df)
    df_optimized = optimize_type(df_detached)
    factors_monthly = recover_monthly(df_optimized)

    return factors_monthly
