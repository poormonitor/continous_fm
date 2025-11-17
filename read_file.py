import os
from const import source
import pandas as pd
from func import optimize_type


def transform_1m_to_15m(df):
    df = df.sort_values(["instrument", "date"])

    df_15m = df.groupby(
        ["instrument", pd.Grouper(key="date", freq="15min")],
        observed=True,
        sort=False,
        as_index=False,
    ).agg(
        {
            "open": "first",
            "close": "last",
            "high": "max",
            "low": "min",
            "volume": "sum",
            "amount": "sum",
        }
    )

    return df_15m


def read_15m_data(time):
    file_name = f"cn_stock_bar1m_c_{time}.orc"
    assert os.path.exists(os.path.join(source, file_name))
    returns = pd.read_orc(os.path.join(source, file_name))
    returns = optimize_type(returns)
    returns = returns.drop("adjust_factor", axis=1)
    returns = transform_1m_to_15m(returns)
    returns = returns.dropna(subset=["close"])
    pct = returns.groupby("instrument", observed=True)["close"].pct_change()
    returns["return"] = pct.astype("float32")
    return returns


def read_valuation_data(time):
    file_name = f"cn_stock_valuation_{time}.orc"
    assert os.path.exists(os.path.join(source, file_name))
    val = pd.read_orc(os.path.join(source, file_name))
    val = optimize_type(val)
    val = val.groupby("instrument", observed=True).mean(numeric_only=True)
    val = val.reset_index()
    return val


def read_daily_data(time):
    file_name = f"cn_stock_bar1d_{time}.orc"
    assert os.path.exists(os.path.join(source, file_name))
    daily = pd.read_orc(os.path.join(source, file_name))
    daily = optimize_type(daily)
    daily = daily.drop("adjust_factor", axis=1)
    return daily
