import os
from const import source, freq
import pandas as pd
from func import optimize_type
import pyarrow.orc as orc


def read_orc_file(file_name):
    assert os.path.exists(os.path.join(source, file_name))
    table = orc.read_table(os.path.join(source, file_name))
    df = table.to_pandas()
    df = optimize_type(df)
    return df


def transform_1m_to_freq(df):
    df = df.sort_values(["instrument", "date"])

    df_15m = df.groupby(
        ["instrument", pd.Grouper(key="date", freq=freq)],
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


def read_high_freq_data(time):
    file_name = f"cn_stock_bar1m_c_{time}.orc"
    returns = read_orc_file(file_name)
    returns = returns.drop("adjust_factor", axis=1)
    returns = transform_1m_to_freq(returns)
    pct = returns.groupby("instrument", observed=True)["close"].pct_change()
    returns["return"] = pct.astype("float32")
    returns = returns.dropna(subset=["return"])
    return returns


def read_valuation_data(time):
    file_name = f"cn_stock_valuation_{time}.orc"
    val = read_orc_file(file_name)
    val = optimize_type(val)
    val = val.groupby("instrument", observed=True).mean(numeric_only=True)
    val = val.reset_index()
    return val


def read_daily_data(time):
    file_name = f"cn_stock_bar1d_{time}.orc"
    daily = read_orc_file(file_name)
    daily = optimize_type(daily)
    daily = daily.drop("adjust_factor", axis=1)
    return daily
