import os
from const import source, freq
import polars as pl
from func import optimize_type
import pyarrow.orc as orc
from functools import cache


def read_orc_file(file_name, cols=None):
    assert os.path.exists(os.path.join(source, file_name))
    table = orc.read_table(os.path.join(source, file_name), columns=cols)
    df = pl.from_arrow(table)
    return df


def transform_1m_to_freq(df):
    df_15m = (
        df.sort(["instrument", "date"])
        .group_by_dynamic("date", every=freq, by="instrument", closed="left")
        .agg([pl.col("close").last()])
    )

    return df_15m


def read_high_freq_data(time):
    file_name = f"cn_stock_bar1m_c_{time}.orc"
    cols = ["instrument", "date", "close"]
    returns = read_orc_file(file_name, cols)
    returns = (
        returns.pipe(transform_1m_to_freq)
        .pipe(optimize_type)
        .with_columns(pl.col("close").pct_change().over("instrument").alias("return"))
        .drop_nulls(subset=["return"])
        .with_columns(pl.col("return").std().over("date").alias("return_std"))
        .filter(pl.col("return_std") != 0)
        .drop("return_std")
        .select(["instrument", "date", "return"])
    )
    return returns


@cache
def read_valuation_data(time):
    file_name = f"cn_stock_valuation_{time}.orc"
    cols = ["instrument", "date", "total_market_cap", "pe_ttm"]
    val = read_orc_file(file_name, cols)
    val = optimize_type(val)
    val = val.group_by("instrument").mean()
    return val


@cache
def read_daily_data(time):
    file_name = f"cn_stock_bar1d_{time}.orc"
    cols = ["instrument", "date", "open", "close", "turn"]
    daily = read_orc_file(file_name, cols)
    daily = optimize_type(daily)
    return daily
