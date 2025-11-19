import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import pandas as pd


def draw_continous(beta):
    columns = [i for i in beta.columns if "_c" in i]

    plt.figure(figsize=(16, 12))

    for i, column in enumerate(columns):
        plt.subplot(2, 3, i + 1)
        sns.lineplot(data=beta, x="date", y=column)
        plt.title(f"Beta Continous - {column}")
        plt.xlabel("Date")
        plt.ylabel("Beta Value")

        ax = plt.gca()
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.xticks(rotation=45)

    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.savefig("./factors_continous.png")


def draw_scatter(beta):
    keys = [["_c", "_l"], ["_c", "_h"], ["_l", "_h"]]
    factors = [i.replace("_c", "") for i in beta.columns if "_c" in i]

    beta = beta.drop("date", axis=1)
    beta = beta.groupby("instrument", observed=True).mean().reset_index()
    beta = beta.dropna()

    plt.figure(figsize=(12, 16))

    for f_i, factor in enumerate(factors):
        for i_k, key_pair in enumerate(keys):
            plt.subplot(len(factors), len(keys), f_i * len(keys) + i_k + 1)
            x_key, y_key = f"{factor}{key_pair[0]}", f"{factor}{key_pair[1]}"

            x_vals = beta[x_key].to_numpy()
            y_vals = beta[y_key].to_numpy()

            sns.scatterplot(x=x_vals, y=y_vals, alpha=0.5)
            plt.title(factor)
            plt.xlabel(f"Beta {factor}{key_pair[0]}")
            plt.ylabel(f"Beta {factor}{key_pair[1]}")

            # Draw 拟合线
            a, b = np.polyfit(x_vals, y_vals, 1)
            x_fit = np.linspace(min(x_vals), max(x_vals), 100)
            y_fit = a * x_fit + b
            plt.plot(x_fit, y_fit, color="blue")
            plt.plot(x_fit, x_fit, linestyle="--")

    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.savefig("./factors_scatter.png")
