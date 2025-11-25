import os
from draw_fig import draw_continous, draw_scatter
import pickle
from typing import Dict, List
import polars as pl


os.chdir("./output/")
res = os.listdir(".")

factors = ["MKT", "SMB", "VMG", "PMO", "MOM"]
factors_f = [f + s for f in factors for s in ["_c", "_l", "_h"]]
factors_h = [(f, h) for f in factors + ["ALL"] for h in ["hypo1", "hypo2"]]


def process_dir(data: Dict[str, List[pl.DataFrame]]):
    betas = data["betas"]
    lambdas = data["lambdas"]
    tstats_list = data["tstats"]
    wald_list = data["wald"]
    r2_list = data["r2s"]

    draw_continous(betas[-1])
    draw_scatter(betas[-1])

    wald_df = pl.DataFrame(factors_h, schema=["factor", "hypo"], orient="row")
    lambda_df = pl.DataFrame({"factor": factors_f + ["R^2"]})

    for i in range(len(betas)):
        lambda_df = (
            lambda_df.join(
                (
                    lambdas[i]
                    .mean()
                    .with_columns(pl.col(pl.Float32, pl.Float64) * 10000)
                    .drop("date", "alpha")
                    .with_columns(
                        r2_list[i].select("r2").mean().to_series().alias("R^2")
                    )
                    .unpivot(variable_name="factor", value_name="lambda")
                    .rename({"lambda": f"FF{i+1}" if i > 0 else "CAPM"})
                    .with_columns(pl.col(pl.Float32).cast(pl.Float64))
                ),
                on="factor",
                how="full",
            )
            .drop("factor_right")
            .join(
                (
                    tstats_list[i]
                    .rename(lambda x: x.replace("_tstat", ""))
                    .drop("alpha")
                    .unpivot(variable_name="factor", value_name="tstat")
                    .rename({"tstat": f"FF{i+1}_tstat" if i > 0 else "CAPM_tstat"})
                ),
                on="factor",
                how="full",
            )
            .drop("factor_right")
        )

        wald_df = wald_df.join(
            (
                wald_list[i]
                .select(pl.col("^p_val.*$"), pl.col("factor"))
                .rename(lambda x: x.replace("p_val_", "hypo"))
                .unpivot(index="factor", variable_name="hypo", value_name="pval")
                .rename({"pval": f"FF{i+1}" if i > 0 else "CAPM"})
            ),
            on=["factor", "hypo"],
            how="full",
        ).drop("factor_right", "hypo_right")

    lambda_df = (
        lambda_df.join(
            pl.DataFrame(
                {
                    "factor": factors_f + ["R^2"],
                    "order": list(range(len(factors_f) + 1)),
                }
            ),
            on="factor",
            how="left",
        )
        .sort("order")
        .drop("order")
        .with_columns(pl.col(pl.Float32, pl.Float64).round(5).cast(pl.String))
        .fill_null("")
    )

    wald_df = (
        wald_df.join(
            pl.DataFrame(
                {
                    "factor": factors + ["ALL"],
                    "order": list(range(len(factors) + 1)),
                }
            ),
            on="factor",
            how="left",
        )
        .sort(["order", "hypo"])
        .drop("order")
        .with_columns(pl.col(pl.Float32, pl.Float64).round(5).cast(pl.String))
        .fill_null("")
    )

    print(wald_df)
    print(lambda_df)

    with open("res.md", "w") as f:
        f.write("## Wald Test P-Values\n")
        f.write(wald_df.to_pandas().to_markdown())
        f.write("\n\n## Lambda Estimates and R^2\n")
        f.write(lambda_df.to_pandas().to_markdown())


for dir in res:
    os.chdir(f"./{dir}")
    if "results.pkl" in os.listdir("."):
        print(f"Processing {dir}...")
        with open("results.pkl", "rb") as f:
            data = pickle.load(f)
            process_dir(data)
    os.chdir("../")
