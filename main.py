from get_factors import get_factors
from get_beta import get_beta
from get_error import get_lambdas, get_error
from const import freq, start_year, end_year, std_cnt, factors_all
from datetime import datetime
import pickle
import os


def main():
    factors = get_factors()

    betas = []
    lambdas_list = []
    r2s_list = []
    tstats_list = []
    wald_list = []

    for i in range(1, len(factors_all) + 1):
        print(f"Calculating for first {i} factors")
        beta = get_beta(factors, i)
        lambdas, r2s = get_lambdas(beta)
        tstats, wald = get_error(lambdas)
        betas.append(beta)
        lambdas_list.append(lambdas)
        r2s_list.append(r2s)
        tstats_list.append(tstats)
        wald_list.append(wald)

    data = {
        "factors": factors,
        "betas": betas,
        "lambdas": lambdas_list,
        "r2s": r2s_list,
        "tstats": tstats_list,
        "wald": wald_list,
    }

    time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirname = f"./output/{start_year}_{end_year}_{freq}_{std_cnt}_{time_now}"
    os.mkdir(dirname)
    os.chdir(dirname)

    with open("./results.pkl", "wb") as f:
        pickle.dump(data, f)


if __name__ == "__main__":
    main()
