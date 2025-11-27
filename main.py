from get_beta import get_beta
from get_error import get_lambdas, get_error
from const import freq, start_year, end_year, std_cnt
from datetime import datetime
import pickle
import os


def main():
    betas = get_beta()
    lambdas, r2s = get_lambdas(betas)
    tstats, walds = get_error(lambdas)

    data = {
        "betas": betas,
        "lambdas": lambdas,
        "r2s": r2s,
        "tstats": tstats,
        "wald": walds,
    }

    print("R^2 values:", r2s[-1].mean())

    time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirname = f"./output/{start_year}_{end_year}_{freq}_{std_cnt}_{time_now}"
    os.mkdir(dirname)
    os.chdir(dirname)

    with open("./results.pkl", "wb") as f:
        pickle.dump(data, f)


if __name__ == "__main__":
    main()
