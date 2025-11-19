from get_factors import get_factors
from get_beta import get_beta
from get_error import get_error
from draw_fig import draw_continous, draw_scatter
from const import freq, start_year, end_year, std_cnt, factors_all
from datetime import datetime
import pickle
import os


def main():
    time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirname = f"./output/{start_year}_{end_year}_{freq}_{std_cnt}_{time_now}"
    os.mkdir(dirname)
    os.chdir(dirname)

    factors = get_factors()

    betas = []
    sigmas = []

    for i in range(1, len(factors_all) + 1):
        print(f"Calculating for first {i} factors")
        beta = get_beta(factors, i)
        sigma = get_error(beta)
        betas.append(beta)
        sigmas.append(sigma)

    draw_continous(betas[-1])
    draw_scatter(betas[-1])

    data = {
        "factor": factors,
        "beta": betas,
        "sigma_2_lambda": sigmas,
    }

    with open("./results.pkl", "wb") as f:
        pickle.dump(data, f)


if __name__ == "__main__":
    main()
