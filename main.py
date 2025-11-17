from get_factors import get_factors
from get_beta import get_beta
from get_error import get_error
from draw_fig import draw_continous, draw_scatter
import pickle


def main():
    factors = get_factors()
    
    print("Factors Head:")
    print(factors.head())

    beta = get_beta(factors)

    print("Beta Head:")
    print(beta.head())

    draw_continous(beta)
    draw_scatter(beta)

    sigma_2_lambda = get_error(beta)

    print("Sigma^2 Lambda:")
    print(sigma_2_lambda)

    data = {
        "factor": factors,
        "beta": beta,
        "sigma_2_lambda": sigma_2_lambda,
    }

    with open("./output/results.pkl", "wb") as f:
        pickle.dump(data, f)


if __name__ == "__main__":
    main()
