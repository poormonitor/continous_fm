# Continuous Fama-MacBeth Analysis

This project implements a Continuous Fama-MacBeth regression framework for financial data. It is designed to process high-frequency stock data (e.g., 15-minute bars), construct financial factors, and perform regression analysis to estimate continuous betas and risk premia (lambdas).

## Features

- **High-Frequency Data Processing**: Efficiently handles large datasets using `polars` and `pyarrow`.
- **Factor Construction**: Includes logic to construct standard financial factors such as SMB (Small Minus Big) and VMG (Value Minus Growth).
- **Beta Estimation**: Calculates continuous betas using Ordinary Least Squares (OLS) regression.
- **Statistical Testing**: Computes R-squared values, t-statistics, and Wald test statistics to evaluate model performance.
- **Visualization**: Provides tools to visualize beta continuity and factor relationships.
- **Parallel Execution**: Utilizes `joblib` for parallel processing to speed up computations.

## Project Structure

- `main.py`: The main entry point that orchestrates the entire analysis pipeline.
- `const.py`: Configuration file for setting constants like data paths, time range, frequency, and factors.
- `read_file.py`: Handles reading and preprocessing of ORC data files.
- `get_factors.py`: Contains logic for calculating factor returns.
- `get_beta.py`: Implements the beta estimation process.
- `get_error.py`: Calculates statistical errors, t-stats, and Wald tests.
- `draw_fig.py`: Functions for generating plots and visualizations.
- `func.py`: General utility functions.
- `stats.py`: Statistical helper functions.

## Dependencies

Run the following command to install them:
```bash
uv sync
```

## Configuration

Modify `const.py` to set the project parameters:

```python
source = "/path/to/your/data/"  # Directory containing ORC data files
start_year = 2006
end_year = 2024
freq = "15m"                    # Data frequency (e.g., "15m", "5m")
factors_all = ["MKT", "SMB", "VMG", "PMO", "MOM"]
njobs = 2                       # Number of parallel jobs
```

## Usage

1.  **Setup Data**: Ensure your financial data is in ORC format and located in the directory specified by `source` in `const.py`.
2.  **Run Analysis**: Execute the main script to start the processing pipeline.

    ```bash
    python main.py
    ```

3.  **Output**: Results will be saved in the `output/` directory. A new folder is created for each run, named with the configuration parameters and timestamp (e.g., `output/2006_2024_15m_2_20251127_101351/`). The results are stored as a pickle file (`results.pkl`).

## Output

The output pickle file contains a dictionary with the following keys:
- `betas`: Estimated beta values.
- `lambdas`: Estimated risk premia.
- `r2s`: R-squared values of the regressions.
- `tstats`: T-statistics for the estimates.
- `wald`: Wald test statistics.

## LICENSE
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.