from typing import List

source = "/disk/d3/Data/financial/"
std_cnt = 2
njobs = 2
start_year = 2006
end_year = 2024
freq = "15min"
factors_all = ["MKT", "SMB", "VMG", "PMO", "MOM"]


def get_time_range() -> List[str]:
    names = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            names.append(f"{year}{month:02d}")
    return names
