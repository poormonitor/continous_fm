from typing import List
from functools import cache

source = "/disk/d3/Data/financial/"
std_cnt = 2
njobs = 2


@cache
def get_time_range() -> List[str]:
    names = []
    for year in range(2006, 2025):
        for month in range(1, 13):
            names.append(f"{year}{month:02d}")
    return names
