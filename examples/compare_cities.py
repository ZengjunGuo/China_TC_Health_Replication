"""Print one city's historical average and two scenario estimates."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from tc_health import read_cities


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("code", help="Six-digit city code, e.g. 440300 for Shenzhen")
    parser.add_argument("--tables", type=Path, default=Path(__file__).resolve().parents[1] / "release")
    args = parser.parse_args()
    paths = ("figure6_data/city_pressure_and_supply.csv", "figure7_data/city_typology.csv")
    data = pd.concat([read_cities(args.tables / path) for path in paths], ignore_index=True)
    selected = data[data.city_code == args.code]
    if selected.empty:
        parser.error("Unknown city code. See the city list linked in the README.")
    fields = ["city_code", "period", "exposed_65plus", "hospital_loss_cny", "physicians", "profile"]
    print(selected[fields].to_string(index=False, float_format=lambda x: f"{x:,.0f}"))


if __name__ == "__main__":
    main()
