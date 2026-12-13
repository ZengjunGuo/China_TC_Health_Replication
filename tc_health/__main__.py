"""Print a city profile or write a CSV to standard output."""

import argparse
import sys

from .datasets_api import PERIODS, cities, city


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", nargs="?", help="City name or administrative code")
    parser.add_argument("--period", choices=PERIODS, help="Select one period")
    parser.add_argument("--csv", action="store_true", help="Export every column")
    args = parser.parse_args()
    try:
        data = city(args.city) if args.city else cities(args.period or "historical")
    except KeyError as exc:
        parser.error(exc.args[0])
    if args.period:
        data = data.loc[data.period == args.period]
    if args.csv:
        data.to_csv(sys.stdout, index=False)
    else:
        show = data[["city", "period", "exposed_65plus", "hospital_loss_cny", "physicians", "profile"]]
        print(show.to_string(index=False, float_format="{:,.0f}".format))


if __name__ == "__main__":
    main()
