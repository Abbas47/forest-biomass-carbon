"""Command line entry points for fetching, preparing, running and plotting."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="Download and verify 1.5 GB of public reference data")
    fetch.add_argument("--output", default="cache/AGBD-Lite-val.h5")
    prepare = sub.add_parser("prepare", help="Extract forest features and fixed spatial partitions")
    prepare.add_argument("--source", default="cache/AGBD-Lite-val.h5")
    prepare.add_argument("--output", default="data")
    run = sub.add_parser("run", help="Train, calibrate, test and render figures")
    run.add_argument("--data", default="data/biomass_features.csv.gz")
    run.add_argument("--results", default="results")
    run.add_argument("--figures", default="assets")
    plot = sub.add_parser("plot", help="Render figures from saved predictions")
    plot.add_argument("--data", default="data/biomass_features.csv.gz")
    plot.add_argument("--results", default="results")
    plot.add_argument("--figures", default="assets")
    args = parser.parse_args()
    if args.command == "fetch":
        from .data import fetch
        fetch(args.output)
    elif args.command == "prepare":
        from .data import prepare
        prepare(args.source, args.output)
    elif args.command == "run":
        from .experiment import run
        run(args.data, args.results, args.figures)
    else:
        from .report import render
        render(args.data, args.results, args.figures)


if __name__ == "__main__":
    main()
