#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 18:13:55 2026

@author: neurosign
"""

"""Command-line entry point for fif-info-table."""

import argparse

from .core import fif_info_table


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="fif-info-table",
        description="Summarise MEG FIF file headers and quality indicators to a CSV.",
    )
    p.add_argument("files", nargs="*", help="FIF files")
    p.add_argument("--list", help="text file with one path per line")
    p.add_argument("-o", "--out", default="fif_info.csv")
    p.add_argument(
        "--scan-data", action="store_true", help="also read a stretch of data for signal checks"
    )
    p.add_argument("--scan-seconds", type=float, default=60.0)
    a = p.parse_args(argv)
    files = list(a.files)
    if a.list:
        with open(a.list) as fh:
            files += [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    if not files:
        p.error("no files given")
    fif_info_table(files, a.out, scan_data=a.scan_data, scan_seconds=a.scan_seconds)


if __name__ == "__main__":
    main()
