#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 17:53:55 2026

@author: neurosign
"""

"""Summarise MEG FIF files (header information and quality indicators) to CSV.

Public API::

    from fif_info_table import fif_info_table
    rows = fif_info_table(files, "fif_info.csv")                  # header only, fast
    rows = fif_info_table(files, "fif_info.csv", scan_data=True)  # + signal checks

One row per file. A file that cannot be read gets its message in 'error' and
the other files are still processed. Subject identity fields (name, id,
birthday) are not written.
"""

from .core import COLUMNS, dig_metrics, fif_info, fif_info_table

__all__ = ["COLUMNS", "dig_metrics", "fif_info", "fif_info_table"]
__version__ = "0.1.1"
