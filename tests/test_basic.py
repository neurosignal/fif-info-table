"""Tests that run without any real FIF data.

These cover the pure helpers and the error-handling contract. They do not test
the MNE-dependent extraction on real recordings — run that against your own
data before a release.
"""

import datetime as dt

import numpy as np
import pytest

import fif_info_table as fit
from fif_info_table.core import _date, _fib_sphere, COLUMNS


def test_version_and_exports():
    assert isinstance(fit.__version__, str)
    assert callable(fit.fif_info_table)
    assert callable(fit.fif_info)


def test_columns_unique():
    assert len(COLUMNS) == len(set(COLUMNS)), "duplicate column names"
    assert COLUMNS[0] == "file"
    assert COLUMNS[-1] == "error"


def test_fib_sphere_on_unit_sphere():
    pts = _fib_sphere(200)
    assert pts.shape == (200, 3)
    norms = np.linalg.norm(pts, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_date_none_and_zero():
    assert _date(None) == ""
    assert _date(0) == ""
    assert _date([-1]) == ""


def test_date_datetime():
    d = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.timezone.utc)
    assert _date(d).startswith("2026-01-02 03:04:05")


def test_date_epoch_seconds():
    assert _date([1609459200]).startswith("2021-01-01")


def test_unreadable_file_is_captured(tmp_path):
    bogus = tmp_path / "does_not_exist_raw.fif"
    rows = fit.fif_info_table([str(bogus)], out_csv=None, verbose=False)
    assert len(rows) == 1
    row = rows[0]
    assert set(row.keys()) == set(COLUMNS)
    assert row["file"] == str(bogus)
    assert row["error"], "error column should be populated for an unreadable file"


def test_csv_is_written(tmp_path):
    bogus = tmp_path / "missing_raw.fif"
    out = tmp_path / "out.csv"
    fit.fif_info_table([str(bogus)], out_csv=str(out), verbose=False)
    assert out.exists()
    header = out.read_text().splitlines()[0]
    assert header.split(",")[0] == "file"


def test_cli_errors_without_files():
    from fif_info_table.cli import main

    with pytest.raises(SystemExit):
        main([])
