# fif-info-table

Summarise MEG FIF files — header information and quality indicators — into a CSV,
one row per file. Built on [MNE-Python](https://mne.tools).

Subject identity fields (name, id, birthday) are never written.

## Install

```bash
pip install fif-info-table
```

From a local checkout:

```bash
pip install .
```

## Use

### As a command

```bash
# header only (fast)
fif-info-table /data/*/meg/*_raw.fif -o fif_info.csv

# read a list of paths, and add signal checks
fif-info-table --list files.txt -o fif_info.csv --scan-data
```

Equivalently, `python -m fif_info_table ...`.

Options:

| option | meaning |
|---|---|
| `files ...` | one or more FIF files |
| `--list FILE` | text file with one path per line (`#` lines ignored) |
| `-o, --out FILE` | output CSV (default `fif_info.csv`) |
| `--scan-data` | also read a stretch of signal for flat/noisy/line checks |
| `--scan-seconds N` | length of the stretch to scan (default 60) |

### From Python

```python
from fif_info_table import fif_info_table

rows = fif_info_table(files, "fif_info.csv")                  # header only, fast
rows = fif_info_table(files, "fif_info.csv", scan_data=True)  # + signal checks
```

A file that cannot be read gets its message in the `error` column; the other
files are still processed.

## What it reports

Recording metadata (system, dates, sampling, filters, gantry/posture), channel
counts, digitisation coverage/uniformity metrics, head position, MaxFilter/SSS
processing history, and — with `--scan-data` — flat/noisy channel counts and
power-line ratios. The digitisation coverage and uniformity definitions are
specific to this tool, not a published standard.

## License

MIT — see [LICENSE](LICENSE).
