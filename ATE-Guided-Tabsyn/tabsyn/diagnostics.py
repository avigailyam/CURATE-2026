# Part of CURATE; added to the TabSyn code base.
"""CSV logger for the per-epoch diagnostics of curate-mode training."""
import csv
import os


class DiagCSVLogger:
    """CSV writer whose header is the keys of the first logged row."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fieldnames = None
        self._writer = None
        self._file = None

    def log(self, row: dict):
        if self._writer is None:
            self._fieldnames = list(row.keys())
            self._file = open(self.path, "w", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            self._writer.writeheader()
        safe_row = {k: row.get(k, "") for k in self._fieldnames}
        self._writer.writerow(safe_row)
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
