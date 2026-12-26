"""CSV loading: fingerprint, encoding and delimiter handling (SPEC 4.1)."""

from __future__ import annotations

import csv
import hashlib
import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from preflight.errors import DatasetRejected

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
SNIFF_BYTES = 64 * 1024
DELIMITERS = ",;\t|"


@dataclass(frozen=True)
class LoadedCsv:
    """A parsed CSV plus the facts the run receipt needs about how it was read."""

    raw: bytes
    df: pd.DataFrame
    sha256: str
    encoding: str
    delimiter: str
    notes: list[str] = field(default_factory=list)


def load_csv(path: str | Path) -> LoadedCsv:
    """Load a CSV from disk."""
    path = Path(path)
    _check_size(path.stat().st_size)
    return load_csv_bytes(path.read_bytes())


def load_csv_bytes(raw: bytes) -> LoadedCsv:
    """Load a CSV from its raw bytes, as an upload widget supplies them."""
    _check_size(len(raw))
    if b"\x00" in raw:
        raise DatasetRejected("not_csv", "The file contains NUL bytes, so it is not a UTF-8 or latin-1 CSV.")

    text, encoding = _decode(raw)
    if not text.strip():
        raise DatasetRejected("empty_file", "The file is empty.")

    notes: list[str] = []
    if encoding != "utf-8":
        notes.append(f"File is not valid UTF-8; read as {encoding}.")
    delimiter, sniffed = _sniff_delimiter(text)
    if not sniffed:
        notes.append("Delimiter could not be sniffed; defaulted to comma.")

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # index_col=False stops pandas silently using the first column as
            # an index when rows have more fields than the header.
            df = pd.read_csv(io.StringIO(text), sep=delimiter, index_col=False, low_memory=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetRejected("parse_error", f"The CSV could not be parsed: {exc}") from exc
    notes.extend(f"Parser warning: {w.message}" for w in caught)

    return LoadedCsv(
        raw=raw,
        df=df,
        sha256=hashlib.sha256(raw).hexdigest(),
        encoding=encoding,
        delimiter=delimiter,
        notes=notes,
    )


def _check_size(size: int) -> None:
    if size > MAX_UPLOAD_BYTES:
        raise DatasetRejected(
            "file_too_large",
            f"The file is {size / 1024**2:.1f} MB; the limit is {MAX_UPLOAD_BYTES // 1024**2} MB.",
        )


def _decode(raw: bytes) -> tuple[str, str]:
    try:
        return raw.decode("utf-8-sig"), "utf-8"  # -sig also strips a BOM
    except UnicodeDecodeError:
        # latin-1 maps every byte, so this cannot fail.
        return raw.decode("latin-1"), "latin-1"


def _sniff_delimiter(text: str) -> tuple[str, bool]:
    """Return the delimiter and whether it was sniffed (False means defaulted)."""
    sample = text[:SNIFF_BYTES]
    if len(text) > SNIFF_BYTES and "\n" in sample:
        sample = sample[: sample.rindex("\n")]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=DELIMITERS).delimiter
    except csv.Error:
        return ",", False
    # The sniffer can lock on to a character that only occurs inside values.
    if not delimiter or delimiter not in sample.lstrip().split("\n", 1)[0]:
        return ",", False
    return delimiter, True
