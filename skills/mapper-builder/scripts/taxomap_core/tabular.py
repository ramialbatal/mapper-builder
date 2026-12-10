"""Reading and writing tabular / record files (CSV, TSV, JSON, JSONL, XLSX, Parquet, TXT)."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .util import TaxomapError, require

TEXT_SUFFIXES = {".txt", ".text", ".list"}

# CSV fields can legitimately be long (definitions); lift the 128 KB default limit.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # the byte order mark of a UTF-16 file (Excel's "Unicode text")
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")  # every byte is a character in Latin-1, so this cannot fail


def _sniff_delimiter(sample: str, suffix: str) -> str:
    if suffix in {".tsv", ".tab"}:
        return "\t"
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _dig(obj: Any, records_path: str | None) -> Any:
    if not records_path:
        return obj
    for part in records_path.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            raise TaxomapError(f"--records-path '{records_path}': key '{part}' not found.")
    return obj


# "3237 - Animals & Pet Supplies > Live Animals", "A01: Cholera", "0111<TAB>Wheat farming"
_CODED_LINE = re.compile(r"^(\S{1,40}?)(?:\s+[-\u2013\u2014:]\s+|:\s+|\t+)(\S.*)$")


def _text_rows(lines: list[str]) -> list[dict[str, Any]]:
    """One record per non-empty line of a plain-text file.

    Every record has `text` (the whole line). Leading `#` comment lines are
    dropped. When nearly every line looks like "<code> - <name or path>" with
    unique codes, records also get `id` plus `path` (if the names contain a
    " > " or " / " hierarchy) or `label`, so coded lists published as text
    (product category lists, code tables) ingest without a conversion step.
    """
    lines = [line.strip() for line in lines]
    while lines and (not lines[0] or lines[0].startswith("#")):
        lines.pop(0)
    lines = [line for line in lines if line]
    rows: list[dict[str, Any]] = [{"text": line} for line in lines]
    if len(lines) < 3:
        return rows
    matches = [_CODED_LINE.match(line) for line in lines]
    hits = [m for m in matches if m]
    if len(hits) < 0.95 * len(lines) or len({m.group(1) for m in hits}) != len(hits):
        return rows
    names = [m.group(2) for m in hits]
    hierarchical = sum(1 for name in names if " > " in name or " / " in name) >= 0.2 * len(names)
    for row, match in zip(rows, matches):
        if match:
            row["id"] = match.group(1)
            row["path" if hierarchical else "label"] = match.group(2).strip()
    return rows


def fetch_source(source: str | Path, cache_dir: Path) -> Path:
    """Return a local path for a source that may be an http(s) URL.

    Downloads are kept in `cache_dir` under a name derived from the URL, so
    re-running a command does not download again.
    """
    text = str(source)
    if not text.lower().startswith(("http://", "https://")):
        return Path(source)
    import hashlib
    import urllib.error
    import urllib.request
    from urllib.parse import urlparse

    name = Path(urlparse(text).path).name or "download"
    target = cache_dir / f"{hashlib.sha256(text.encode()).hexdigest()[:8]}-{name}"
    if target.is_file() and target.stat().st_size > 0:
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(text, headers={"User-Agent": "taxomap/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(target, "wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        target.unlink(missing_ok=True)
        raise TaxomapError(
            f"Could not download {text}: {getattr(exc, 'reason', exc)}. "
            "Download the file yourself and pass its local path instead."
        ) from None
    return target


def read_records(
    path: str | Path,
    sheet: str | None = None,
    records_path: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read a file into a list of dict records. Format is chosen by file suffix."""
    path = Path(path)
    if not path.is_file():
        raise TaxomapError(f"File not found: {path}")
    suffix = path.suffix.lower()

    if suffix in {".csv", ".tsv", ".tab"}:
        text = _read_text(path).lstrip("\r\n")  # the header is the first line that is not empty
        delimiter = _sniff_delimiter(text[:20000], suffix)
        # newline="" lets the csv module see the line endings itself: a lone CR (old Mac
        # exports) ends a row, and a line break inside a quoted cell stays in the cell.
        reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
        rows = []
        for row in reader:
            rows.append({(k or "").strip(): v for k, v in row.items() if k is not None})
            if limit and len(rows) >= limit:
                break
        return rows

    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for number, line in enumerate(_read_text(path).splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TaxomapError(f"{path}:{number}: invalid JSON line ({exc.msg}).") from exc
            rows.append(value if isinstance(value, dict) else {"text": value})
            if limit and len(rows) >= limit:
                break
        return rows

    if suffix == ".json":
        try:
            payload = json.loads(_read_text(path))
        except json.JSONDecodeError as exc:
            raise TaxomapError(f"{path}: invalid JSON ({exc.msg} at line {exc.lineno}).") from exc
        payload = _dig(payload, records_path)
        if isinstance(payload, dict):
            # {"id1": {...}, "id2": {...}} -> records carrying their key as "id".
            if payload and all(isinstance(v, dict) for v in payload.values()):
                payload = [{"id": key, **value} for key, value in payload.items()]
            else:
                raise TaxomapError(
                    f"{path}: top-level JSON object is not a list of records. "
                    "Pass --records-path dotted.key to point at the list."
                )
        if not isinstance(payload, list):
            raise TaxomapError(f"{path}: expected a JSON list of records.")
        rows = [r if isinstance(r, dict) else {"text": r} for r in payload]
        return rows[:limit] if limit else rows

    if suffix in {".xlsx", ".xlsm"}:
        openpyxl = require("openpyxl", purpose="reading Excel files")
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if sheet and sheet not in book.sheetnames:
            raise TaxomapError(f"Sheet '{sheet}' not found. Sheets: {book.sheetnames}")
        ws = book[sheet] if sheet else book[book.sheetnames[0]]
        iterator = ws.iter_rows(values_only=True)
        header = [str(c).strip() if c is not None else f"col{i}" for i, c in enumerate(next(iterator, []))]
        rows = []
        for values in iterator:
            if values is None or all(v is None for v in values):
                continue
            rows.append({header[i]: values[i] for i in range(min(len(header), len(values)))})
            if limit and len(rows) >= limit:
                break
        return rows

    if suffix == ".parquet":
        pandas = require("pandas", purpose="reading Parquet files")
        frame = pandas.read_parquet(path)
        if limit:
            frame = frame.head(limit)
        return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")  # empty cells as None

    if suffix in TEXT_SUFFIXES:
        rows = _text_rows(_read_text(path).splitlines())
        return rows[:limit] if limit else rows

    raise TaxomapError(
        f"Unsupported file type '{suffix}' for {path}. Supported: .csv .tsv .json .jsonl "
        ".xlsx .parquet .txt. Convert other sources (SQL tables, RDF/SKOS, OBO) to JSONL "
        "first; see references/taxonomy-preparation.md."
    )


def check_columns(path: str | Path, records: list[dict[str, Any]], *columns: str | None) -> None:
    """Fail with the list of real column names when a named column is not in the file."""
    known = {key for record in records for key in record}
    missing = [column for column in columns if column and column not in known]
    if missing:
        raise TaxomapError(f"{path} has no column named {' or '.join(repr(m) for m in missing)}. "
                           f"Its columns: {', '.join(sorted(known)) or 'none (the file is empty)'}.")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    """Write the file whole or not at all: a crash half-way leaves the previous version in place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    os.replace(partial, path)


def write_csv(path: str | Path, records: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(key for record in records for key in record))
    # utf-8-sig so Excel opens accented text correctly.
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({k: ("" if v is None else v) for k, v in record.items()})


def markdown_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    if not rows:
        return "(no rows)"
    columns = columns or list(rows[0].keys())

    def cell(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(cell(row.get(c)) for c in columns) + " |")
    return "\n".join(lines)
