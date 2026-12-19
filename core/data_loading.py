"""Validated, cached CSV loading shared by dashboard pages."""

from pathlib import Path

import pandas as pd
import streamlit as st

from .config import DATA_DIR
from .data_contracts import ARTIFACT_CONTRACTS, DATASET_CONTRACTS, DataContractError


def _contract(dataset: str):
    try:
        return DATASET_CONTRACTS[dataset]
    except KeyError as exc:
        raise DataContractError(f"Dataset '{dataset}' belum memiliki kontrak schema.") from exc


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_text: str, modified_ns: int, file_size: int,
                     selected_columns: tuple[str, ...] | None):
    path = Path(path_text)
    try:
        return pd.read_csv(path, usecols=list(selected_columns) if selected_columns else None,
                           encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataContractError(f"Gagal membaca file data '{path.name}': {exc}") from exc


def load_dataset(dataset: str, *, columns=None, required_columns=()) -> pd.DataFrame:
    """Load a registered CSV after checking its required and requested columns.

    ``columns`` limits the returned frame for callers that only need a subset.
    ``required_columns`` adds page-specific requirements to the dataset contract.
    Source files are opened read-only and are never rewritten.
    """
    contract = _contract(dataset)
    path = DATA_DIR / contract.filename
    if not path.is_file():
        raise DataContractError(f"File data '{contract.filename}' tidak ditemukan di folder data/.")

    stat = path.stat()
    requested = tuple(dict.fromkeys(columns or ()))
    required = set(contract.required_columns) | set(required_columns) | set(requested)
    try:
        header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataContractError(f"Header file data '{contract.filename}' tidak dapat dibaca: {exc}") from exc

    missing = sorted(required - set(header))
    if missing:
        raise DataContractError(
            f"File '{contract.filename}' tidak memenuhi kontrak; kolom wajib tidak ditemukan: "
            + ", ".join(missing)
        )
    frame = _read_csv_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size, requested or None)
    selected = set(frame.columns)
    expected_numeric = contract.numeric_columns & selected
    non_numeric = sorted(c for c in expected_numeric if not pd.api.types.is_numeric_dtype(frame[c]))
    if non_numeric:
        raise DataContractError(
            f"File '{contract.filename}' memiliki tipe non-numerik pada kolom: " + ", ".join(non_numeric)
        )
    return frame


def dataset_revision(dataset: str) -> tuple[str, int, int]:
    """Return a lightweight file revision token for caches of derived datasets."""
    contract = _contract(dataset)
    path = DATA_DIR / contract.filename
    if not path.is_file():
        raise DataContractError(f"File data '{contract.filename}' tidak ditemukan di folder data/.")
    stat = path.stat()
    return contract.filename, stat.st_mtime_ns, stat.st_size


@st.cache_resource(show_spinner=False)
def _load_joblib_cached(path_text: str, modified_ns: int, file_size: int):
    path = Path(path_text)
    try:
        import joblib
        return joblib.load(path)
    except Exception as exc:
        raise DataContractError(f"Artefak model '{path.name}' gagal dimuat: {exc}") from exc


def load_model_artifact(artifact: str):
    """Load a registered local model artifact with file-revision-aware caching."""
    try:
        contract = ARTIFACT_CONTRACTS[artifact]
    except KeyError as exc:
        raise DataContractError(f"Artefak '{artifact}' belum memiliki kontrak pemuatan.") from exc

    selected = None
    for pattern in contract.patterns:
        matches = sorted(DATA_DIR.glob(pattern))
        if matches:
            selected = matches[-1]
            break
    if selected is None:
        patterns = ", ".join(contract.patterns)
        raise DataContractError(f"Artefak model tidak ditemukan di folder data/: {patterns}.")

    stat = selected.stat()
    return _load_joblib_cached(str(selected.resolve()), stat.st_mtime_ns, stat.st_size)


def validate_dataset(dataset: str) -> dict:
    """Return a read-only schema report without loading CSV rows."""
    contract = _contract(dataset)
    path = DATA_DIR / contract.filename
    if not path.is_file():
        raise DataContractError(f"File data '{contract.filename}' tidak ditemukan di folder data/.")
    try:
        columns = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataContractError(f"Header file data '{contract.filename}' tidak dapat dibaca: {exc}") from exc
    missing = sorted(contract.required_columns - set(columns))
    return {
        "dataset": dataset,
        "filename": contract.filename,
        "columns": len(columns),
        "required_columns_present": not missing,
        "missing_columns": missing,
        "grain": contract.grain,
        "key_columns": list(contract.key_columns),
        "numeric_columns": sorted(contract.numeric_columns),
        "notes": contract.notes,
    }

