import os
import json
import uuid
import shutil
import re
import fnmatch
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from app.core.config import (
    DATA_DIR,
    STORAGE_DIR,
    DATASETS_DIR,
    ALLOWED_DATA_EXTENSIONS,
    MAX_UPLOAD_SIZE,
    resolve_storage_path
)
from app.core.security import extract_zip_safely, resolve_safe_path, SecurityError
from app.core.database import get_db_connection
from datetime import datetime, timezone


class DatasetNotFoundError(ValueError):
    """Raised when a requested dataset record does not exist in SQLite."""


class DataManager:
    _COMMA_DECIMAL_RX = re.compile(r"^\s*[+-]?\d+,\d+(?:[eE][+-]?\d+)?\s*$")

    @staticmethod
    def _normalize_comma_decimals_series(s: pd.Series) -> pd.Series:
        """
        Converts European/Turkish numeric comma decimals (e.g. '1,25' -> '1.25')
        ONLY on non-null string entries matching a numeric-comma pattern,
        preserving NaN/None and non-numeric text values untouched.
        """
        if pd.api.types.is_numeric_dtype(s):
            return s
        non_null_mask = s.notna()
        if not non_null_mask.any():
            return s
        res = s.copy()
        sub = res.loc[non_null_mask]
        str_mask = sub.map(lambda v: isinstance(v, str) and bool(DataManager._COMMA_DECIMAL_RX.match(v)))
        if str_mask.any():
            idx = sub.index[str_mask]
            res.loc[idx] = res.loc[idx].map(lambda v: v.strip().replace(",", ".", 1))
        return res

    @staticmethod
    def _to_numeric_with_comma_decimal(s: pd.Series) -> pd.Series:
        """Converts a Series to numeric floats while safely handling comma decimals and +/-inf."""
        cleaned = DataManager._normalize_comma_decimals_series(s)
        num_s = pd.to_numeric(cleaned, errors="coerce")
        return num_s.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _impute_numeric_series(s: pd.Series, missing_strategy: Optional[str] = "zero") -> pd.Series:
        """Converts a Series to finite numeric values according to missing_strategy."""
        num_s = DataManager._to_numeric_with_comma_decimal(s)
        strat = (missing_strategy or "zero").lower()
        if strat == "mean":
            col_mean = num_s.mean()
            num_s = num_s.fillna(col_mean).fillna(0.0)
        elif strat == "ffill":
            num_s = num_s.ffill().bfill().fillna(0.0)
        else:
            num_s = num_s.fillna(0.0)
        return num_s

    @staticmethod
    def _parse_exclude_cols(exclude_cols: Optional[Union[List[str], str]]) -> List[str]:
        """Parses exclude_cols from JSON string, comma-separated string, or list."""
        if exclude_cols is None:
            return []
        if isinstance(exclude_cols, str):
            s = exclude_cols.strip()
            if not s:
                return []
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(c).strip() for c in parsed if str(c).strip()]
            except Exception:
                pass
            return [c.strip() for c in s.split(",") if c.strip()]
        return [str(c).strip() for c in exclude_cols if str(c).strip()]

    @staticmethod
    def _parse_column_splits(
        column_splits: Optional[Union[str, List[Dict[str, Any]]]]
    ) -> List[Dict[str, Any]]:
        """Parses column_splits from JSON string or list of rule dicts."""
        if column_splits is None:
            return []
        if isinstance(column_splits, str):
            s = column_splits.strip()
            if not s:
                return []
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [r for r in parsed if isinstance(r, dict)]
                if isinstance(parsed, dict):
                    return [parsed]
            except Exception:
                return []
            return []
        if isinstance(column_splits, list):
            return [r for r in column_splits if isinstance(r, dict)]
        if isinstance(column_splits, dict):
            return [column_splits]
        return []

    @staticmethod
    def _resolve_column_splits_aliases(
        column_splits: List[Dict[str, Any]],
        alias_map: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        """Resolves source_col names in split rules through alias_map (e.g. '0' <-> 'sample_0')."""
        if not column_splits:
            return []
        resolved: List[Dict[str, Any]] = []
        for rule in column_splits:
            r_copy = dict(rule)
            src = r_copy.get("source_col")
            if src is not None:
                src_str = str(src)
                r_copy["source_col"] = alias_map.get(src_str, src_str)
            resolved.append(r_copy)
        return resolved

    @staticmethod
    def apply_column_splits(
        df: pd.DataFrame,
        column_splits: Optional[Union[str, List[Dict[str, Any]]]]
    ) -> Tuple[pd.DataFrame, List[str], List[str]]:
        """
        Splits delimited text columns into multiple new columns while strictly preserving
        row index and length. Returns (updated_df, created_col_names, export_only_created_cols).
        """
        rules = DataManager._parse_column_splits(column_splits)
        updated_df = df.copy()
        if not rules:
            return updated_df, [], []

        created_col_names: List[str] = []
        export_only_created_cols: List[str] = []
        num_rx = re.compile(r"-?\d+(?:\.\d+)?")

        for rule in rules:
            raw_source = rule.get("source_col")
            if raw_source is None:
                continue
            source_col = str(raw_source)
            if source_col not in updated_df.columns:
                continue

            raw_targets = rule.get("targets")
            targets: List[Dict[str, Any]] = []
            if isinstance(raw_targets, list) and raw_targets:
                for t in raw_targets:
                    if isinstance(t, dict):
                        targets.append(t)
                    elif t is not None:
                        targets.append({"name": str(t)})
            elif isinstance(rule.get("new_columns"), list) and rule.get("new_columns"):
                for nc in rule["new_columns"]:
                    if isinstance(nc, dict):
                        targets.append(nc)
                    elif nc is not None:
                        targets.append({"name": str(nc)})

            if not targets:
                continue

            raw_delim = rule.get("delimiter", "_")
            delimiter = "_" if raw_delim is None else str(raw_delim)
            use_regex = bool(rule.get("use_regex", False))
            keep_source = bool(rule.get("keep_source", True))
            export_only = bool(rule.get("export_only", True))

            compiled_rx = None
            if use_regex and delimiter != "":
                try:
                    compiled_rx = re.compile(delimiter)
                except re.error as exc:
                    raise ValueError(f"Invalid split regex '{delimiter}': {exc}") from exc

            per_target_values: List[List[str]] = [[] for _ in targets]
            for val in updated_df[source_col].tolist():
                if val is None or pd.isna(val):
                    for idx in range(len(targets)):
                        per_target_values[idx].append("")
                    continue

                text = str(val).strip()
                if compiled_rx is not None:
                    parts = compiled_rx.split(text)
                elif delimiter != "":
                    parts = text.split(delimiter)
                else:
                    parts = [text]

                for idx, t_cfg in enumerate(targets):
                    part_val = parts[idx].strip() if idx < len(parts) else ""
                    strip_prefix = str(t_cfg.get("strip_prefix") or "")
                    if strip_prefix and part_val.startswith(strip_prefix):
                        part_val = part_val[len(strip_prefix):].strip()
                    strip_suffix = str(t_cfg.get("strip_suffix") or "")
                    if strip_suffix and part_val.endswith(strip_suffix):
                        part_val = part_val[:len(part_val) - len(strip_suffix)].strip()
                    if t_cfg.get("extract_number"):
                        match = num_rx.search(part_val)
                        part_val = match.group(0) if match else ""
                    per_target_values[idx].append(part_val)

            col_list = [str(c) for c in updated_df.columns]
            insert_pos = col_list.index(source_col) + 1 if source_col in col_list else len(col_list)
            existing_cols = set(col_list)
            replaced_source_in_place = False

            for idx, t_cfg in enumerate(targets):
                base_name = str(t_cfg.get("name") or "").strip()
                if not base_name:
                    continue

                target_name = base_name
                if target_name == source_col and not keep_source and not replaced_source_in_place:
                    updated_df[source_col] = pd.Series(
                        per_target_values[idx], index=updated_df.index, dtype=object
                    )
                    replaced_source_in_place = True
                else:
                    if target_name in existing_cols:
                        suffix_k = 1
                        while f"{target_name}_{suffix_k}" in existing_cols:
                            suffix_k += 1
                        target_name = f"{target_name}_{suffix_k}"
                    existing_cols.add(target_name)
                    col_series = pd.Series(
                        per_target_values[idx], index=updated_df.index, dtype=object
                    )
                    pos = min(insert_pos, len(updated_df.columns))
                    updated_df.insert(pos, target_name, col_series)
                    insert_pos += 1

                if target_name not in created_col_names:
                    created_col_names.append(target_name)
                if export_only and target_name not in export_only_created_cols:
                    export_only_created_cols.append(target_name)

            if not keep_source and not replaced_source_in_place and source_col in updated_df.columns:
                updated_df = updated_df.drop(columns=[source_col])

        return updated_df, created_col_names, export_only_created_cols

    @staticmethod
    def _read_bin_array(file_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
        """Reads a flat float32 .bin signal file or raises a clear error on invalid layout."""
        file_size = file_path.stat().st_size
        if file_size == 0:
            raise ValueError(f"Binary file '{file_path.name}' is empty.")
        if file_size % 4 != 0:
            raise ValueError(
                f"Unsupported .bin file '{file_path.name}': byte size ({file_size}) is not divisible by 4 (float32). "
                "Please convert to .npy, .npz, or .csv."
            )
        arr = np.fromfile(str(file_path), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        cols = [f"sample_{i}" for i in range(arr.shape[1])]
        return arr.astype(np.float32), None, cols

    @staticmethod
    def _read_json_dataframe(file_path: Path, encoding: str = "utf-8") -> pd.DataFrame:
        """Reads a .json or .jsonl file into a DataFrame with stringified column names."""
        ext = file_path.suffix.lower()
        if ext == ".jsonl":
            try:
                df = pd.read_json(str(file_path), lines=True, encoding=encoding)
            except Exception as e:
                records = []
                with open(file_path, "r", encoding=encoding, errors="replace") as f:
                    for line in f:
                        line_s = line.strip()
                        if line_s:
                            records.append(json.loads(line_s))
                if not records:
                    raise ValueError(f"JSONL file '{file_path.name}' contains no records.") from e
                df = pd.DataFrame(records)
        else:
            try:
                df = pd.read_json(str(file_path), encoding=encoding)
            except Exception:
                with open(file_path, "r", encoding=encoding, errors="replace") as f:
                    obj = json.load(f)
                if isinstance(obj, list):
                    if obj and all(isinstance(item, dict) for item in obj):
                        df = pd.DataFrame(obj)
                    elif obj and all(isinstance(item, (list, tuple)) for item in obj):
                        df = pd.DataFrame(obj)
                    else:
                        df = pd.DataFrame({"value": obj})
                elif isinstance(obj, dict):
                    data_key = next(
                        (k for k in ("data", "signals", "X", "x", "rows") if k in obj and isinstance(obj[k], list)),
                        None,
                    )
                    if data_key is not None:
                        df = pd.DataFrame(obj[data_key])
                        label_key = next(
                            (k for k in ("labels", "y", "label") if k in obj and isinstance(obj[k], list)),
                            None,
                        )
                        if label_key is not None and len(obj[label_key]) == len(df) and "label" not in [str(c) for c in df.columns]:
                            df["label"] = obj[label_key]
                    else:
                        try:
                            df = pd.DataFrame(obj)
                        except Exception:
                            df = pd.DataFrame([obj])
                else:
                    raise ValueError(f"Unsupported JSON structure in '{file_path.name}'")
        df.columns = [str(c) for c in df.columns]
        return df

    @staticmethod
    def _read_delimited_dataframe(
        file_path: Path,
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8"
    ) -> pd.DataFrame:
        """Reads CSV/TXT/TSV into a DataFrame with stringified column names."""
        if delimiter == "auto" or not delimiter:
            delimiter = DataManager.detect_delimiter(file_path)
        header_param = 0 if has_header else None
        sep = delimiter if delimiter != "\\t" else "\t"
        try:
            df = pd.read_csv(str(file_path), sep=sep, header=header_param, encoding=encoding, engine="c")
        except Exception:
            try:
                df = pd.read_csv(str(file_path), sep=sep, header=header_param, encoding=encoding, engine="python")
            except Exception:
                df = pd.read_csv(str(file_path), sep=None, header=header_param, encoding=encoding, engine="python")

        if df.shape[1] == 1 and delimiter == ",":
            alt_delim = DataManager.detect_delimiter(file_path)
            if alt_delim != ",":
                try:
                    df_alt = pd.read_csv(str(file_path), sep=alt_delim, header=header_param, encoding=encoding, engine="python")
                    if df_alt.shape[1] > 1:
                        df = df_alt
                except Exception:
                    pass

        df.columns = [str(c) for c in df.columns]
        return df

    @staticmethod
    def _read_tabular_dataframe(
        file_path: Path,
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8"
    ) -> pd.DataFrame:
        """Dispatches tabular file reading across JSON, JSONL, CSV, TXT, and TSV."""
        ext = file_path.suffix.lower()
        if ext in (".json", ".jsonl"):
            return DataManager._read_json_dataframe(file_path, encoding=encoding)
        return DataManager._read_delimited_dataframe(
            file_path, delimiter=delimiter, has_header=has_header, encoding=encoding
        )

    @staticmethod
    def detect_delimiter(file_path: Path, sample_bytes: int = 16384) -> str:
        """
        Auto-detects the delimiter among ',', ';', '\t', '|' in a text/CSV file.
        Particularly important for Turkish/European files where semicolon is standard.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                sample = f.read(sample_bytes)
            lines = [l.strip() for l in sample.splitlines() if l.strip() and not l.strip().startswith("#")]
            if lines:
                l0 = lines[0]
                counts = {
                    ",": l0.count(","),
                    ";": l0.count(";"),
                    "\t": l0.count("\t"),
                    "|": l0.count("|"),
                }
                best = max(counts, key=counts.get)
                if counts[best] > 0:
                    return best
        except Exception:
            pass
        return ","

    @staticmethod
    def detect_has_header(file_path: Path, delimiter: str = ",") -> bool:
        """
        Detects whether row 0 contains text headers while subsequent rows contain numbers.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")][:6]
            if len(lines) >= 2:
                row0 = lines[0].split(delimiter)
                row1 = lines[1].split(delimiter)
                def is_num(val: str) -> bool:
                    try:
                        float(val.strip().replace(",", "."))
                        return True
                    except ValueError:
                        return False
                r0_nums = sum(1 for v in row0 if is_num(v))
                r1_nums = sum(1 for v in row1 if is_num(v))
                if r1_nums > len(row1) * 0.5 and r0_nums < len(row0) * 0.5:
                    return True
        except Exception:
            pass
        return False

    @staticmethod
    def analyze_file_format(file_path: Path) -> Dict[str, Any]:
        """
        Analyzes a CSV/TXT/TSV file to determine delimiter, headers, and signal orientation.
        """
        delim = DataManager.detect_delimiter(file_path)
        has_hdr = DataManager.detect_has_header(file_path, delimiter=delim)
        try:
            header_param = 0 if has_hdr else None
            df = pd.read_csv(file_path, sep=delim, header=header_param, nrows=20, engine="python")
            total_cols = int(df.shape[1])
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                approx_rows = sum(1 for _ in f) - (1 if has_hdr else 0)
            is_1d = (total_cols == 1 and approx_rows > 10) or (total_cols == 2 and approx_rows > 50)
            return {
                "detected_delimiter": delim,
                "detected_has_header": has_hdr,
                "approx_rows": max(0, approx_rows),
                "col_count": total_cols,
                "is_1d_continuous": is_1d
            }
        except Exception:
            return {
                "detected_delimiter": delim,
                "detected_has_header": has_hdr,
                "approx_rows": 0,
                "col_count": 0,
                "is_1d_continuous": False
            }

    @staticmethod
    def resolve_sequence_columns(all_columns: List[str], pattern: str) -> List[str]:
        """
        Resolves column names from pattern.
        Supports:
        - Comma-separated lists: e.g. "s1, s2, s3"
        - Wildcard patterns: e.g. "s*", "sig_*"
        - Range patterns: e.g. "s1-s100", "sample_0-sample_511", "sig1-sig10"
        - Index ranges: e.g. "0-511" (matches columns named '0'..'511' or 0-based indices in all_columns)
        - Regexes: e.g. "^s\\d+$"
        - Direct column names
        Maintains sequential order and returns only columns that match or exist.
        """
        if not pattern or not isinstance(pattern, str):
            return []
        p = pattern.strip()
        if not p:
            return []

        # 1. Comma-separated list
        if "," in p:
            parts = [part.strip() for part in p.split(",") if part.strip()]
            results: List[str] = []
            for part in parts:
                matched = DataManager.resolve_sequence_columns(all_columns, part)
                for m in matched:
                    if m not in results:
                        results.append(m)
            return results

        # 2. Range patterns like s1-s100, sample_0-sample_511, ch1_0-ch1_15, or index range 0-511
        range_match = re.match(r"^([a-zA-Z0-9_]*?)(\d+)\s*-\s*([a-zA-Z0-9_]*?)(\d+)$", p)
        if range_match:
            pfx1, start_str, pfx2, end_str = range_match.groups()
            start_num = int(start_str)
            end_num = int(end_str)
            if start_num > end_num:
                start_num, end_num = end_num, start_num

            # Case: no prefix (e.g. "0-511")
            if not pfx1 and (not pfx2 or pfx2 == pfx1):
                name_set = set(str(c) for c in all_columns)
                num_named = [str(i) for i in range(start_num, end_num + 1) if str(i) in name_set]
                if len(num_named) == (end_num - start_num + 1):
                    return num_named
                if 0 <= start_num < len(all_columns):
                    idx_end = min(len(all_columns), end_num + 1)
                    return [str(c) for c in all_columns[start_num:idx_end]]
                if num_named:
                    return num_named

            # Case: prefix specified (e.g. "s1-s100" or "sample_0-sample_511")
            prefix = pfx1 if (not pfx2 or pfx2 == pfx1) else pfx1
            col_rx = re.compile(rf"^{re.escape(prefix)}(\d+)$")
            matched_items = []
            for col in all_columns:
                m = col_rx.match(str(col))
                if m:
                    num = int(m.group(1))
                    if start_num <= num <= end_num:
                        matched_items.append((num, str(col)))
            if matched_items:
                matched_items.sort(key=lambda x: x[0])
                return [c for _, c in matched_items]

            # Fallback for exact generated names
            generated = [f"{prefix}{i}" for i in range(start_num, end_num + 1)]
            found = [c for c in generated if c in all_columns]
            if found:
                return found

        # 3. Regex pattern (starts with ^, ends with $, contains \\d or regex operators)
        if p.startswith("^") or p.endswith("$") or "\\d" in p or (any(c in p for c in ("+", "[", "]", "(", ")")) and not any(c in p for c in ("*", "?"))):
            try:
                rx = re.compile(p)
                return [str(col) for col in all_columns if rx.search(str(col))]
            except re.error:
                pass

        # 4. Wildcard pattern (e.g. "s*", "sig_*")
        if "*" in p or "?" in p:
            matched = [str(col) for col in all_columns if fnmatch.fnmatchcase(str(col), p)]
            if matched:
                return matched
            return [str(col) for col in all_columns if fnmatch.fnmatch(str(col).lower(), p.lower())]

        # 5. Exact match in all_columns
        if p in all_columns:
            return [p]
        for col in all_columns:
            if str(col).lower() == p.lower():
                return [str(col)]

        return []

    @staticmethod
    def detect_sequence_groups(all_columns: List[str]) -> List[Dict[str, Any]]:
        """
        Auto-detects sequential prefix families in all_columns
        (e.g. s0..s511, a_0..a_511, dvdt_0..dvdt_511, ch1_0..ch1_100, 0..511).
        Supports interleaved columns and contiguous or monotonically increasing suffixes.
        For each detected group with count >= 3, returns dict with name, channel_name, prefix, pattern, columns, count.
        """
        if not all_columns or len(all_columns) < 3:
            return []

        rx_prefix = re.compile(r"^(([a-zA-Z_][a-zA-Z0-9_]*?)_?)(\d+)$")
        rx_numeric = re.compile(r"^(\d+)$")

        prefix_groups: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}

        for col in all_columns:
            col_str = str(col)
            m = rx_prefix.match(col_str)
            if m:
                raw_prefix = m.group(1)
                clean_prefix = m.group(2).rstrip("_") or "seq"
                num_suffix = int(m.group(3))
                key = (raw_prefix, clean_prefix)
                if key not in prefix_groups:
                    prefix_groups[key] = []
                prefix_groups[key].append((col_str, num_suffix))
            else:
                m_num = rx_numeric.match(col_str)
                if m_num:
                    raw_prefix = ""
                    clean_prefix = "indexed"
                    num_suffix = int(m_num.group(1))
                    key = (raw_prefix, clean_prefix)
                    if key not in prefix_groups:
                        prefix_groups[key] = []
                    prefix_groups[key].append((col_str, num_suffix))

        groups: List[Dict[str, Any]] = []
        for (raw_prefix, clean_prefix), items in prefix_groups.items():
            items_sorted = sorted(items, key=lambda x: x[1])
            seen = set()
            col_run: List[str] = []
            for col_name, _ in items_sorted:
                if col_name not in seen:
                    seen.add(col_name)
                    col_run.append(col_name)

            if len(col_run) >= 3:
                pattern = f"{col_run[0]}-{col_run[-1]}"
                groups.append({
                    "name": f"channel_{clean_prefix}",
                    "channel_name": clean_prefix,
                    "prefix": raw_prefix,
                    "pattern": pattern,
                    "columns": col_run,
                    "count": len(col_run)
                })

        return groups


    @staticmethod
    def scan_data_mount(subpath: str = "") -> List[Dict[str, Any]]:
        """
        Safely scans the mounted /data folder, returning list of valid files and folders.
        Prevents traversal outside of DATA_DIR.
        """
        target_dir = resolve_safe_path(DATA_DIR, subpath)
        if not target_dir.exists() or not target_dir.is_dir():
            return []

        items = []
        for entry in os.scandir(target_dir):
            try:
                stat = entry.stat()
                is_dir = entry.is_dir()
                ext = Path(entry.name).suffix.lower()

                if is_dir or ext in ALLOWED_DATA_EXTENSIONS or ext == ".zip":
                    rel_path = str(Path(entry.path).relative_to(DATA_DIR))
                    items.append({
                        "name": entry.name,
                        "rel_path": rel_path,
                        "is_dir": is_dir,
                        "size_bytes": stat.st_size if not is_dir else 0,
                        "extension": ext if not is_dir else ""
                    })
            except Exception:
                continue

        # Sort: directories first, then alphabetical
        items.sort(key=lambda x: (not x["is_dir"], x["name"].lower()))
        return items

    @staticmethod
    def handle_zip_upload(zip_file_path: Path, project_id: str) -> List[Dict[str, Any]]:
        """
        Extracts ZIP file safely into a project-specific extraction folder.
        """
        extract_dir = DATASETS_DIR / project_id / "extracted" / zip_file_path.stem
        extracted_info = extract_zip_safely(zip_file_path, extract_dir)
        return extracted_info

    @staticmethod
    def load_raw_data(
        file_path: Path,
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8",
        label_col: Optional[str] = None,
        exclude_cols: Optional[Union[List[str], str]] = None,
        transpose: bool = False,
        missing_strategy: Optional[str] = "zero",
        return_row_mask: bool = False
    ):
        """
        Loads data from CSV, TXT, TSV, JSON, JSONL, NPY, or NPZ into numpy arrays.
        Supports auto-detecting delimiters, comma decimals, excluding non-signal columns,
        extracting label columns, and transposing 1D continuous signals.
        Returns:
            X: 2D numpy array of float32 features/signals (num_samples, seq_len)
            y: 1D numpy array of labels (if label_col is specified and present), else None
            columns: list of feature column names
            (optional) kept_indices: 1D int array of original row indices kept when return_row_mask=True
        """
        ext = file_path.suffix.lower()

        if ext in (".npy", ".npz", ".bin"):
            if ext == ".bin":
                out_data, labels, cols = DataManager._read_bin_array(file_path)
                if return_row_mask:
                    return out_data, labels, cols, np.arange(out_data.shape[0], dtype=int)
                return out_data, labels, cols
            elif ext == ".npy":
                data = np.load(str(file_path), allow_pickle=False)
                if data.ndim == 1:
                    data = data.reshape(1, -1)
                labels = None
                cols = [f"sample_{i}" for i in range(data.shape[1])]
                out_data = data.astype(np.float32)
                if return_row_mask:
                    return out_data, labels, cols, np.arange(out_data.shape[0], dtype=int)
                return out_data, labels, cols
            else:
                with np.load(str(file_path), allow_pickle=False) as npz:
                    keys = list(npz.keys())
                    keys_lower = {k.lower(): k for k in keys}
                    data_key = next(
                        (keys_lower[cand] for cand in ("x_seq", "data", "x", "signals") if cand in keys_lower),
                        keys[0],
                    )
                    data = npz[data_key]
                    if data.ndim == 1:
                        data = data.reshape(1, -1)
                    labels = None
                    if "y" in keys or "labels" in keys:
                        l_key = "y" if "y" in keys else "labels"
                        labels = npz[l_key]
                    cols = [f"sample_{i}" for i in range(data.shape[1])]
                    out_data = data.astype(np.float32)
                    if return_row_mask:
                        return out_data, labels, cols, np.arange(out_data.shape[0], dtype=int)
                    return out_data, labels, cols

        df = DataManager._read_tabular_dataframe(
            file_path, delimiter=delimiter, has_header=has_header, encoding=encoding
        )
        return DataManager._process_tabular_df_to_raw(
            df,
            has_header=has_header,
            label_col=label_col,
            exclude_cols=exclude_cols,
            transpose=transpose,
            missing_strategy=missing_strategy,
            return_row_mask=return_row_mask
        )

    @staticmethod
    def _process_tabular_df_to_raw(
        df: pd.DataFrame,
        has_header: bool = False,
        label_col: Optional[str] = None,
        exclude_cols: Optional[Union[List[str], str]] = None,
        transpose: bool = False,
        missing_strategy: Optional[str] = "zero",
        return_row_mask: bool = False
    ):
        """Converts an already-loaded tabular DataFrame into numeric raw arrays with optional row mask."""
        df = df.copy()
        df.columns = [str(c) for c in df.columns]

        labels = None
        # Handle label column extraction if specified
        if label_col is not None and str(label_col).strip() != "":
            target_col = None
            l_str = str(label_col).strip()
            if l_str in df.columns:
                target_col = l_str
            elif l_str.isdigit() and int(l_str) < len(df.columns):
                target_col = df.columns[int(l_str)]
            elif not has_header and l_str.startswith("sample_") and l_str[7:].isdigit():
                idx_cand = l_str[7:]
                if idx_cand in df.columns:
                    target_col = idx_cand

            if target_col is not None:
                raw_l = df[target_col].to_numpy()
                if raw_l.dtype == object or not (
                    np.issubdtype(raw_l.dtype, np.number)
                    or np.issubdtype(raw_l.dtype, np.bool_)
                    or np.issubdtype(raw_l.dtype, np.str_)
                ):
                    labels = np.array(["" if pd.isna(v) else str(v) for v in raw_l.tolist()], dtype=str)
                else:
                    labels = raw_l
                df = df.drop(columns=[target_col])

        # Handle exclusion of unwanted columns (e.g. ID, index, timestamps)
        if exclude_cols is not None:
            exclude_list = DataManager._parse_exclude_cols(exclude_cols)
            drop_targets = []
            for ec_str in exclude_list:
                if ec_str in df.columns:
                    drop_targets.append(ec_str)
                elif ec_str.isdigit() and int(ec_str) < len(df.columns):
                    drop_targets.append(df.columns[int(ec_str)])
                elif not has_header and ec_str.startswith("sample_") and ec_str[7:].isdigit():
                    idx_cand = ec_str[7:]
                    if idx_cand in df.columns:
                        drop_targets.append(idx_cand)
            if drop_targets:
                df = df.drop(columns=list(set(drop_targets)))

        # Convert comma decimals to dot decimals in non-null text entries only
        for col in df.columns:
            df[col] = DataManager._normalize_comma_decimals_series(df[col])

        # Convert remaining data to numeric
        numeric_df = df.apply(pd.to_numeric, errors="coerce")
        kept_indices = np.arange(len(df), dtype=int)

        # Handle missing values according to strategy
        if missing_strategy == "drop":
            valid_mask = (~numeric_df.isna().any(axis=1)).to_numpy()
            kept_indices = kept_indices[valid_mask]
            if labels is not None and len(labels) == len(valid_mask):
                labels = labels[valid_mask]
            numeric_df = numeric_df.iloc[valid_mask].reset_index(drop=True)
            df = df.iloc[valid_mask].reset_index(drop=True)
        elif missing_strategy == "mean":
            numeric_df = numeric_df.fillna(numeric_df.mean())
        elif missing_strategy == "ffill":
            numeric_df = numeric_df.ffill().bfill()

        cols = [str(c) for c in df.columns]
        # Auto-detect if row 0 was accidentally read as data instead of column headers
        if len(numeric_df) > 1:
            r0_nan_ratio = float(numeric_df.iloc[0].isna().mean())
            r1_nan_ratio = float(numeric_df.iloc[1].isna().mean())
            if r0_nan_ratio > 0.6 and r1_nan_ratio < 0.3:
                cols = [str(c) for c in df.iloc[0]]
                df = df.iloc[1:].reset_index(drop=True)
                kept_indices = kept_indices[1:]
                if labels is not None and len(labels) == len(kept_indices) + 1:
                    labels = labels[1:]
                numeric_df = df.apply(pd.to_numeric, errors="coerce")
                if missing_strategy == "drop":
                    valid_mask2 = (~numeric_df.isna().any(axis=1)).to_numpy()
                    kept_indices = kept_indices[valid_mask2]
                    if labels is not None and len(labels) == len(valid_mask2):
                        labels = labels[valid_mask2]
                    numeric_df = numeric_df.iloc[valid_mask2].reset_index(drop=True)

        data = numeric_df.to_numpy(dtype=np.float32)

        # Transpose if requested (e.g., single continuous 1D signal oriented in a column)
        if transpose or (data.ndim == 2 and data.shape[1] == 1 and data.shape[0] > 10):
            data = data.T
            cols = [f"sample_{i}" for i in range(data.shape[1])]
            kept_indices = np.arange(data.shape[0], dtype=int)
        elif not cols or len(cols) != (data.shape[1] if data.ndim > 1 else len(data)):
            cols = [str(c) for c in df.columns]

        # Guarantee 2D array
        if data.ndim == 1:
            data = data.reshape(1, -1)

        # Ensure all data values are finite floats
        data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if return_row_mask:
            return data, labels, cols, kept_indices
        return data, labels, cols

    @staticmethod
    def register_dataset(
        project_id: str,
        name: str,
        source_path: Path,
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8",
        label_col: Optional[str] = None,
        exclude_cols: Optional[Union[List[str], str]] = None,
        transpose: bool = False,
        schema_config: Optional[Union[str, Dict[str, Any]]] = None,
        missing_strategy: Optional[str] = "zero",
        split_config: Optional[Union[str, Dict[str, Any]]] = None,
        column_splits: Optional[Union[str, List[Dict[str, Any]]]] = None
    ) -> Dict[str, Any]:
        """
        Parses source data, saves it persistently in storage/datasets, computes metadata,
        handles missing value strategy and train/val/test split configuration,
        tracks Input ID traceability, and saves it in the SQLite database.
        """
        parsed_schema_config = None
        if schema_config is not None:
            if isinstance(schema_config, str) and schema_config.strip():
                try:
                    parsed_schema_config = json.loads(schema_config)
                except Exception:
                    parsed_schema_config = None
            elif isinstance(schema_config, dict):
                parsed_schema_config = schema_config

        parsed_column_splits = DataManager._parse_column_splits(column_splits)
        if not parsed_column_splits and isinstance(parsed_schema_config, dict):
            parsed_column_splits = DataManager._parse_column_splits(parsed_schema_config.get("column_splits"))

        parsed_split_config = None
        if split_config:
            if isinstance(split_config, str):
                try:
                    parsed_split_config = json.loads(split_config)
                except Exception:
                    if split_config == "70_15_15":
                        parsed_split_config = {"train": 0.70, "val": 0.15, "test": 0.15}
                    elif split_config == "80_10_10":
                        parsed_split_config = {"train": 0.80, "val": 0.10, "test": 0.10}
                    elif split_config == "80_20_0":
                        parsed_split_config = {"train": 0.80, "val": 0.20, "test": 0.0}
                    elif split_config == "100_0_0":
                        parsed_split_config = {"train": 1.0, "val": 0.0, "test": 0.0}
                    else:
                        parsed_split_config = {"preset": split_config}
            elif isinstance(split_config, dict):
                parsed_split_config = split_config

        dataset_id = str(uuid.uuid4())
        dest_dir = DATASETS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{dataset_id}.npz"
        now = datetime.now(timezone.utc).isoformat()

        effective_label_col = label_col

        if parsed_schema_config is None:
            # Backward-compatible loading: first inspect tabular file for ID, split columns, and extra columns
            extracted_sample_ids = None
            extra_columns_dict: Dict[str, List[str]] = {}
            export_only_cols: List[str] = []
            auto_exclude_for_raw = DataManager._parse_exclude_cols(exclude_cols)
            df_loaded_a: Optional[pd.DataFrame] = None

            ext_check = source_path.suffix.lower()
            if ext_check not in (".npy", ".npz", ".bin") and not transpose and (has_header or ext_check in (".json", ".jsonl") or parsed_column_splits):
                try:
                    df_head = DataManager._read_tabular_dataframe(
                        source_path, delimiter=delimiter, has_header=has_header, encoding=encoding
                    )
                    if parsed_column_splits:
                        pre_cols_a = [str(c) for c in df_head.columns]
                        alias_a: Dict[str, str] = {c: c for c in pre_cols_a}
                        if not has_header:
                            for idx_c, actual_c in enumerate(pre_cols_a):
                                alias_a[f"sample_{idx_c}"] = actual_c
                        resolved_a = DataManager._resolve_column_splits_aliases(parsed_column_splits, alias_a)
                        df_head, _, export_only_cols = DataManager.apply_column_splits(df_head, resolved_a)

                    df_loaded_a = df_head
                    export_only_a_set = set(export_only_cols)
                    seq_groups_detected = DataManager.detect_sequence_groups(list(df_head.columns))
                    seq_col_set = {c for g in seq_groups_detected for c in g.get("columns", [])}
                    id_col_cand = None
                    for col in df_head.columns:
                        if col in export_only_a_set:
                            continue
                        if str(col).lower().strip() in ("id", "_id", "input_id", "input id", "uid", "sample_id", "sampleid", "patient_id", "record_id", "signal_id"):
                            id_col_cand = col
                            break
                    if id_col_cand and id_col_cand in df_head.columns and len(df_head.columns) > 1:
                        extracted_sample_ids = np.array([str(v) for v in df_head[id_col_cand].tolist()], dtype=str)
                        if id_col_cand not in auto_exclude_for_raw and id_col_cand != label_col:
                            auto_exclude_for_raw.append(id_col_cand)
                    for eo_col in export_only_cols:
                        if eo_col in df_head.columns and eo_col != label_col and eo_col not in auto_exclude_for_raw:
                            auto_exclude_for_raw.append(eo_col)
                    for col in df_head.columns:
                        if col == id_col_cand:
                            continue
                        is_non_numeric_meta = False
                        if col != label_col and col not in export_only_a_set and not pd.api.types.is_numeric_dtype(df_head[col]):
                            non_null_s = df_head[col].dropna()
                            if len(non_null_s) > 0 and DataManager._to_numeric_with_comma_decimal(non_null_s).isna().all():
                                is_non_numeric_meta = True
                                if col not in auto_exclude_for_raw and len(df_head.columns) - len(auto_exclude_for_raw) > 1:
                                    auto_exclude_for_raw.append(col)
                        if (col in export_only_a_set) or (seq_col_set and col not in seq_col_set) or (col in auto_exclude_for_raw) or is_non_numeric_meta:
                            extra_columns_dict[col] = ["" if pd.isna(v) else str(v) for v in df_head[col].tolist()]
                except ValueError:
                    if parsed_column_splits:
                        raise
                except Exception:
                    if parsed_column_splits:
                        raise

            if df_loaded_a is not None:
                data, labels, cols, kept_indices = DataManager._process_tabular_df_to_raw(
                    df_loaded_a,
                    has_header=has_header,
                    label_col=label_col,
                    exclude_cols=auto_exclude_for_raw if auto_exclude_for_raw else exclude_cols,
                    transpose=transpose,
                    missing_strategy=missing_strategy,
                    return_row_mask=True
                )
            else:
                data, labels, cols, kept_indices = DataManager.load_raw_data(
                    source_path,
                    delimiter=delimiter,
                    has_header=has_header,
                    encoding=encoding,
                    label_col=label_col,
                    exclude_cols=auto_exclude_for_raw if auto_exclude_for_raw else exclude_cols,
                    transpose=transpose,
                    missing_strategy=missing_strategy,
                    return_row_mask=True
                )

            # Align extracted_sample_ids and extra_columns_dict to the exact rows kept by load_raw_data
            if kept_indices is not None and not transpose:
                if extracted_sample_ids is not None and len(kept_indices) <= len(extracted_sample_ids):
                    if len(kept_indices) == 0 or int(np.max(kept_indices)) < len(extracted_sample_ids):
                        extracted_sample_ids = extracted_sample_ids[kept_indices]
                for k_col in list(extra_columns_dict.keys()):
                    vals_list = extra_columns_dict[k_col]
                    if len(kept_indices) <= len(vals_list):
                        if len(kept_indices) == 0 or int(np.max(kept_indices)) < len(vals_list):
                            extra_columns_dict[k_col] = [vals_list[int(idx)] for idx in kept_indices]

            # Missing value handling
            if missing_strategy == "drop":
                if data.ndim > 2:
                    valid_mask = np.all(np.isfinite(data), axis=tuple(range(1, data.ndim)))
                else:
                    valid_mask = np.all(np.isfinite(data), axis=1)
                data = data[valid_mask]
                if labels is not None and len(labels) == len(valid_mask):
                    labels = labels[valid_mask]
                if extracted_sample_ids is not None and len(extracted_sample_ids) == len(valid_mask):
                    extracted_sample_ids = extracted_sample_ids[valid_mask]
                for k_col in list(extra_columns_dict.keys()):
                    if len(extra_columns_dict[k_col]) == len(valid_mask):
                        extra_columns_dict[k_col] = [v for v, m in zip(extra_columns_dict[k_col], valid_mask) if m]
            elif missing_strategy == "mean":
                if data.ndim == 3:
                    col_means = np.nan_to_num(np.nanmean(data, axis=0), nan=0.0)
                    inds = np.where(~np.isfinite(data))
                    data[inds] = col_means[inds[1], inds[2]]
                else:
                    col_means = np.nanmean(data, axis=0)
                    col_means = np.nan_to_num(col_means, nan=0.0)
                    inds = np.where(~np.isfinite(data))
                    data[inds] = np.take(col_means, inds[1])
            data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            if data.ndim == 1:
                data = data.reshape(1, -1)
            elif data.ndim == 0:
                data = data.reshape(1, 1)

            X_seq_raw_3d = None
            seq_channels_raw = 1
            if data.ndim == 3:
                num_rows, num_cols, seq_channels_raw = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
                X_seq_raw_3d = data.astype(np.float32)
                data = X_seq_raw_3d[:, :, 0]
            else:
                num_rows, num_cols = int(data.shape[0]), int(data.shape[1])

            # Input ID Traceability: use extracted_sample_ids if matching row count, else default sample_ids
            if extracted_sample_ids is not None and len(extracted_sample_ids) == num_rows:
                sample_ids = extracted_sample_ids.astype(str)
            else:
                sample_ids = np.array([str(i) for i in range(num_rows)], dtype=str)

            save_dict = {
                "data": data,
                "sample_ids": sample_ids,
                "export_only_columns_json": np.array(json.dumps(export_only_cols))
            }
            if X_seq_raw_3d is not None:
                save_dict["X_seq"] = X_seq_raw_3d
            if extra_columns_dict:
                save_dict["extra_columns_json"] = np.array(json.dumps(extra_columns_dict))
            if labels is not None:
                lbl_arr = np.asarray(labels)
                if lbl_arr.dtype == object:
                    lbl_arr = np.array(
                        ["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in lbl_arr.tolist()],
                        dtype=str,
                    )
                save_dict["labels"] = lbl_arr
            np.savez_compressed(str(dest_path), **save_dict)

            missing_count = int(np.isnan(data).sum())
            stats_source = X_seq_raw_3d if X_seq_raw_3d is not None else data
            finite_data = stats_source[np.isfinite(stats_source)]
            if len(finite_data) > 0:
                summary_stats = {
                    "min": float(np.min(finite_data)),
                    "max": float(np.max(finite_data)),
                    "mean": float(np.mean(finite_data)),
                    "std": float(np.std(finite_data)),
                }
            else:
                summary_stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}

            parsed_excluded = []
            if exclude_cols is not None:
                if isinstance(exclude_cols, str):
                    try:
                        parsed_excluded = json.loads(exclude_cols)
                    except Exception:
                        parsed_excluded = [c.strip() for c in exclude_cols.split(",") if c.strip()]
                else:
                    parsed_excluded = list(exclude_cols)

            metadata = {
                "columns": cols,
                "excluded_columns": parsed_excluded,
                "extra_columns": list(extra_columns_dict.keys()),
                "export_only_columns": export_only_cols,
                "column_splits": parsed_column_splits or [],
                "missing_values": missing_count,
                "missing_strategy": missing_strategy or "zero",
                "has_labels": labels is not None,
                "stats": summary_stats,
                "original_filename": source_path.name,
                "delimiter": delimiter,
                "has_header": has_header,
                "sample_ids_count": len(sample_ids)
            }
            if X_seq_raw_3d is not None:
                metadata["seq_length"] = num_cols
                metadata["seq_channels"] = seq_channels_raw
                metadata["seq_shape"] = list(X_seq_raw_3d.shape)
                metadata["has_sequence"] = True
                if "sequence_group_names" not in metadata:
                    metadata["sequence_group_names"] = [f"ch_{i}" for i in range(seq_channels_raw)]
            if 'id_col_cand' in locals() and id_col_cand:
                metadata["id_col"] = str(id_col_cand)
            if parsed_split_config:
                metadata["split_config"] = parsed_split_config

        else:
            # Multi-Modal Automated Preprocessing pipeline
            ext = source_path.suffix.lower()
            export_only_cols: List[str] = []
            if ext in (".npy", ".npz", ".bin"):
                data, labels, cols = DataManager.load_raw_data(
                    source_path,
                    delimiter=delimiter,
                    has_header=has_header,
                    encoding=encoding,
                    label_col=label_col,
                    exclude_cols=exclude_cols,
                    transpose=transpose
                )
                data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                if data.ndim == 3:
                    num_rows, num_cols, num_channels = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
                    X_seq = data.astype(np.float32)
                    data = X_seq[:, :, 0]
                else:
                    if data.ndim == 1:
                        data = data.reshape(1, -1)
                    num_rows, num_cols = int(data.shape[0]), int(data.shape[1])
                    num_channels = 1
                    X_seq = np.expand_dims(data, axis=-1).astype(np.float32)
                sample_ids = np.array([str(i) for i in range(num_rows)], dtype=str)
                X_tabular = None
                y = labels
                task_type = "classification" if labels is not None else "unsupervised"
                recommended_activation = "softmax" if labels is not None else "linear"
                recommended_loss = "sparse_categorical_crossentropy" if labels is not None else "mse"
                recommended_metrics = ["accuracy"] if labels is not None else []
                pipeline_state = {
                    "sequence_normalization": "none",
                    "seq_len": int(num_cols),
                    "seq_channels": int(num_channels),
                    "sequence_group_names": [f"ch_{i}" for i in range(num_channels)],
                    "task_type": task_type,
                    "recommended_activation": recommended_activation,
                    "recommended_loss": recommended_loss,
                    "recommended_metrics": recommended_metrics
                }
                save_dict = {
                    "data": data,
                    "X_seq": X_seq,
                    "sample_ids": sample_ids
                }
                if labels is not None:
                    save_dict["labels"] = labels
                    save_dict["y"] = labels
                np.savez_compressed(str(dest_path), **save_dict)
            else:
                # Tabular files (CSV, TXT, TSV, JSON, JSONL)
                df = DataManager._read_tabular_dataframe(
                    source_path, delimiter=delimiter, has_header=has_header, encoding=encoding
                )

                is_array_like_cols = (not has_header) and (
                    ext not in (".json", ".jsonl")
                    or [str(c) for c in df.columns] == [str(i) for i in range(df.shape[1])]
                )
                if is_array_like_cols:
                    df.columns = [f"sample_{i}" for i in range(df.shape[1])]
                else:
                    df.columns = [str(c) for c in df.columns]

                if transpose:
                    df = df.T
                    df.columns = [f"sample_{i}" for i in range(df.shape[1])]
                    df = df.reset_index(drop=True)
                    is_array_like_cols = True

                pre_cols = [str(c) for c in df.columns]
                pre_alias_map: Dict[str, str] = {c: c for c in pre_cols}
                if is_array_like_cols:
                    for i, actual_col in enumerate(pre_cols):
                        pre_alias_map[str(i)] = actual_col
                resolved_splits = DataManager._resolve_column_splits_aliases(parsed_column_splits, pre_alias_map)
                df, split_created_cols, export_only_created_cols = DataManager.apply_column_splits(df, resolved_splits)

                num_rows = len(df)
                raw_columns = list(df.columns)
                df_full_for_extra = df.copy()
                extra_columns_dict: Dict[str, List[str]] = {}

                # Build column alias map so headerless/transposed references ("0" or "sample_0") both resolve cleanly
                col_alias_map: Dict[str, str] = {**pre_alias_map, **{c: c for c in raw_columns}}
                orig_index_map: Dict[str, str] = {str(i): actual_col for i, actual_col in enumerate(raw_columns)}

                raw_col_configs = parsed_schema_config.get("columns", {})
                if isinstance(raw_col_configs, list):
                    raw_col_configs = {c["name"]: c for c in raw_col_configs if "name" in c}
                col_configs: Dict[str, Any] = {}
                for k, cfg in raw_col_configs.items():
                    resolved_k = col_alias_map.get(str(k), str(k))
                    col_configs[resolved_k] = cfg

                # Collect ordered export_only columns (auto from splits unless overridden, plus explicit role="export_only")
                export_only_set = set()
                for eo_c in export_only_created_cols:
                    eo_cfg = col_configs.get(eo_c, {})
                    if not isinstance(eo_cfg, dict) or not eo_cfg.get("role") or eo_cfg.get("role") == "export_only":
                        export_only_set.add(eo_c)
                for col_name, c_cfg in col_configs.items():
                    if isinstance(c_cfg, dict) and c_cfg.get("role") == "export_only" and col_name in raw_columns:
                        export_only_set.add(col_name)
                export_only_cols = [c for c in raw_columns if c in export_only_set]

                raw_seq_groups = parsed_schema_config.get("sequence_groups", [])
                seq_groups: List[Dict[str, Any]] = []
                for sg in raw_seq_groups:
                    sg_copy = dict(sg)
                    if sg_copy.get("columns"):
                        sg_copy["columns"] = [col_alias_map.get(str(c), str(c)) for c in sg_copy["columns"]]
                    seq_groups.append(sg_copy)

                default_scaler = parsed_schema_config.get("default_numeric_scaler", "standard")
                default_encoder = parsed_schema_config.get("default_categorical_encoder", "onehot")
                seq_norm_method = parsed_schema_config.get("sequence_normalization", "row_zscore")

                pipeline_state: Dict[str, Any] = {
                    "numeric_stats": {},
                    "categorical_vocabs": {},
                    "sequence_normalization": seq_norm_method
                }

                # 1. ID Column Extraction (Never feed ID into training features!)
                id_col_name = None
                extra_id_cols = []
                for col_name, c_cfg in col_configs.items():
                    if c_cfg.get("role") == "id" and col_name in df.columns:
                        if id_col_name is None:
                            id_col_name = col_name
                        else:
                            extra_id_cols.append(col_name)

                if id_col_name is None:
                    for col in df.columns:
                        if col in export_only_set:
                            continue
                        col_role = (col_configs.get(col) or {}).get("role") if isinstance(col_configs.get(col), dict) else None
                        if col_role in ("ignore", "output", "export_only"):
                            continue
                        c_low = str(col).lower().strip()
                        if c_low in ("id", "_id", "input_id", "input id", "uid", "sample_id", "sampleid", "patient_id", "record_id", "signal_id"):
                            id_col_name = col
                            break

                if id_col_name is not None and id_col_name in df.columns:
                    sample_ids = np.array([str(v) for v in df[id_col_name].tolist()], dtype=str)
                    df = df.drop(columns=[id_col_name])
                else:
                    sample_ids = np.array([str(i) for i in range(num_rows)], dtype=str)

                # 2. Output Target Extraction
                out_col_name = None
                for col_name, c_cfg in col_configs.items():
                    if c_cfg.get("role") == "output" and col_name in df.columns:
                        out_col_name = col_name
                        break

                if out_col_name is None and label_col:
                    l_str = str(label_col).strip()
                    resolved_lbl = col_alias_map.get(l_str, l_str)
                    if resolved_lbl in df.columns:
                        out_col_name = resolved_lbl
                    elif l_str.isdigit() and l_str in orig_index_map and orig_index_map[l_str] in df.columns:
                        out_col_name = orig_index_map[l_str]
                    elif l_str.isdigit() and int(l_str) < len(df.columns):
                        out_col_name = df.columns[int(l_str)]

                out_series = None
                out_cfg = {}
                if out_col_name is not None and out_col_name in df.columns:
                    out_cfg = col_configs.get(out_col_name, {})
                    out_series = df[out_col_name]
                    df = df.drop(columns=[out_col_name])
                    if not effective_label_col:
                        effective_label_col = out_col_name

                # 3. Excluded / Ignored / Export-Only Columns
                parsed_exclude = [col_alias_map.get(c, c) for c in DataManager._parse_exclude_cols(exclude_cols)]

                ignore_cols = set(str(c) for c in parsed_exclude)
                for col_name in extra_id_cols:
                    ignore_cols.add(str(col_name))
                for col_name, c_cfg in col_configs.items():
                    if isinstance(c_cfg, dict) and c_cfg.get("role") == "ignore":
                        ignore_cols.add(str(col_name))

                cols_to_drop = [c for c in ignore_cols if c in df.columns and c not in export_only_set]
                export_only_to_drop = [c for c in export_only_cols if c in df.columns]
                all_non_ml_drop = list(dict.fromkeys(cols_to_drop + export_only_to_drop))
                if all_non_ml_drop:
                    df = df.drop(columns=all_non_ml_drop)

                # If missing_strategy == "drop", drop rows with NaN in active input columns uniformly across df, sample_ids, out_series, and df_full_for_extra
                if missing_strategy == "drop" and len(df) > 0 and len(df.columns) > 0:
                    seq_col_names_all = {c for g in seq_groups for c in g.get("columns", []) if c in df.columns}
                    numeric_check_cols = []
                    for col in df.columns:
                        c_cfg = col_configs.get(col, {})
                        c_type = c_cfg.get("type")
                        if col in seq_col_names_all or c_type in ("numeric", "sequence"):
                            numeric_check_cols.append(col)
                        elif not c_type:
                            non_null = df[col].dropna()
                            if len(non_null) > 0:
                                s_test = DataManager._to_numeric_with_comma_decimal(non_null)
                                if float(s_test.notna().mean()) >= 0.8:
                                    numeric_check_cols.append(col)
                    if numeric_check_cols:
                        valid_mask_np = np.ones(len(df), dtype=bool)
                        for col in numeric_check_cols:
                            vals_num = DataManager._to_numeric_with_comma_decimal(df[col]).to_numpy()
                            valid_mask_np &= np.isfinite(vals_num)
                        if not valid_mask_np.all():
                            df = df.iloc[valid_mask_np].reset_index(drop=True)
                            df_full_for_extra = df_full_for_extra.iloc[valid_mask_np].reset_index(drop=True)
                            sample_ids = sample_ids[valid_mask_np]
                            if out_series is not None:
                                out_series = out_series.iloc[valid_mask_np].reset_index(drop=True)
                            num_rows = len(df)

                # 4. Sequential / 1D-Signal Inputs
                stack_mode = (parsed_schema_config.get("sequence_stack_mode") or "multichannel").lower()
                is_multichannel = len(seq_groups) > 1 and stack_mode in ("multichannel", "multi_channel", "stack", "channels")

                def _extract_cols_matrix(df_source: pd.DataFrame, col_names: List[str]) -> np.ndarray:
                    parts = []
                    for c in col_names:
                        num_s = DataManager._impute_numeric_series(df_source[c], missing_strategy)
                        parts.append(num_s.to_numpy(dtype=np.float32))
                    return np.column_stack(parts).astype(np.float32)

                def _apply_sequence_norm(matrix: np.ndarray, norm_method: Optional[str]) -> np.ndarray:
                    norm = (norm_method or "row_zscore").lower()
                    eps = 1e-7
                    mat = matrix.copy()
                    if norm == "row_zscore":
                        row_means = np.mean(mat, axis=1, keepdims=True)
                        row_stds = np.std(mat, axis=1, keepdims=True)
                        mat = (mat - row_means) / np.where(row_stds == 0, eps, row_stds)
                    elif norm == "row_minmax":
                        row_mins = np.min(mat, axis=1, keepdims=True)
                        row_maxs = np.max(mat, axis=1, keepdims=True)
                        diff = row_maxs - row_mins
                        mat = (mat - row_mins) / np.where(diff == 0, eps, diff)
                    elif norm in ("row_median", "subtract_median"):
                        row_medians = np.median(mat, axis=1, keepdims=True)
                        mat = mat - row_medians
                    elif norm in ("row_mode", "subtract_mode"):
                        from app.services.signal_processing import subtract_mode
                        mat = subtract_mode(mat, per_signal=True)
                    elif norm in ("row_gaussian_peak", "subtract_gaussian_peak"):
                        from app.services.signal_processing import subtract_gaussian_peak
                        mat = subtract_gaussian_peak(mat, per_signal=True)
                    elif norm in ("row_mean", "subtract_mean"):
                        from app.services.signal_processing import subtract_mean
                        mat = subtract_mean(mat, per_signal=True)
                    elif norm in ("row_first_n_median", "subtract_first_n_median", "first_n_median"):
                        from app.services.signal_processing import subtract_first_n_median
                        mat = subtract_first_n_median(mat, n=50, per_signal=True)
                    elif norm in ("row_first_n_mean", "subtract_first_n_mean", "first_n_mean"):
                        from app.services.signal_processing import subtract_first_n_mean
                        mat = subtract_first_n_mean(mat, n=50, per_signal=True)
                    elif norm in ("row_last_n_median", "subtract_last_n_median", "last_n_median"):
                        from app.services.signal_processing import subtract_last_n_median
                        mat = subtract_last_n_median(mat, n=50, per_signal=True)
                    elif norm in ("row_linear_baseline", "subtract_linear_baseline"):
                        from app.services.signal_processing import subtract_linear_baseline
                        mat = subtract_linear_baseline(mat)
                    elif norm in ("row_polynomial_baseline", "subtract_polynomial_baseline"):
                        from app.services.signal_processing import subtract_polynomial_baseline
                        mat = subtract_polynomial_baseline(mat)
                    elif norm in ("row_rolling_baseline", "subtract_rolling_baseline"):
                        from app.services.signal_processing import subtract_rolling_baseline
                        mat = subtract_rolling_baseline(mat)
                    elif norm in ("row_scale_min", "scale_min"):
                        from app.services.signal_processing import scale_min
                        mat = scale_min(mat, per_signal=True)
                    elif norm in ("row_scale_max", "scale_max"):
                        from app.services.signal_processing import scale_max
                        mat = scale_max(mat, per_signal=True)
                    elif norm == "global_standard":
                        g_mean = float(np.mean(mat))
                        g_std = float(np.std(mat))
                        pipeline_state["sequence_global_mean"] = g_mean
                        pipeline_state["sequence_global_std"] = g_std
                        mat = (mat - g_mean) / (g_std if g_std != 0 else eps)
                    elif norm == "global_minmax":
                        g_min = float(np.min(mat))
                        g_max = float(np.max(mat))
                        diff = g_max - g_min
                        pipeline_state["sequence_global_min"] = g_min
                        pipeline_state["sequence_global_max"] = g_max
                        mat = (mat - g_min) / (diff if diff != 0 else eps)
                    elif norm in ("none", "raw", "identity"):
                        pass
                    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

                X_seq = None
                if is_multichannel:
                    channel_matrices = []
                    all_seq_cols = []
                    for sg in seq_groups:
                        sg_cols = sg.get("columns", [])
                        if not sg_cols and sg.get("pattern"):
                            sg_cols = DataManager.resolve_sequence_columns(list(df.columns), sg["pattern"])
                        valid_cols = [c for c in sg_cols if c in df.columns]
                        if not valid_cols:
                            continue
                        all_seq_cols.extend(valid_cols)
                        raw_mat = _extract_cols_matrix(df, valid_cols)
                        norm_to_apply = sg.get("normalization") or seq_norm_method or "row_zscore"
                        norm_mat = _apply_sequence_norm(raw_mat, norm_to_apply)
                        channel_matrices.append(norm_mat)

                    if channel_matrices:
                        max_seq_len = max(m.shape[1] for m in channel_matrices)
                        padded_matrices = []
                        for m in channel_matrices:
                            if m.shape[1] < max_seq_len:
                                m = np.pad(m, ((0, 0), (0, max_seq_len - m.shape[1])), mode="constant")
                            padded_matrices.append(m)

                        X_seq = np.stack(padded_matrices, axis=-1).astype(np.float32)
                        df = df.drop(columns=[c for c in set(all_seq_cols) if c in df.columns])

                        pipeline_state["seq_len"] = int(X_seq.shape[1])
                        pipeline_state["seq_channels"] = int(X_seq.shape[2])
                        pipeline_state["sequence_group_names"] = [
                            sg.get("channel_name") or sg.get("name", f"ch_{i}")
                            for i, sg in enumerate(seq_groups)
                        ]
                        pipeline_state["sequence_groups"] = seq_groups
                        pipeline_state["sequence_columns"] = all_seq_cols
                        pipeline_state["sequence_normalization"] = seq_norm_method or "per_group"

                else:
                    seq_cols_ordered: List[str] = []
                    for sg in seq_groups:
                        sg_cols = sg.get("columns", [])
                        if not sg_cols and sg.get("pattern"):
                            sg_cols = DataManager.resolve_sequence_columns(list(df.columns), sg["pattern"])
                        for sc in sg_cols:
                            if sc in df.columns and sc not in seq_cols_ordered:
                                seq_cols_ordered.append(sc)

                    for col_name, c_cfg in col_configs.items():
                        if c_cfg.get("type") == "sequence" and c_cfg.get("role", "input") == "input":
                            if col_name in df.columns and col_name not in seq_cols_ordered:
                                seq_cols_ordered.append(col_name)

                    if seq_cols_ordered:
                        seq_matrix = _extract_cols_matrix(df, seq_cols_ordered)
                        df = df.drop(columns=seq_cols_ordered)

                        norm_to_apply = (seq_groups[0].get("normalization") if seq_groups else None) or seq_norm_method or "row_zscore"
                        seq_matrix = _apply_sequence_norm(seq_matrix, norm_to_apply)

                        X_seq = np.expand_dims(seq_matrix, axis=-1)
                        pipeline_state["sequence_normalization"] = norm_to_apply
                        pipeline_state["seq_len"] = int(seq_matrix.shape[1])
                        pipeline_state["seq_channels"] = 1
                        pipeline_state["sequence_columns"] = seq_cols_ordered
                        if seq_groups:
                            pipeline_state["sequence_group_names"] = [
                                seq_groups[0].get("channel_name") or seq_groups[0].get("name", "ch_0")
                            ]
                            pipeline_state["sequence_groups"] = seq_groups

                # 5. Tabular Inputs (Numeric + Categorical)
                numeric_parts = []
                cat_parts = []

                for col in df.columns:
                    c_cfg = col_configs.get(col, {})
                    col_type = c_cfg.get("type")
                    if not col_type:
                        non_null = df[col].dropna()
                        if len(non_null) == 0:
                            col_type = "numeric"
                        else:
                            s_test = DataManager._to_numeric_with_comma_decimal(non_null)
                            col_type = "numeric" if float(s_test.notna().mean()) >= 0.8 else "categorical"

                    if col_type == "numeric":
                        vals = DataManager._impute_numeric_series(df[col], missing_strategy).to_numpy(dtype=np.float32)
                        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)

                        scaler = (c_cfg.get("scaler") or default_scaler or "standard").lower()
                        c_mean = float(np.mean(vals))
                        c_std = float(np.std(vals))
                        c_min = float(np.min(vals))
                        c_max = float(np.max(vals))
                        eps = 1e-7

                        if scaler == "standard":
                            scaled = (vals - c_mean) / (c_std if c_std != 0 else eps)
                        elif scaler == "minmax":
                            diff = c_max - c_min
                            scaled = (vals - c_min) / (diff if diff != 0 else eps)
                        else:
                            scaled = vals

                        pipeline_state["numeric_stats"][col] = {
                            "mean": c_mean, "std": c_std, "min": c_min, "max": c_max, "scaler": scaler
                        }
                        numeric_parts.append(scaled.reshape(-1, 1).astype(np.float32))

                    elif col_type == "categorical":
                        s = df[col].fillna("missing").astype(str)
                        encoder = (c_cfg.get("encoder") or default_encoder or "onehot").lower()
                        vocab = sorted(list(s.unique()))
                        v_map = {val: idx for idx, val in enumerate(vocab)}
                        pipeline_state["categorical_vocabs"][col] = {
                            "vocab": vocab, "encoder": encoder
                        }
                        indices = s.map(v_map).fillna(0).to_numpy(dtype=int)
                        if encoder == "onehot":
                            onehot = np.zeros((len(s), len(vocab)), dtype=np.float32)
                            onehot[np.arange(len(s)), indices] = 1.0
                            cat_parts.append(onehot)
                        else:
                            cat_parts.append(indices.reshape(-1, 1).astype(np.float32))

                tabular_blocks = []
                if numeric_parts:
                    tabular_blocks.append(np.hstack(numeric_parts))
                if cat_parts:
                    tabular_blocks.append(np.hstack(cat_parts))

                X_tabular = None
                if tabular_blocks:
                    X_tabular = np.hstack(tabular_blocks).astype(np.float32)
                    X_tabular = np.nan_to_num(X_tabular, nan=0.0, posinf=0.0, neginf=0.0)

                # 6. Output Target
                y = None
                labels = None
                if out_series is not None:
                    out_type = out_cfg.get("type")
                    if not out_type:
                        out_non_null = out_series.dropna()
                        s_num = DataManager._to_numeric_with_comma_decimal(out_non_null)
                        if len(out_non_null) > 0 and float(s_num.notna().mean()) >= 0.8 and (out_non_null.nunique() > 20 or not pd.api.types.is_integer_dtype(s_num.dropna())):
                            out_type = "numeric"
                        else:
                            out_type = "categorical"

                    if out_type == "numeric":
                        task_type = "regression"
                        recommended_activation = "linear"
                        recommended_loss = "mse"
                        recommended_metrics = ["mae"]
                        y = DataManager._to_numeric_with_comma_decimal(out_series).fillna(0.0).to_numpy(dtype=np.float32)
                        labels = None
                    else:
                        task_type = "classification"
                        recommended_activation = "softmax"
                        recommended_loss = "sparse_categorical_crossentropy"
                        recommended_metrics = ["accuracy"]
                        classes = sorted(list(out_series.dropna().astype(str).unique()))
                        c_map = {c: i for i, c in enumerate(classes)}
                        encoded_y = out_series.dropna().astype(str).map(c_map).reindex(out_series.index).fillna(0).to_numpy(dtype=np.int32)
                        y = encoded_y
                        labels = encoded_y
                        pipeline_state["classes"] = classes
                else:
                    task_type = "unsupervised"
                    recommended_activation = "linear"
                    recommended_loss = "mse"
                    recommended_metrics = []

                # 7. Backward-compatible 2D data representation
                if X_seq is not None:
                    if X_seq.shape[2] == 1:
                        data = X_seq.squeeze(-1)
                    else:
                        data = X_seq[:, :, 0]
                elif X_tabular is not None:
                    data = X_tabular
                else:
                    data = np.zeros((len(sample_ids), 1), dtype=np.float32)

                cols = raw_columns

                # Collect non-sequence & export_only extra columns from the main table (e.g., Source, split metadata, excluded/ignored columns, target)
                seq_used_set = set(pipeline_state.get("sequence_columns", []))
                if not seq_used_set:
                    detected_grps = DataManager.detect_sequence_groups(raw_columns)
                    seq_used_set = {c for g in detected_grps for c in g.get("columns", [])}
                for col_c in raw_columns:
                    if col_c == id_col_name:
                        continue
                    if (
                        (col_c in export_only_set)
                        or (seq_used_set and col_c not in seq_used_set)
                        or (col_c in ignore_cols)
                        or (col_c == out_col_name)
                    ):
                        if col_c in df_full_for_extra.columns:
                            extra_columns_dict[col_c] = [
                                "" if pd.isna(v) else str(v)
                                for v in df_full_for_extra[col_c].tolist()
                            ]

            pipeline_state["task_type"] = task_type
            pipeline_state["recommended_activation"] = recommended_activation
            pipeline_state["recommended_loss"] = recommended_loss
            pipeline_state["recommended_metrics"] = recommended_metrics

            save_dict = {
                "data": data,
                "sample_ids": sample_ids.astype(str),
                "export_only_columns_json": np.array(json.dumps(export_only_cols))
            }
            if 'extra_columns_dict' in locals() and extra_columns_dict:
                save_dict["extra_columns_json"] = np.array(json.dumps(extra_columns_dict))
            if X_seq is not None:
                save_dict["X_seq"] = X_seq
            if X_tabular is not None:
                save_dict["X_tabular"] = X_tabular
            if y is not None:
                save_dict["y"] = y
            if labels is not None:
                lbl_arr = np.asarray(labels)
                if lbl_arr.dtype == object:
                    lbl_arr = np.array(
                        ["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in lbl_arr.tolist()],
                        dtype=str,
                    )
                save_dict["labels"] = lbl_arr
            np.savez_compressed(str(dest_path), **save_dict)

            missing_count = int(np.isnan(data).sum())
            finite_data = data[np.isfinite(data)]
            if len(finite_data) > 0:
                summary_stats = {
                    "min": float(np.min(finite_data)),
                    "max": float(np.max(finite_data)),
                    "mean": float(np.mean(finite_data)),
                    "std": float(np.std(finite_data)),
                }
            else:
                summary_stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}

            metadata = {
                "columns": cols,
                "excluded_columns": cols_to_drop if 'cols_to_drop' in locals() else [],
                "extra_columns": list(extra_columns_dict.keys()) if ('extra_columns_dict' in locals() and extra_columns_dict) else [],
                "export_only_columns": export_only_cols,
                "column_splits": parsed_column_splits or [],
                "missing_values": missing_count,
                "has_labels": labels is not None,
                "stats": summary_stats,
                "original_filename": source_path.name,
                "delimiter": delimiter,
                "has_header": has_header,
                "pipeline_state": pipeline_state,
                "task_type": task_type,
                "recommended_activation": recommended_activation,
                "recommended_loss": recommended_loss,
                "recommended_metrics": recommended_metrics,
                "schema_config": parsed_schema_config,
                "sample_ids_count": len(sample_ids),
                "has_sequence": X_seq is not None,
                "has_tabular": X_tabular is not None,
            }
            metadata["missing_strategy"] = missing_strategy or "zero"
            if 'id_col_name' in locals() and id_col_name:
                metadata["id_col"] = str(id_col_name)
            if effective_label_col:
                metadata["label_col"] = effective_label_col
            if parsed_split_config:
                metadata["split_config"] = parsed_split_config
            if X_seq is not None:
                metadata["seq_shape"] = list(X_seq.shape)
                if X_seq.ndim == 3:
                    metadata["seq_length"] = int(X_seq.shape[1])
                    metadata["seq_channels"] = int(X_seq.shape[2])
                    if "sequence_group_names" not in metadata:
                        metadata["sequence_group_names"] = pipeline_state.get(
                            "sequence_group_names", [f"ch_{i}" for i in range(int(X_seq.shape[2]))]
                        )
            if X_tabular is not None:
                metadata["tabular_shape"] = list(X_tabular.shape)

        if data.ndim == 1:
            data = data.reshape(1, -1)
        elif data.ndim == 0:
            data = data.reshape(1, 1)

        num_rows = int(data.shape[0])
        num_cols = int(data.shape[1])
        metadata["num_rows"] = num_rows
        metadata["row_count"] = num_rows
        metadata["col_count"] = num_cols
        metadata["num_cols"] = num_cols

        with get_db_connection() as conn:
            proj_row = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not proj_row:
                conn.execute(
                    "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (project_id, f"Project {project_id}", "Auto-created project", now, now)
                )

            conn.execute(
                """
                INSERT INTO datasets (
                    id, project_id, name, file_path, file_format,
                    row_count, col_count, has_header, label_col,
                    created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id, project_id, name, str(dest_path), source_path.suffix.lstrip("."),
                    num_rows, num_cols, 1 if has_header else 0, effective_label_col,
                    now, json.dumps(metadata)
                )
            )
            conn.execute(
                "UPDATE projects SET active_dataset_id = ?, updated_at = ? WHERE id = ?",
                (dataset_id, now, project_id)
            )
            conn.commit()

        return {
            "id": dataset_id,
            "name": name,
            "row_count": num_rows,
            "num_rows": num_rows,
            "total_rows": num_rows,
            "col_count": num_cols,
            "num_cols": num_cols,
            "total_cols": num_cols,
            "has_header": has_header,
            "label_col": effective_label_col,
            "metadata": metadata
        }

    @staticmethod
    def _is_default_zero_indexed(sids: List[str]) -> bool:
        """Returns True if sids is strictly the default ['0', '1', ..., str(N-1)] fallback."""
        if not sids:
            return True
        if sids[0] != "0":
            return False
        return sids == [str(i) for i in range(len(sids))]

    @staticmethod
    def resolve_dataset_chain(dataset_id: str) -> List[str]:
        """
        Traces dataset_id back through original_dataset_id and source_feature_id
        to return the lineage chain [dataset_id, parent_id, ..., root_dataset_id].
        """
        chain: List[str] = []
        visited = set()
        curr = str(dataset_id).strip() if dataset_id else ""
        while curr and curr not in visited:
            visited.add(curr)
            chain.append(curr)
            rec = DataManager.get_dataset(curr)
            if not rec:
                break
            meta = rec.get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            next_ds = meta.get("original_dataset_id") or meta.get("parent_dataset_id")
            if not next_ds and meta.get("source_feature_id"):
                try:
                    with get_db_connection() as conn:
                        f_row = conn.execute(
                            "SELECT dataset_id FROM features WHERE id = ?",
                            (meta["source_feature_id"],)
                        ).fetchone()
                        if f_row and f_row["dataset_id"]:
                            next_ds = f_row["dataset_id"]
                except Exception:
                    pass
            curr = str(next_ds).strip() if next_ds else ""
        return chain

    @staticmethod
    def resolve_full_dataset_lineage(dataset_id: str) -> List[Dict[str, Any]]:
        """
        Walks dataset provenance across original_dataset_id, parent_dataset_id,
        split_info.source_dataset_id, balance_info.source_dataset_id,
        shuffle_info.source_dataset_id, and source_feature_id / feature_id
        (via features.dataset_id) cycle-safely.

        Returns an ordered list from root-most ancestor to the target dataset.
        """
        rec_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        def _get_rec(ds_id: str) -> Optional[Dict[str, Any]]:
            if ds_id not in rec_cache:
                rec_cache[ds_id] = DataManager.get_dataset(ds_id)
            return rec_cache[ds_id]

        def _parse_meta(rec: Dict[str, Any]) -> Dict[str, Any]:
            m = rec.get("metadata")
            if isinstance(m, dict):
                return m
            if isinstance(m, str):
                try:
                    parsed = json.loads(m)
                    return parsed if isinstance(parsed, dict) else {}
                except Exception:
                    return {}
            return {}

        def _referenced_sources(meta: Dict[str, Any]) -> List[str]:
            refs: List[str] = []
            for key in ("split_info", "balance_info", "shuffle_info"):
                info = meta.get(key)
                if isinstance(info, dict):
                    src = str(info.get("source_dataset_id") or "").strip()
                    if src:
                        refs.append(src)
            for key in ("parent_dataset_id", "original_dataset_id"):
                src = str(meta.get(key) or "").strip()
                if src:
                    refs.append(src)
            return refs

        def _collect_ancestors(start_id: str) -> set:
            ancestors: set = set()
            stack = [start_id]
            seen = {start_id}
            while stack:
                node_id = stack.pop()
                node_rec = _get_rec(node_id)
                if not node_rec:
                    continue
                node_meta = _parse_meta(node_rec)
                for ref_id in _referenced_sources(node_meta):
                    if ref_id not in seen:
                        seen.add(ref_id)
                        ancestors.add(ref_id)
                        stack.append(ref_id)
            return ancestors

        def _pick_parent(rec: Dict[str, Any], meta: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], str]:
            """Returns (parent_dataset_id, parent_link_type, kind)."""
            feat_id = meta.get("source_feature_id") or meta.get("feature_id")
            is_feat = bool(feat_id or meta.get("is_feature_dataset"))
            if is_feat:
                parent_ds = meta.get("parent_dataset_id") or meta.get("original_dataset_id")
                if not parent_ds and feat_id:
                    try:
                        with get_db_connection() as conn:
                            f_row = conn.execute(
                                "SELECT dataset_id FROM features WHERE id = ?",
                                (str(feat_id),),
                            ).fetchone()
                            if f_row and f_row["dataset_id"]:
                                parent_ds = str(f_row["dataset_id"])
                    except Exception:
                        pass
                return (str(parent_ds).strip() if parent_ds else None, "feature_extraction" if parent_ds else None, "feature_dataset")

            bal_info = meta.get("balance_info") if isinstance(meta.get("balance_info"), dict) else None
            spl_info = meta.get("split_info") if isinstance(meta.get("split_info"), dict) else None
            shf_info = meta.get("shuffle_info") if isinstance(meta.get("shuffle_info"), dict) else None
            bal_src = str(bal_info.get("source_dataset_id") or "").strip() if bal_info else ""
            spl_src = str(spl_info.get("source_dataset_id") or "").strip() if spl_info else ""
            shf_src = str(shf_info.get("source_dataset_id") or "").strip() if shf_info else ""

            derived_kind = str(meta.get("derived_from_kind") or "").strip().lower()
            if derived_kind in ("shuffled", "shuffle") and shf_src:
                return (shf_src, "shuffle", "shuffled")
            if derived_kind == "split" and spl_src:
                return (spl_src, "split", "split")
            if derived_kind in ("balanced", "balance") and bal_src:
                return (bal_src, "balance", "balanced")

            # Ordered fallback priority matches legacy behavior: balance -> split -> shuffle
            candidates: List[Tuple[str, str, str]] = []
            if bal_src:
                candidates.append((bal_src, "balance", "balanced"))
            if spl_src:
                candidates.append((spl_src, "split", "split"))
            if shf_src:
                candidates.append((shf_src, "shuffle", "shuffled"))

            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                unique_srcs = {c[0] for c in candidates}
                if len(unique_srcs) == 1:
                    return candidates[0]
                ancestors_by_src = {src: _collect_ancestors(src) for src in unique_srcs}
                non_ancestors = [
                    c for c in candidates
                    if all(c[0] not in ancestors_by_src[other] for other in unique_srcs if other != c[0])
                ]
                if non_ancestors:
                    return non_ancestors[0]
                return candidates[0]

            if meta.get("workflow_id") or meta.get("source_workflow_id") or meta.get("created_by_workflow"):
                parent_ds = meta.get("parent_dataset_id") or meta.get("original_dataset_id")
                return (str(parent_ds).strip() if parent_ds else None, "workflow" if parent_ds else None, "workflow_dataset")

            parent_ds = meta.get("parent_dataset_id") or meta.get("original_dataset_id")
            if parent_ds or meta.get("pipeline"):
                return (str(parent_ds).strip() if parent_ds else None, "signal_processing" if parent_ds else None, "signal_processed")

            return (None, None, "raw_dataset")

        chain_rev: List[Dict[str, Any]] = []
        visited = set()
        curr = str(dataset_id).strip() if dataset_id else ""
        while curr and curr not in visited:
            visited.add(curr)
            rec = _get_rec(curr)
            if not rec:
                break
            meta = _parse_meta(rec)
            parent_ds, parent_link_type, kind = _pick_parent(rec, meta)
            if parent_ds == curr:
                parent_ds = None
                parent_link_type = None
            is_feature_ds = (kind == "feature_dataset")
            chain_rev.append({
                "dataset_id": str(rec["id"]),
                "name": str(rec.get("name") or rec["id"]),
                "file_path": rec.get("file_path"),
                "row_count": int(rec.get("row_count") or 0),
                "col_count": int(rec.get("col_count") or 0),
                "created_at": rec.get("created_at"),
                "kind": kind,
                "is_feature_dataset": is_feature_ds,
                "original_filename": meta.get("original_filename"),
                "parent_dataset_id": parent_ds,
                "parent_link_type": parent_link_type,
                "metadata": meta,
            })
            curr = parent_ds or ""

        chain_rev.reverse()
        return chain_rev

    @staticmethod
    def load_sample_ids(dataset_id: str, expected_count: Optional[int] = None) -> List[str]:
        """
        Retrieves the exact Input ID list for any registered dataset (or derived/processed dataset).
        Walks the dataset lineage chain (original_dataset_id / source_feature_id) so that
        processed datasets and extracted feature datasets always preserve real sample IDs
        (e.g. starting at 1 instead of falling back to 0..N-1).
        """
        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise ValueError(f"Dataset {dataset_id} not found")

        chain = DataManager.resolve_dataset_chain(dataset_id)
        fallback_sids: Optional[List[str]] = None
        target_len = expected_count

        for ds_id in chain:
            rec = DataManager.get_dataset(ds_id) if ds_id != dataset_id else record
            if not rec:
                continue
            file_path = resolve_storage_path(rec["file_path"])
            if not file_path or not file_path.exists():
                cand = DATASETS_DIR / rec.get("project_id", "") / f"{ds_id}.npz"
                if cand.exists():
                    file_path = cand
                else:
                    continue
            try:
                with np.load(str(file_path), allow_pickle=False) as npz:
                    if target_len is None and "data" in npz:
                        target_len = len(npz["data"])
                    if "sample_ids" in npz:
                        sids = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in npz["sample_ids"]]
                        if target_len is not None and len(sids) >= target_len:
                            sids = sids[:target_len]
                        if fallback_sids is None and sids:
                            fallback_sids = sids
                        if sids and not DataManager._is_default_zero_indexed(sids):
                            return sids
            except Exception:
                continue

        if fallback_sids is not None:
            return fallback_sids
        if target_len is not None and target_len > 0:
            return [str(i) for i in range(target_len)]
        raise FileNotFoundError(f"Dataset file missing on disk: {record['file_path']}")

    @staticmethod
    def _extract_extra_columns_from_source_csv(rec: Dict[str, Any]) -> Dict[str, List[str]]:
        """
        Fallback for older datasets registered before extra_columns_json was stored in .npz:
        locates original_filename in storage/temp or DATA_DIR and extracts non-sequence columns.
        """
        meta = rec.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        orig_name = meta.get("original_filename")
        if not orig_name or str(orig_name).lower().endswith((".npy", ".npz")):
            return {}

        candidates: List[Path] = []
        proj_id = rec.get("project_id", "")
        if proj_id:
            temp_proj = STORAGE_DIR / "temp" / proj_id / orig_name
            if temp_proj.exists():
                candidates.append(temp_proj)
        temp_root = STORAGE_DIR / "temp"
        if temp_root.exists():
            for p in temp_root.rglob(orig_name):
                if p.is_file():
                    candidates.append(p)
        data_cand = DATA_DIR / orig_name
        if data_cand.exists():
            candidates.append(data_cand)

        if not candidates:
            return {}

        csv_path = candidates[0]
        try:
            delim = meta.get("delimiter") or ","
            if delim == "auto" or not delim:
                delim = DataManager.detect_delimiter(csv_path)
            sep = delim if delim != "\\t" else "\t"
            has_hdr = meta.get("has_header", bool(rec.get("has_header", 1)))
            if not has_hdr:
                return {}
            df = pd.read_csv(str(csv_path), sep=sep, header=0)
            df.columns = [str(c) for c in df.columns]
            all_cols = list(df.columns)
            seq_groups = DataManager.detect_sequence_groups(all_cols)
            seq_col_set = {c for g in seq_groups for c in g.get("columns", [])}
            excluded_set = set(str(c) for c in (meta.get("excluded_columns") or []))
            sc_cols = (meta.get("schema_config") or {}).get("columns") or {}

            id_col = None
            for c_name, c_cfg in sc_cols.items():
                if isinstance(c_cfg, dict) and c_cfg.get("role") == "id":
                    id_col = c_name
                    break
            if not id_col:
                for col in all_cols:
                    if col.lower().strip() in ("id", "_id", "input_id", "input id", "uid", "sample_id", "sampleid", "patient_id", "record_id", "signal_id"):
                        id_col = col
                        break

            extra_dict: Dict[str, List[str]] = {}
            for col in all_cols:
                if col == id_col:
                    continue
                if (seq_col_set and col not in seq_col_set) or (col in excluded_set):
                    extra_dict[col] = ["" if pd.isna(v) else str(v) for v in df[col].tolist()]
            return extra_dict
        except Exception:
            return {}

    @staticmethod
    def load_extra_columns(
        dataset_id: str,
        selected_columns: Optional[List[str]] = None,
        expected_count: Optional[int] = None
    ) -> Dict[str, List[str]]:
        """
        Loads non-signal / metadata columns from the main table (e.g. 'Source', category, batch, etc.)
        by walking the dataset lineage chain (original_dataset_id / source_feature_id).
        """
        chain = DataManager.resolve_dataset_chain(dataset_id)
        extra_dict: Dict[str, List[str]] = {}

        for ds_id in chain:
            rec = DataManager.get_dataset(ds_id)
            if not rec:
                continue
            file_path = resolve_storage_path(rec["file_path"])
            if not file_path or not file_path.exists():
                cand = DATASETS_DIR / rec.get("project_id", "") / f"{ds_id}.npz"
                if cand.exists():
                    file_path = cand
            if file_path and file_path.exists():
                try:
                    with np.load(str(file_path), allow_pickle=False) as npz:
                        if "extra_columns_json" in npz:
                            raw_json = str(npz["extra_columns_json"].item())
                            loaded = json.loads(raw_json)
                            if isinstance(loaded, dict):
                                if loaded:
                                    extra_dict = {str(k): [str(v) for v in vals] for k, vals in loaded.items()}
                                    break
                                if ds_id == chain[-1]:
                                    extra_dict = {}
                                    break
                except Exception:
                    pass
            # Fallback to source CSV if available
            csv_extra = DataManager._extract_extra_columns_from_source_csv(rec)
            if csv_extra:
                extra_dict = csv_extra
                break

        if not extra_dict:
            return {}

        if selected_columns is not None:
            sel_set = [str(c).strip() for c in selected_columns if str(c).strip()]
            extra_dict = {k: extra_dict[k] for k in sel_set if k in extra_dict}

        if expected_count is not None and expected_count > 0:
            aligned: Dict[str, List[str]] = {}
            for k, vals in extra_dict.items():
                if len(vals) >= expected_count:
                    aligned[k] = vals[:expected_count]
                else:
                    aligned[k] = vals + [""] * (expected_count - len(vals))
            return aligned

        return extra_dict

    @staticmethod
    def get_extra_columns(
        dataset_id: str,
        selected_columns: Optional[List[str]] = None,
        expected_count: Optional[int] = None
    ) -> Dict[str, List[str]]:
        """Alias for load_extra_columns for compatibility."""
        return DataManager.load_extra_columns(
            dataset_id,
            selected_columns=selected_columns,
            expected_count=expected_count
        )

    @staticmethod
    def get_available_extra_columns(dataset_id: str) -> List[str]:
        """Returns the list of available extra column names from the main table for a dataset or its root ancestor."""
        extra = DataManager.load_extra_columns(dataset_id)
        return list(extra.keys())

    @staticmethod
    def get_export_only_columns(dataset_id: str) -> List[str]:
        """
        Walks dataset lineage chain and returns the first non-empty ordered list
        of export_only column names from metadata or .npz['export_only_columns_json'].
        """
        if not dataset_id:
            return []
        chain = DataManager.resolve_dataset_chain(dataset_id)
        for ds_id in chain:
            rec = DataManager.get_dataset(ds_id)
            if not rec:
                continue
            meta = rec.get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            meta_cols = meta.get("export_only_columns") if isinstance(meta, dict) else None
            if isinstance(meta_cols, list) and meta_cols:
                cleaned = [str(c).strip() for c in meta_cols if str(c).strip()]
                if cleaned:
                    return list(dict.fromkeys(cleaned))

            file_path = resolve_storage_path(rec.get("file_path"))
            if not file_path or not file_path.exists():
                cand = DATASETS_DIR / rec.get("project_id", "") / f"{ds_id}.npz"
                if cand.exists():
                    file_path = cand
            if file_path and file_path.exists():
                try:
                    with np.load(str(file_path), allow_pickle=False) as npz:
                        if "export_only_columns_json" in npz:
                            raw_json = str(npz["export_only_columns_json"].item())
                            parsed = json.loads(raw_json)
                            if isinstance(parsed, list) and parsed:
                                cleaned = [str(c).strip() for c in parsed if str(c).strip()]
                                if cleaned:
                                    return list(dict.fromkeys(cleaned))
                except Exception:
                    pass
        return []

    @staticmethod
    def resolve_export_columns(
        dataset_id: Optional[str],
        requested_extra_cols: Optional[List[str]] = None,
        expected_count: Optional[int] = None,
        feature_npz_path: Optional[Path] = None
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        """
        Resolves the ordered deduplicated union of export_only columns and user-requested
        extra columns, reading from feature_npz_path['extra_columns_json'] first and filling
        missing columns via DataManager.load_extra_columns.
        """
        export_only = DataManager.get_export_only_columns(dataset_id) if dataset_id else []
        req_cols = [str(c).strip() for c in (requested_extra_cols or []) if str(c).strip()]
        merged_cols = list(dict.fromkeys(export_only + req_cols))
        if not merged_cols:
            return [], {}

        extra_dict: Dict[str, List[str]] = {}
        if feature_npz_path is not None:
            fp = Path(feature_npz_path)
            if fp.exists():
                try:
                    with np.load(str(fp), allow_pickle=False) as fnpz:
                        if "extra_columns_json" in fnpz:
                            parsed_extra = json.loads(str(fnpz["extra_columns_json"].item()))
                            if isinstance(parsed_extra, dict):
                                for col in merged_cols:
                                    if col in parsed_extra and isinstance(parsed_extra[col], list):
                                        vals = parsed_extra[col]
                                        if expected_count is None or len(vals) == expected_count:
                                            extra_dict[col] = ["" if v is None else str(v) for v in vals]
                except Exception:
                    pass

        missing_cols = [c for c in merged_cols if c not in extra_dict]
        if missing_cols and dataset_id:
            try:
                fallback_extra = DataManager.load_extra_columns(
                    dataset_id,
                    selected_columns=missing_cols,
                    expected_count=expected_count
                )
                for col, vals in fallback_extra.items():
                    if col not in extra_dict:
                        extra_dict[col] = vals
            except Exception:
                pass

        return [c for c in merged_cols if c in extra_dict], extra_dict

    @staticmethod
    def load_dataset_tensors(dataset_id: str) -> Dict[str, Any]:
        """
        Loads all multi-modal tensors and arrays from the registered dataset .npz file:
        data, X_seq, X_tabular, y, labels, sample_ids, and dataset record.
        """
        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise ValueError(f"Dataset {dataset_id} not found")

        file_path = resolve_storage_path(record["file_path"])
        if not file_path or not file_path.exists():
            cand = DATASETS_DIR / record.get("project_id", "") / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing on disk: {record['file_path']}")

        result: Dict[str, Any] = {"record": record}
        with np.load(str(file_path), allow_pickle=False) as npz:
            for k in ("data", "X_seq", "X_tabular", "y", "labels", "sample_ids"):
                if k in npz:
                    result[k] = npz[k]
                else:
                    result[k] = None

        if result["sample_ids"] is None and result["data"] is not None:
            result["sample_ids"] = np.array([str(i) for i in range(len(result["data"]))])

        return result

    @staticmethod
    def update_dataset(
        dataset_id: str,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        schema_config: Optional[Union[str, Dict[str, Any]]] = None,
        row_count: Optional[int] = None,
        col_count: Optional[int] = None
    ) -> Dict[str, Any]:
        """Renames a dataset or updates schema_config, metadata, row_count, col_count."""
        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise ValueError(f"Dataset {dataset_id} not found")

        meta = record.get("metadata", {})
        if metadata:
            meta.update(metadata)
        if schema_config:
            parsed_cfg = json.loads(schema_config) if isinstance(schema_config, str) else schema_config
            meta["schema_config"] = parsed_cfg

        new_name = name.strip() if name and name.strip() else record["name"]
        new_row_count = int(row_count) if row_count is not None else record.get("row_count", 0)
        new_col_count = int(col_count) if col_count is not None else record.get("col_count", 0)
        meta["row_count"] = new_row_count
        meta["num_rows"] = new_row_count
        meta["col_count"] = new_col_count
        meta["num_cols"] = new_col_count
        now = datetime.now(timezone.utc).isoformat()

        with get_db_connection() as conn:
            conn.execute(
                "UPDATE datasets SET name = ?, metadata_json = ?, row_count = ?, col_count = ? WHERE id = ?",
                (new_name, json.dumps(meta), new_row_count, new_col_count, dataset_id)
            )
            conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (now, record["project_id"])
            )
            conn.commit()

        updated = DataManager.get_dataset(dataset_id)
        try:
            from app.services.analysis_service import AnalysisService
            AnalysisService.invalidate_cache()
        except Exception:
            pass
        return updated or {}

    @staticmethod
    def delete_dataset(dataset_id: str) -> Dict[str, Any]:
        """Deletes dataset from SQLite and removes .npz file from disk."""
        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise ValueError(f"Dataset {dataset_id} not found")

        file_path = resolve_storage_path(record["file_path"])
        if file_path and file_path.exists():
            try:
                file_path.unlink()
            except Exception:
                pass

        cand = DATASETS_DIR / record.get("project_id", "") / f"{dataset_id}.npz"
        if cand.exists():
            try:
                cand.unlink()
            except Exception:
                pass

        with get_db_connection() as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            conn.execute("UPDATE projects SET active_dataset_id = NULL WHERE active_dataset_id = ?", (dataset_id,))
            conn.commit()

        try:
            from app.services.analysis_service import AnalysisService
            AnalysisService.invalidate_cache()
        except Exception:
            pass

        return {"status": "deleted", "id": dataset_id}


    @staticmethod
    def get_dataset(dataset_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves dataset record by ID."""
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row:
                d = dict(row)
                d["metadata"] = json.loads(d.get("metadata_json", "{}"))
                d["num_rows"] = d.get("row_count", 0)
                d["total_rows"] = d.get("row_count", 0)
                d["num_cols"] = d.get("col_count", 0)
                d["total_cols"] = d.get("col_count", 0)
                return d
        return None

    @staticmethod
    def load_dataset_arrays(dataset_id: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """
        Loads the NumPy array and optional labels for a registered dataset.
        Resolves storage path dynamically across host and Docker environments.
        """
        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise ValueError(f"Dataset {dataset_id} not found")

        file_path = resolve_storage_path(record["file_path"])
        if not file_path or not file_path.exists():
            # Check fallback in DATASETS_DIR / project_id / dataset_id.npz
            cand = DATASETS_DIR / record.get("project_id", "") / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing on disk: {record['file_path']}")

        with np.load(str(file_path), allow_pickle=False) as npz:
            data = npz["data"]
            labels = npz["labels"] if "labels" in npz else None

        # Ensure finite data
        if not np.all(np.isfinite(data)):
            data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)

        return data, labels, record

    @staticmethod
    def _resolve_preview_columns(metadata: Dict[str, Any], total_cols: int) -> List[str]:
        """
        Computes column names strictly matching data.shape[1] (total_cols) for dataset previews.
        Prevents header/cell misalignment or 'undefined' cells when metadata has raw pre-drop columns.
        """
        if total_cols <= 0:
            return []

        pipeline_state = metadata.get("pipeline_state") or {}
        if isinstance(pipeline_state, str):
            try:
                pipeline_state = json.loads(pipeline_state)
            except Exception:
                pipeline_state = {}

        # 1. Sequence-backed data (data is X_seq[:, :, 0] or squeezed X_seq)
        if metadata.get("has_sequence") or pipeline_state.get("sequence_columns"):
            seq_groups = pipeline_state.get("sequence_groups") or (metadata.get("schema_config") or {}).get("sequence_groups") or []
            if isinstance(seq_groups, list) and seq_groups:
                first_cols = [str(c) for c in (seq_groups[0].get("columns") or [])]
                if len(first_cols) == total_cols:
                    return first_cols
            seq_cols = [str(c) for c in (pipeline_state.get("sequence_columns") or [])]
            if len(seq_cols) == total_cols:
                return seq_cols

        # 2. Tabular-backed data (data is X_tabular)
        if metadata.get("has_tabular") and not metadata.get("has_sequence"):
            tab_cols: List[str] = [str(c) for c in (pipeline_state.get("numeric_stats") or {}).keys()]
            for col_name, vinfo in (pipeline_state.get("categorical_vocabs") or {}).items():
                if isinstance(vinfo, dict) and vinfo.get("encoder") == "onehot":
                    tab_cols.extend([f"{col_name}_{val}" for val in (vinfo.get("vocab") or [])])
                else:
                    tab_cols.append(str(col_name))
            if len(tab_cols) == total_cols:
                return tab_cols

        # 3. Direct metadata['columns'] if length matches data.shape[1]
        meta_cols = metadata.get("columns")
        if isinstance(meta_cols, list):
            meta_cols_str = [str(c) for c in meta_cols]
            if len(meta_cols_str) == total_cols:
                return meta_cols_str

            # Try filtering out non-feature columns (excluded, extra, export_only, id, output)
            drop_names = set(str(c) for c in (metadata.get("excluded_columns") or []))
            drop_names.update(str(c) for c in (metadata.get("extra_columns") or []))
            drop_names.update(str(c) for c in (metadata.get("export_only_columns") or []))
            if metadata.get("label_col"):
                drop_names.add(str(metadata["label_col"]))
            sc_cols = (metadata.get("schema_config") or {}).get("columns") or {}
            if isinstance(sc_cols, dict):
                for c_name, c_cfg in sc_cols.items():
                    if isinstance(c_cfg, dict) and c_cfg.get("role") in ("id", "output", "ignore", "export_only"):
                        drop_names.add(str(c_name))
            filtered = [c for c in meta_cols_str if c not in drop_names]
            if len(filtered) == total_cols:
                return filtered

        # 4. Safe fallback matching exact width
        return [f"col_{i}" for i in range(total_cols)]

    @staticmethod
    def _resolve_dataset_npz_path(
        dataset_id: str,
        record: Optional[Dict[str, Any]] = None
    ) -> Tuple[Path, Dict[str, Any]]:
        """Resolves a registered dataset's record and .npz path on disk."""
        rec = record or DataManager.get_dataset(dataset_id)
        if not rec:
            raise DatasetNotFoundError(f"Dataset {dataset_id} not found")

        file_path = resolve_storage_path(rec["file_path"])
        if not file_path or not file_path.exists():
            cand = DATASETS_DIR / rec.get("project_id", "") / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing on disk: {rec['file_path']}")
        return file_path, rec

    @staticmethod
    def _save_npz_atomically(file_path: Path, arrays_dict: Dict[str, Any]) -> None:
        """Atomically writes a compressed .npz archive in the target directory via os.replace."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = file_path.parent / f".{file_path.stem}.{uuid.uuid4().hex[:8]}.tmp.npz"
        try:
            np.savez_compressed(str(tmp_path), **arrays_dict)
            os.replace(str(tmp_path), str(file_path))
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            raise

    @staticmethod
    def _parse_metadata_dict(record: Dict[str, Any]) -> Dict[str, Any]:
        meta = record.get("metadata")
        if meta is None:
            meta = record.get("metadata_json")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        return dict(meta) if isinstance(meta, dict) else {}

    @staticmethod
    def _persist_dataset_metadata(dataset_id: str, project_id: str, metadata: Dict[str, Any]) -> None:
        """Updates datasets.metadata_json in SQLite without mutating row_count or col_count."""
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection() as conn:
            conn.execute(
                "UPDATE datasets SET metadata_json = ? WHERE id = ?",
                (json.dumps(metadata), dataset_id)
            )
            if project_id:
                conn.execute(
                    "UPDATE projects SET updated_at = ? WHERE id = ?",
                    (now, project_id)
                )
            conn.commit()

    @staticmethod
    def _resolve_id_column_name(
        metadata: Dict[str, Any],
        signal_columns_set: set,
        extra_dict: Dict[str, List[str]]
    ) -> Optional[str]:
        """Resolves the primary ID column name from metadata/schema_config if explicitly known."""
        id_col = metadata.get("id_col")
        if isinstance(id_col, str) and id_col.strip() and id_col.strip() not in signal_columns_set:
            return id_col.strip()

        sc_cols = (metadata.get("schema_config") or {}).get("columns")
        if isinstance(sc_cols, dict):
            for c_name, c_cfg in sc_cols.items():
                if isinstance(c_cfg, dict) and c_cfg.get("role") == "id":
                    c_str = str(c_name).strip()
                    if c_str and c_str not in signal_columns_set:
                        return c_str
        elif isinstance(sc_cols, list):
            for c_cfg in sc_cols:
                if isinstance(c_cfg, dict) and c_cfg.get("role") == "id" and c_cfg.get("name"):
                    c_str = str(c_cfg["name"]).strip()
                    if c_str and c_str not in signal_columns_set:
                        return c_str

        id_candidates = {"id", "_id", "input_id", "input id", "uid", "sample_id", "sampleid", "patient_id", "record_id", "signal_id"}
        meta_cols = metadata.get("columns")
        if isinstance(meta_cols, list):
            for c in meta_cols:
                c_str = str(c).strip()
                if c_str.lower() in id_candidates and c_str not in signal_columns_set and c_str not in extra_dict:
                    return c_str
        return None

    @staticmethod
    def _resolve_effective_label_col(record: Dict[str, Any], metadata: Dict[str, Any]) -> Optional[str]:
        effective_label_col = record.get("label_col") or metadata.get("label_col")
        if not effective_label_col:
            sc_cols = (metadata.get("schema_config") or {}).get("columns") or {}
            if isinstance(sc_cols, dict):
                for c_name, c_cfg in sc_cols.items():
                    if isinstance(c_cfg, dict) and c_cfg.get("role") == "output":
                        effective_label_col = str(c_name)
                        break
        return str(effective_label_col) if effective_label_col else None

    @staticmethod
    def _get_tabular_input_columns(metadata: Dict[str, Any]) -> set:
        pipeline_state = metadata.get("pipeline_state") or {}
        if isinstance(pipeline_state, str):
            try:
                pipeline_state = json.loads(pipeline_state)
            except Exception:
                pipeline_state = {}
        tabular_cols = set()
        if isinstance(pipeline_state, dict):
            num_stats = pipeline_state.get("numeric_stats")
            if isinstance(num_stats, dict):
                tabular_cols.update(str(k) for k in num_stats.keys())
            cat_vocabs = pipeline_state.get("categorical_vocabs")
            if isinstance(cat_vocabs, dict):
                tabular_cols.update(str(k) for k in cat_vocabs.keys())
        return tabular_cols

    @staticmethod
    def _get_locked_columns(
        record: Dict[str, Any],
        metadata: Dict[str, Any],
        signal_columns: List[str],
        extra_dict: Dict[str, List[str]],
        has_labels: bool
    ) -> set:
        signal_set = set(signal_columns)
        locked = set(signal_set)
        locked.update(DataManager._get_tabular_input_columns(metadata))
        locked.add("sample_id")
        id_col = DataManager._resolve_id_column_name(metadata, signal_set, extra_dict)
        if id_col:
            locked.add(id_col)
        lbl_col = DataManager._resolve_effective_label_col(record, metadata)
        if lbl_col:
            locked.add(lbl_col)
        elif has_labels:
            locked.add("label")
        return locked

    @staticmethod
    def _format_scalar_for_json(val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
        if isinstance(val, (np.integer, int)) and not isinstance(val, bool):
            return int(val)
        if isinstance(val, (np.floating, float)):
            return float(val) if np.isfinite(val) else None
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        if isinstance(val, str):
            return val
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        return str(val)

    @staticmethod
    def _infer_values_schema_stats(values: List[Any], default_type: str = "categorical") -> Tuple[str, int, List[Any]]:
        non_empty: List[Any] = []
        unique_set = set()
        sample_values: List[Any] = []
        for v in values:
            if v is None:
                continue
            if isinstance(v, (np.floating, float)) and not np.isfinite(v):
                continue
            if isinstance(v, str) and v.strip() == "":
                continue
            cleaned = DataManager._format_scalar_for_json(v)
            if cleaned is None:
                continue
            non_empty.append(cleaned)
            key = str(cleaned)
            if key not in unique_set:
                unique_set.add(key)
                if len(sample_values) < 5:
                    sample_values.append(cleaned)

        if not non_empty:
            return default_type, 0, []

        probe = pd.Series(non_empty[:500])
        num_probe = DataManager._to_numeric_with_comma_decimal(probe)
        valid_num_ratio = float(num_probe.notna().mean()) if len(probe) > 0 else 0.0
        inferred_type = "numeric" if valid_num_ratio >= 0.8 else "categorical"
        return inferred_type, len(unique_set), sample_values

    @staticmethod
    def _load_extra_and_export_only_from_npz(
        dataset_id: str,
        npz_arrays: Dict[str, Any],
        metadata: Dict[str, Any],
        total_rows: int
    ) -> Tuple[Dict[str, List[str]], List[str]]:
        """Loads aligned extra_columns_dict and export_only_cols from loaded .npz arrays + metadata/legacy fallback."""
        extra_dict: Dict[str, List[str]] = {}
        has_extra_key = "extra_columns_json" in npz_arrays
        if has_extra_key:
            try:
                raw_json = str(npz_arrays["extra_columns_json"].item())
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    extra_dict = {
                        str(k): ["" if v is None else str(v) for v in (vals if isinstance(vals, list) else [])]
                        for k, vals in parsed.items()
                    }
            except Exception:
                extra_dict = {}
        else:
            extra_dict = DataManager.get_extra_columns(dataset_id, expected_count=total_rows)

        # Align every extra column strictly to total_rows
        aligned_extra: Dict[str, List[str]] = {}
        for k, vals in extra_dict.items():
            if len(vals) >= total_rows:
                aligned_extra[k] = vals[:total_rows]
            else:
                aligned_extra[k] = list(vals) + [""] * (total_rows - len(vals))

        export_only_cols: List[str] = []
        if "export_only_columns" in metadata and isinstance(metadata["export_only_columns"], list):
            export_only_cols = [str(c).strip() for c in metadata["export_only_columns"] if str(c).strip()]
        elif "export_only_columns_json" in npz_arrays:
            try:
                parsed_eo = json.loads(str(npz_arrays["export_only_columns_json"].item()))
                if isinstance(parsed_eo, list):
                    export_only_cols = [str(c).strip() for c in parsed_eo if str(c).strip()]
            except Exception:
                export_only_cols = []
        else:
            export_only_cols = DataManager.get_export_only_columns(dataset_id)

        export_only_cols = list(dict.fromkeys(export_only_cols))
        return aligned_extra, export_only_cols

    @staticmethod
    def get_preview(
        dataset_id: str,
        offset: int = 0,
        max_rows: int = 10,
        exclude_cols: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Returns preview rows (including ID/extra/export-only/label + signal columns), column_schema, waveforms, and summary stats."""
        file_path, record = DataManager._resolve_dataset_npz_path(dataset_id)
        metadata = DataManager._parse_metadata_dict(record)

        npz_arrays: Dict[str, Any] = {}
        with np.load(str(file_path), allow_pickle=False) as npz:
            for key in ("data", "labels", "y", "sample_ids", "extra_columns_json", "export_only_columns_json"):
                if key in npz:
                    npz_arrays[key] = npz[key]

        data = npz_arrays["data"] if "data" in npz_arrays else np.zeros((0, 0), dtype=np.float32)
        if data.ndim == 0:
            data = np.zeros((0, 0), dtype=np.float32)
        elif data.ndim == 1:
            data = data.reshape(1, -1)
        if not np.all(np.isfinite(data)):
            data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)

        labels = npz_arrays.get("labels")
        y_arr = npz_arrays.get("y")

        total_rows = int(data.shape[0])
        total_cols = int(data.shape[1]) if data.ndim > 1 else 0
        signal_columns = DataManager._resolve_preview_columns(metadata, total_cols)
        signal_columns_set = set(signal_columns)

        extra_dict, export_only_cols = DataManager._load_extra_and_export_only_from_npz(
            dataset_id, npz_arrays, metadata, total_rows
        )
        export_only_set = set(export_only_cols)

        # Decode sample_ids safely
        sample_ids_list: List[str] = []
        if "sample_ids" in npz_arrays:
            sample_ids_list = [
                s.decode("utf-8", errors="replace") if isinstance(s, bytes) else str(s)
                for s in npz_arrays["sample_ids"]
            ]
            if len(sample_ids_list) >= total_rows:
                sample_ids_list = sample_ids_list[:total_rows]
            else:
                sample_ids_list = sample_ids_list + [str(i) for i in range(len(sample_ids_list), total_rows)]
        elif total_rows > 0:
            try:
                sample_ids_list = DataManager.load_sample_ids(dataset_id, expected_count=total_rows)
            except Exception:
                sample_ids_list = [str(i) for i in range(total_rows)]

        id_col_name = DataManager._resolve_id_column_name(metadata, signal_columns_set, extra_dict)
        id_col_names_std = {"id", "_id", "input_id", "input id", "uid", "sample_id", "sampleid", "patient_id", "record_id", "signal_id"}
        extra_has_id_col = any(k.lower().strip() in id_col_names_std for k in extra_dict.keys()) or (
            id_col_name is not None and id_col_name in extra_dict
        )

        id_col_shown: Optional[str] = None
        if total_rows > 0 and len(sample_ids_list) == total_rows and not extra_has_id_col:
            if id_col_name and id_col_name not in signal_columns_set:
                id_col_shown = id_col_name
            elif not DataManager._is_default_zero_indexed(sample_ids_list):
                if "sample_id" not in signal_columns_set:
                    id_col_shown = "sample_id"

        effective_label_col = DataManager._resolve_effective_label_col(record, metadata)
        label_source_arr = None
        if labels is not None and len(labels) == total_rows:
            label_source_arr = labels
        elif y_arr is not None and len(y_arr) == total_rows:
            label_source_arr = y_arr

        label_col_shown: Optional[str] = None
        if effective_label_col and effective_label_col in extra_dict:
            label_col_shown = effective_label_col
        elif label_source_arr is not None and total_rows > 0:
            cand_lbl = effective_label_col or "label"
            if cand_lbl not in signal_columns_set and cand_lbl != id_col_shown and cand_lbl not in extra_dict:
                label_col_shown = cand_lbl

        # Build ordered combined preview columns: ID -> extra/split/export-only -> label -> signal columns
        table_columns: List[str] = []
        table_col_sources: List[Tuple[str, Any]] = []
        added_cols = set()

        if id_col_shown and id_col_shown not in added_cols and id_col_shown not in signal_columns_set:
            table_columns.append(id_col_shown)
            table_col_sources.append(("id", sample_ids_list))
            added_cols.add(id_col_shown)

        for col_name in extra_dict.keys():
            if col_name not in added_cols and col_name not in signal_columns_set:
                table_columns.append(col_name)
                table_col_sources.append(("extra", col_name))
                added_cols.add(col_name)

        if label_col_shown and label_col_shown not in added_cols and label_col_shown not in signal_columns_set:
            table_columns.append(label_col_shown)
            table_col_sources.append(("label", label_source_arr))
            added_cols.add(label_col_shown)

        for sig_idx, col_name in enumerate(signal_columns):
            table_columns.append(col_name)
            table_col_sources.append(("signal", sig_idx))
            added_cols.add(col_name)

        if total_rows > 0:
            offset = max(0, min(offset, total_rows - 1))
            raw_slice = data[offset : offset + max_rows]
        else:
            offset = 0
            raw_slice = data[0:0]

        preview_data: List[List[Any]] = []
        for i in range(len(raw_slice)):
            abs_idx = offset + i
            row_vals: List[Any] = []
            for kind, ref in table_col_sources:
                if kind == "id":
                    row_vals.append(ref[abs_idx] if abs_idx < len(ref) else "")
                elif kind == "extra":
                    col_vals = extra_dict.get(ref, [])
                    row_vals.append(col_vals[abs_idx] if abs_idx < len(col_vals) else "")
                elif kind == "label":
                    row_vals.append(DataManager._format_scalar_for_json(ref[abs_idx]) if abs_idx < len(ref) else None)
                else:
                    v = raw_slice[i, ref]
                    row_vals.append(float(v) if np.isfinite(v) else None)
            preview_data.append(row_vals)

        if labels is not None and total_rows > 0:
            preview_labels = [DataManager._format_scalar_for_json(v) for v in labels[offset : offset + max_rows]]
        else:
            preview_labels = [] if labels is not None else None

        # Build sample waveforms strictly from numeric signal matrix `data`
        waveforms = []
        for i, row in enumerate(raw_slice):
            row_idx = offset + i
            finite_row = row[np.isfinite(row)]
            seq_len = len(row)
            step = max(1, int(np.ceil(seq_len / 500))) if seq_len > 0 else 1
            waveforms.append({
                "row_index": row_idx,
                "label": preview_labels[i] if preview_labels else None,
                "x": list(range(0, seq_len, step)),
                "y": [float(v) if np.isfinite(v) else 0.0 for v in row[::step]],
                "min": float(np.min(finite_row)) if len(finite_row) > 0 and np.isfinite(np.min(finite_row)) else 0.0,
                "max": float(np.max(finite_row)) if len(finite_row) > 0 and np.isfinite(np.max(finite_row)) else 0.0,
                "mean": float(np.mean(finite_row)) if len(finite_row) > 0 and np.isfinite(np.mean(finite_row)) else 0.0,
                "std": float(np.std(finite_row)) if len(finite_row) > 0 and np.isfinite(np.std(finite_row)) else 0.0
            })

        # Compute summary stats strictly from numeric signal matrix `data`
        finite_all = data[np.isfinite(data)] if data.size > 0 else np.array([], dtype=np.float32)
        stats = {
            "min": float(np.min(finite_all)) if len(finite_all) > 0 and np.isfinite(np.min(finite_all)) else 0.0,
            "max": float(np.max(finite_all)) if len(finite_all) > 0 and np.isfinite(np.max(finite_all)) else 0.0,
            "mean": float(np.mean(finite_all)) if len(finite_all) > 0 and np.isfinite(np.mean(finite_all)) else 0.0,
            "std": float(np.std(finite_all)) if len(finite_all) > 0 and np.isfinite(np.std(finite_all)) else 0.0,
        }

        # Build full column_schema matching renderSchemaInspector() & populateSplitSourceSelect()
        pipeline_state = metadata.get("pipeline_state") or {}
        if isinstance(pipeline_state, str):
            try:
                pipeline_state = json.loads(pipeline_state)
            except Exception:
                pipeline_state = {}
        tabular_input_cols = DataManager._get_tabular_input_columns(metadata)
        seq_cols_set = set(str(c) for c in (pipeline_state.get("sequence_columns") or []))
        if not seq_cols_set:
            if metadata.get("has_sequence"):
                seq_cols_set = set(signal_columns)
            else:
                seq_cols_set = {c for g in DataManager.detect_sequence_groups(signal_columns) for c in g.get("columns", [])}

        task_type = metadata.get("task_type")
        sig_probe_rows = min(total_rows, 500)
        column_schema: List[Dict[str, Any]] = []
        for col_name, (kind, ref) in zip(table_columns, table_col_sources):
            if kind == "id" or (id_col_name is not None and col_name == id_col_name):
                role = "id"
                locked = True
                vals = sample_ids_list if kind == "id" else extra_dict.get(col_name, [])
                inferred_type, unique_count, sample_values = DataManager._infer_values_schema_stats(vals, default_type="categorical")
            elif kind == "label" or (effective_label_col is not None and col_name == effective_label_col):
                role = "output"
                locked = True
                vals = list(ref) if kind == "label" else extra_dict.get(col_name, [])
                inferred_type, unique_count, sample_values = DataManager._infer_values_schema_stats(vals, default_type="categorical")
                if task_type == "classification":
                    inferred_type = "categorical"
                elif task_type == "regression":
                    inferred_type = "numeric"
            elif kind == "signal":
                role = "input"
                locked = True
                inferred_type = "sequence" if col_name in seq_cols_set else "numeric"
                if total_rows > 0:
                    col_slice = data[:sig_probe_rows, ref]
                    finite_col = col_slice[np.isfinite(col_slice)]
                    unique_count = int(len(np.unique(finite_col))) if len(finite_col) > 0 else 0
                    sample_values = [float(v) for v in finite_col[:5]]
                else:
                    unique_count = 0
                    sample_values = []
            else:
                if col_name in tabular_input_cols:
                    role = "input"
                    locked = True
                elif col_name in export_only_set:
                    role = "export_only"
                    locked = False
                else:
                    role = "ignore"
                    locked = False
                vals = extra_dict.get(col_name, [])
                inferred_type, unique_count, sample_values = DataManager._infer_values_schema_stats(vals, default_type="categorical")

            column_schema.append({
                "name": col_name,
                "inferred_role": role,
                "inferred_type": inferred_type,
                "unique_count": unique_count,
                "sample_values": sample_values,
                "locked": locked
            })

        return {
            "dataset_id": dataset_id,
            "name": record["name"],
            "row_count": total_rows,
            "num_rows": total_rows,
            "total_rows": total_rows,
            "col_count": total_cols,
            "num_cols": total_cols,
            "total_cols": total_cols,
            "offset": offset,
            "max_rows": max_rows,
            "columns": table_columns,
            "all_columns": table_columns,
            "signal_columns": signal_columns,
            "extra_columns": list(extra_dict.keys()),
            "excluded_columns": metadata.get("excluded_columns", []),
            "export_only_columns": export_only_cols,
            "column_splits": metadata.get("column_splits", []),
            "column_schema": column_schema,
            "preview_rows": preview_data,
            "preview_labels": preview_labels,
            "summary_stats": stats,
            "missing_count": metadata.get("missing_values", 0),
            "missing_strategy": metadata.get("missing_strategy", "zero"),
            "seq_shape": metadata.get("seq_shape"),
            "tabular_shape": metadata.get("tabular_shape"),
            "task_type": task_type,
            "has_labels": metadata.get("has_labels", labels is not None),
            "schema_config": metadata.get("schema_config"),
            "has_header": bool(record.get("has_header", 0)),
            "label_col": effective_label_col,
            "sample_waveforms": waveforms
        }

    @staticmethod
    def apply_split_to_registered_dataset(
        dataset_id: str,
        rule: Dict[str, Any],
        offset: int = 0,
        max_rows: int = 10
    ) -> Dict[str, Any]:
        """
        Applies a column split rule to an already-registered dataset's metadata/extra columns
        without ever mutating numeric ML matrices (data, X_seq, X_tabular), sample_ids, labels, or row order.
        Persists updated .npz atomically and updates SQLite metadata_json.
        """
        if not isinstance(rule, dict):
            raise ValueError("Split rule must be a JSON object")

        source_col = str(rule.get("source_col") or "").strip()
        if not source_col:
            raise ValueError("source_col is required")

        raw_targets = rule.get("targets")
        targets_clean: List[Dict[str, Any]] = []
        if isinstance(raw_targets, list) and raw_targets:
            for t in raw_targets:
                if isinstance(t, dict):
                    targets_clean.append(dict(t))
                elif t is not None:
                    targets_clean.append({"name": str(t)})
        elif isinstance(rule.get("new_columns"), list) and rule.get("new_columns"):
            for nc in rule["new_columns"]:
                if isinstance(nc, dict):
                    targets_clean.append(dict(nc))
                elif nc is not None:
                    targets_clean.append({"name": str(nc)})

        if not any(str(t.get("name") or "").strip() for t in targets_clean):
            raise ValueError("At least one non-empty target column name is required")

        raw_delim = rule.get("delimiter", "_")
        delimiter = "_" if raw_delim is None else str(raw_delim)
        use_regex = bool(rule.get("use_regex", False))
        if use_regex and delimiter != "":
            try:
                re.compile(delimiter)
            except re.error as exc:
                raise ValueError(f"Invalid split regex '{delimiter}': {exc}") from exc

        keep_source = bool(rule.get("keep_source", True))
        export_only = bool(rule.get("export_only", True))

        file_path, record = DataManager._resolve_dataset_npz_path(dataset_id)
        metadata = DataManager._parse_metadata_dict(record)

        # Load and copy EVERY existing key in .npz so nothing is ever lost or mutated
        existing_arrays: Dict[str, Any] = {}
        with np.load(str(file_path), allow_pickle=False) as npz:
            for key in npz.files:
                existing_arrays[key] = npz[key].copy()

        data = existing_arrays.get("data")
        if data is None:
            raise ValueError("Dataset .npz is missing 'data' array")
        if data.ndim == 0:
            n_rows, n_cols = 0, 0
        elif data.ndim == 1:
            n_rows, n_cols = 1, int(data.shape[0])
        else:
            n_rows, n_cols = int(data.shape[0]), int(data.shape[1])

        signal_columns = DataManager._resolve_preview_columns(metadata, n_cols)
        signal_columns_set = set(signal_columns)
        extra_dict, export_only_cols = DataManager._load_extra_and_export_only_from_npz(
            dataset_id, existing_arrays, metadata, n_rows
        )
        has_labels = "labels" in existing_arrays or "y" in existing_arrays
        protected_cols = DataManager._get_locked_columns(
            record, metadata, signal_columns, extra_dict, has_labels
        )
        id_col_name = DataManager._resolve_id_column_name(metadata, signal_columns_set, extra_dict)
        effective_label_col = DataManager._resolve_effective_label_col(record, metadata)

        # Build aligned DataFrame of exact length n_rows
        df_cols: Dict[str, List[Any]] = {}
        for k, vals in extra_dict.items():
            df_cols[k] = list(vals)

        sample_ids_list: List[str] = []
        if "sample_ids" in existing_arrays:
            sample_ids_list = [
                s.decode("utf-8", errors="replace") if isinstance(s, bytes) else str(s)
                for s in existing_arrays["sample_ids"]
            ]
            if len(sample_ids_list) >= n_rows:
                sample_ids_list = sample_ids_list[:n_rows]
            else:
                sample_ids_list = sample_ids_list + [str(i) for i in range(len(sample_ids_list), n_rows)]
        else:
            sample_ids_list = [str(i) for i in range(n_rows)]

        if id_col_name and id_col_name not in df_cols:
            df_cols[id_col_name] = sample_ids_list
        if "sample_id" not in df_cols and (id_col_name is None or source_col == "sample_id"):
            df_cols["sample_id"] = sample_ids_list

        label_arr = existing_arrays.get("labels")
        if label_arr is None:
            label_arr = existing_arrays.get("y")
        if label_arr is not None and len(label_arr) == n_rows:
            lbl_name = effective_label_col or "label"
            if lbl_name not in df_cols:
                df_cols[lbl_name] = [
                    "" if DataManager._format_scalar_for_json(v) is None else str(DataManager._format_scalar_for_json(v))
                    for v in label_arr
                ]

        if source_col in signal_columns_set and source_col not in df_cols:
            sig_idx = signal_columns.index(source_col)
            data_2d = data.reshape(1, -1) if data.ndim == 1 else data
            df_cols[source_col] = [
                "" if not np.isfinite(data_2d[r, sig_idx]) else str(float(data_2d[r, sig_idx]))
                for r in range(n_rows)
            ]

        if source_col not in df_cols:
            raise ValueError(f"Source column '{source_col}' not found in dataset")

        # Prevent new target names from colliding with protected signal/id/label columns
        for t in targets_clean:
            t_name = str(t.get("name") or "").strip()
            if t_name and t_name in protected_cols and t_name not in df_cols:
                df_cols[t_name] = [""] * n_rows

        split_df = pd.DataFrame(df_cols)
        if len(split_df) != n_rows:
            split_df = pd.DataFrame(index=range(n_rows))
            for k, vals in df_cols.items():
                split_df[k] = vals

        source_is_protected = source_col in protected_cols
        effective_keep_source = True if source_is_protected else keep_source

        normalized_rule: Dict[str, Any] = {
            "source_col": source_col,
            "delimiter": delimiter,
            "use_regex": use_regex,
            "targets": targets_clean,
            "keep_source": effective_keep_source,
            "export_only": export_only
        }

        updated_df, created_cols, _ = DataManager.apply_column_splits(split_df, [normalized_rule])
        if not created_cols:
            raise ValueError("Split rule produced no target columns")

        # Build updated extra_columns_dict preserving column order
        new_extra_dict: Dict[str, List[str]] = {}
        inserted_created = False
        created_set = set(created_cols)

        def _col_as_str_list(col_name: str) -> List[str]:
            vals = ["" if (v is None or pd.isna(v)) else str(v) for v in updated_df[col_name].tolist()]
            if len(vals) != n_rows:
                raise ValueError(f"Split column '{col_name}' length mismatch ({len(vals)} != {n_rows})")
            return vals

        for k, vals in extra_dict.items():
            if k == source_col:
                if effective_keep_source:
                    new_extra_dict[k] = list(vals)
                    for cc in created_cols:
                        if cc != k:
                            new_extra_dict[cc] = _col_as_str_list(cc)
                    inserted_created = True
                else:
                    # Drop original source column (or replace in place if a target reused its name)
                    for cc in created_cols:
                        new_extra_dict[cc] = _col_as_str_list(cc)
                    inserted_created = True
            elif k in created_set:
                continue
            else:
                new_extra_dict[k] = list(vals)

        if not inserted_created:
            for cc in created_cols:
                new_extra_dict[cc] = _col_as_str_list(cc)

        # Update export_only_cols
        new_export_only = list(export_only_cols)
        if not effective_keep_source and source_col not in created_set:
            new_export_only = [c for c in new_export_only if c != source_col]
        if export_only:
            for cc in created_cols:
                if cc not in new_export_only:
                    new_export_only.append(cc)
        elif not effective_keep_source and source_col in created_set:
            new_export_only = [c for c in new_export_only if c != source_col]

        saved_rule = dict(normalized_rule)
        saved_rule["created_columns"] = list(created_cols)

        column_splits = list(metadata.get("column_splits") or [])
        column_splits.append(saved_rule)

        # Persist ONLY extra_columns_json & export_only_columns_json into .npz atomically
        existing_arrays["extra_columns_json"] = np.array(json.dumps(new_extra_dict))
        existing_arrays["export_only_columns_json"] = np.array(json.dumps(new_export_only))
        DataManager._save_npz_atomically(file_path, existing_arrays)

        # Update SQLite metadata_json without touching row_count / col_count
        metadata["extra_columns"] = list(new_extra_dict.keys())
        metadata["export_only_columns"] = new_export_only
        metadata["column_splits"] = column_splits
        if isinstance(metadata.get("schema_config"), dict):
            sc = dict(metadata["schema_config"])
            sc["column_splits"] = column_splits
            if isinstance(sc.get("columns"), dict):
                sc_cols = dict(sc["columns"])
                if not effective_keep_source and source_col not in created_set:
                    sc_cols.pop(source_col, None)
                for cc in created_cols:
                    sc_cols[cc] = {
                        "role": "export_only" if export_only else "ignore",
                        "type": "categorical",
                        "scaler": "none",
                        "encoder": "none"
                    }
                sc["columns"] = sc_cols
            metadata["schema_config"] = sc

        DataManager._persist_dataset_metadata(dataset_id, record.get("project_id", ""), metadata)

        preview = DataManager.get_preview(dataset_id, offset=offset, max_rows=max_rows)
        preview["applied_rule"] = saved_rule
        return preview

    @staticmethod
    def remove_split_from_registered_dataset(
        dataset_id: str,
        split_idx: int,
        offset: int = 0,
        max_rows: int = 10
    ) -> Dict[str, Any]:
        """
        Removes a previously applied column split rule and its generated extra columns
        (protecting columns still referenced by remaining rules or core signal/ID/label columns).
        Never mutates numeric ML arrays, sample_ids, labels, or row order.
        """
        file_path, record = DataManager._resolve_dataset_npz_path(dataset_id)
        metadata = DataManager._parse_metadata_dict(record)
        column_splits = list(metadata.get("column_splits") or [])

        if split_idx < 0 or split_idx >= len(column_splits):
            raise ValueError(f"Split rule index {split_idx} out of range (total: {len(column_splits)})")

        existing_arrays: Dict[str, Any] = {}
        with np.load(str(file_path), allow_pickle=False) as npz:
            for key in npz.files:
                existing_arrays[key] = npz[key].copy()

        data = existing_arrays.get("data")
        if data is None:
            raise ValueError("Dataset .npz is missing 'data' array")
        n_rows = int(data.shape[0]) if data.ndim >= 2 else (1 if data.ndim == 1 else 0)
        n_cols = int(data.shape[1]) if data.ndim >= 2 else (int(data.shape[0]) if data.ndim == 1 else 0)

        signal_columns = DataManager._resolve_preview_columns(metadata, n_cols)
        extra_dict, export_only_cols = DataManager._load_extra_and_export_only_from_npz(
            dataset_id, existing_arrays, metadata, n_rows
        )
        has_labels = "labels" in existing_arrays or "y" in existing_arrays
        protected_cols = DataManager._get_locked_columns(
            record, metadata, signal_columns, extra_dict, has_labels
        )

        target_rule = column_splits[split_idx]
        remaining_rules = [r for i, r in enumerate(column_splits) if i != split_idx]

        # Protect any column still used as source_col or created by another remaining split rule
        for rem in remaining_rules:
            if isinstance(rem, dict):
                rem_src = str(rem.get("source_col") or "").strip()
                if rem_src:
                    protected_cols.add(rem_src)
                rem_created = rem.get("created_columns")
                if isinstance(rem_created, list) and rem_created:
                    for cc in rem_created:
                        if str(cc).strip():
                            protected_cols.add(str(cc).strip())
                else:
                    for t in (rem.get("targets") or rem.get("new_columns") or []):
                        if isinstance(t, dict) and str(t.get("name") or "").strip():
                            protected_cols.add(str(t["name"]).strip())
                        elif isinstance(t, str) and t.strip():
                            protected_cols.add(t.strip())

        cols_to_remove: List[str] = []
        if isinstance(target_rule, dict):
            if isinstance(target_rule.get("created_columns"), list) and target_rule["created_columns"]:
                cols_to_remove = [str(c).strip() for c in target_rule["created_columns"] if str(c).strip()]
            else:
                raw_targets = target_rule.get("targets") or target_rule.get("new_columns") or []
                for t in raw_targets:
                    if isinstance(t, dict) and str(t.get("name") or "").strip():
                        cols_to_remove.append(str(t["name"]).strip())
                    elif isinstance(t, str) and t.strip():
                        cols_to_remove.append(t.strip())

        removable_set = {c for c in cols_to_remove if c not in protected_cols}

        new_extra_dict = {k: v for k, v in extra_dict.items() if k not in removable_set}
        new_export_only = [c for c in export_only_cols if c not in removable_set]

        existing_arrays["extra_columns_json"] = np.array(json.dumps(new_extra_dict))
        existing_arrays["export_only_columns_json"] = np.array(json.dumps(new_export_only))
        DataManager._save_npz_atomically(file_path, existing_arrays)

        metadata["extra_columns"] = list(new_extra_dict.keys())
        metadata["export_only_columns"] = new_export_only
        metadata["column_splits"] = remaining_rules
        if isinstance(metadata.get("schema_config"), dict):
            sc = dict(metadata["schema_config"])
            sc["column_splits"] = remaining_rules
            if isinstance(sc.get("columns"), dict):
                sc_cols = dict(sc["columns"])
                for rc in removable_set:
                    sc_cols.pop(rc, None)
                sc["columns"] = sc_cols
            metadata["schema_config"] = sc

        DataManager._persist_dataset_metadata(dataset_id, record.get("project_id", ""), metadata)

        return DataManager.get_preview(dataset_id, offset=offset, max_rows=max_rows)

    @staticmethod
    def update_registered_extra_column_role(
        dataset_id: str,
        column_name: str,
        role: str,
        offset: int = 0,
        max_rows: int = 10
    ) -> Dict[str, Any]:
        """
        Toggles a non-signal extra/metadata column between 'export_only' and 'ignore'
        without touching numeric signal data, sample_ids, labels, or row order.
        Rejects attempts to mutate locked signal/label/id columns.
        """
        col_clean = str(column_name or "").strip()
        if not col_clean:
            raise ValueError("column_name is required")

        role_clean = str(role or "").strip().lower()
        if role_clean not in ("export_only", "ignore"):
            raise ValueError(f"Invalid role '{role}'. Registered extra columns can only be set to 'export_only' or 'ignore'.")

        file_path, record = DataManager._resolve_dataset_npz_path(dataset_id)
        metadata = DataManager._parse_metadata_dict(record)

        existing_arrays: Dict[str, Any] = {}
        with np.load(str(file_path), allow_pickle=False) as npz:
            for key in npz.files:
                existing_arrays[key] = npz[key].copy()

        data = existing_arrays.get("data")
        if data is None:
            raise ValueError("Dataset .npz is missing 'data' array")
        n_rows = int(data.shape[0]) if data.ndim >= 2 else (1 if data.ndim == 1 else 0)
        n_cols = int(data.shape[1]) if data.ndim >= 2 else (int(data.shape[0]) if data.ndim == 1 else 0)

        signal_columns = DataManager._resolve_preview_columns(metadata, n_cols)
        extra_dict, export_only_cols = DataManager._load_extra_and_export_only_from_npz(
            dataset_id, existing_arrays, metadata, n_rows
        )
        has_labels = "labels" in existing_arrays or "y" in existing_arrays
        locked_cols = DataManager._get_locked_columns(
            record, metadata, signal_columns, extra_dict, has_labels
        )

        if col_clean in locked_cols:
            raise ValueError(f"Column '{col_clean}' is locked (signal/label/id) and cannot be modified after registration.")

        if col_clean not in extra_dict:
            raise ValueError(f"Extra column '{col_clean}' not found in dataset.")

        new_export_only = list(export_only_cols)
        if role_clean == "export_only":
            if col_clean not in new_export_only:
                new_export_only.append(col_clean)
        else:
            new_export_only = [c for c in new_export_only if c != col_clean]

        existing_arrays["extra_columns_json"] = np.array(json.dumps(extra_dict))
        existing_arrays["export_only_columns_json"] = np.array(json.dumps(new_export_only))
        DataManager._save_npz_atomically(file_path, existing_arrays)

        metadata["extra_columns"] = list(extra_dict.keys())
        metadata["export_only_columns"] = new_export_only
        if isinstance(metadata.get("schema_config"), dict):
            sc = dict(metadata["schema_config"])
            if isinstance(sc.get("columns"), dict):
                sc_cols = dict(sc["columns"])
                existing_cfg = dict(sc_cols.get(col_clean) or {}) if isinstance(sc_cols.get(col_clean), dict) else {}
                existing_cfg["role"] = role_clean
                existing_cfg.setdefault("type", "categorical")
                sc_cols[col_clean] = existing_cfg
                sc["columns"] = sc_cols
            metadata["schema_config"] = sc

        DataManager._persist_dataset_metadata(dataset_id, record.get("project_id", ""), metadata)

        return DataManager.get_preview(dataset_id, offset=offset, max_rows=max_rows)

    @staticmethod
    def _build_column_schema(
        all_columns: List[str],
        df: Optional[pd.DataFrame] = None,
        data_arr: Optional[np.ndarray] = None,
        suggested_id_cols: Optional[List[str]] = None,
        label_col: Optional[str] = None,
        excluded_cols: Optional[List[str]] = None,
        suggested_groups: Optional[List[Dict[str, Any]]] = None,
        export_only_cols: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        suggested_id_set = set(str(c) for c in (suggested_id_cols or []))
        ex_set = set(str(c) for c in (excluded_cols or []))
        export_only_set = set(str(c) for c in (export_only_cols or []))
        seq_cols_set = set()
        for grp in (suggested_groups or []):
            for c in grp.get("columns", []):
                seq_cols_set.add(str(c))

        col_index_map = {str(col): idx for idx, col in enumerate(all_columns)}
        schema = []
        for c in all_columns:
            c_str = str(c)
            c_low = c_str.lower().strip()

            # Role
            if c_str in suggested_id_set or (c_str not in export_only_set and c_low in ("id", "_id", "index", "idx", "uid", "sample_id", "patient_id", "record_id", "signal_id")):
                role = "id"
            elif label_col is not None and (c_str == str(label_col) or (str(label_col).isdigit() and int(label_col) < len(all_columns) and all_columns[int(label_col)] == c_str)):
                role = "output"
            elif label_col is None and c_str not in export_only_set and c_low in ("label", "target", "y", "class", "diagnosis", "status", "output"):
                role = "output"
            elif c_str in export_only_set:
                role = "export_only"
            elif c_str in ex_set:
                role = "ignore"
            else:
                role = "input"

            # Type & Unique Count & Sample Values
            if c_str in seq_cols_set:
                inferred_type = "sequence"
            else:
                inferred_type = "numeric"

            unique_count = 0
            sample_values = []

            if df is not None and c_str in df.columns:
                series = df[c_str]
                non_null = series.dropna()
                num_series = DataManager._to_numeric_with_comma_decimal(non_null)
                valid_num_ratio = float(num_series.notna().mean()) if len(non_null) > 0 else 0.0
                if len(non_null) == 0:
                    if c_str not in seq_cols_set:
                        inferred_type = "numeric"
                elif valid_num_ratio >= 0.8:
                    if role == "output" and non_null.nunique() <= 20 and pd.api.types.is_integer_dtype(num_series.dropna()):
                        inferred_type = "categorical"
                    elif c_str not in seq_cols_set:
                        inferred_type = "numeric"
                else:
                    if c_str not in seq_cols_set:
                        inferred_type = "categorical"

                unique_count = int(non_null.nunique())
                raw_samples = non_null.unique()[:5].tolist()
                for sv in raw_samples:
                    if isinstance(sv, (np.floating, float)):
                        sample_values.append(float(sv) if np.isfinite(sv) else None)
                    elif isinstance(sv, (np.integer, int)):
                        sample_values.append(int(sv))
                    else:
                        sample_values.append(str(sv))
            elif data_arr is not None:
                inferred_type = "sequence" if c_str in seq_cols_set else "numeric"
                unique_count = int(min(len(data_arr), 100))
                idx = col_index_map.get(c_str, 0)
                sample_values = [float(v) for v in data_arr[:5, idx] if np.isfinite(v)]

            schema.append({
                "name": c_str,
                "inferred_type": inferred_type,
                "inferred_role": role,
                "unique_count": unique_count,
                "sample_values": sample_values
            })

        return schema

    @staticmethod
    def preview_raw_file(
        file_path: Union[str, Path],
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8",
        offset: int = 0,
        max_rows: int = 10,
        exclude_cols: Optional[Union[List[str], str]] = None,
        label_col: Optional[str] = None,
        transpose: bool = False,
        column_splits: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Previews a raw data file (CSV, TXT, TSV, JSON) before registration,
        allowing column toggling, pagination, signal waveform previews, and transposing.
        """
        p = Path(file_path)
        if not p.exists():
            # Check under DATA_DIR
            alt = DATA_DIR / str(file_path).lstrip("/")
            if alt.exists():
                p = alt
            else:
                raise FileNotFoundError(f"File not found: {file_path}")

        ext = p.suffix.lower()
        if ext in (".npy", ".npz", ".bin"):
            data, labels, cols = DataManager.load_raw_data(p, delimiter=delimiter, has_header=has_header, encoding=encoding, label_col=label_col, exclude_cols=exclude_cols, transpose=transpose)
            total_rows = data.shape[0]
            total_cols = data.shape[1]
            offset = max(0, min(offset, max(0, total_rows - 1)))
            raw_slice = data[offset : offset + max_rows]
            slice_data = []
            for r in raw_slice:
                slice_data.append([float(v) if np.isfinite(v) else None for v in r])

            finite_all = data[np.isfinite(data)]
            suggested_groups = DataManager.detect_sequence_groups(cols)
            if not suggested_groups and len(cols) > 1:
                suggested_groups = [{
                    "name": "sequence_signals",
                    "prefix": "sample_",
                    "pattern": f"sample_0-sample_{total_cols - 1}",
                    "columns": cols,
                    "count": total_cols
                }]
            column_schema = DataManager._build_column_schema(cols, data_arr=data, suggested_groups=suggested_groups)

            return {
                "file_name": p.name,
                "total_rows": total_rows,
                "row_count": total_rows,
                "num_rows": total_rows,
                "total_cols": total_cols,
                "col_count": total_cols,
                "num_cols": total_cols,
                "columns": cols,
                "all_columns": cols,
                "active_columns": cols,
                "excluded_columns": [],
                "split_columns": [],
                "export_only_columns": [],
                "suggested_id_cols": [],
                "column_schema": column_schema,
                "suggested_sequence_groups": suggested_groups,
                "offset": offset,
                "max_rows": max_rows,
                "preview_rows": slice_data,
                "summary_stats": {
                    "min": float(np.min(finite_all)) if len(finite_all) > 0 else 0.0,
                    "max": float(np.max(finite_all)) if len(finite_all) > 0 else 0.0,
                    "mean": float(np.mean(finite_all)) if len(finite_all) > 0 else 0.0,
                    "std": float(np.std(finite_all)) if len(finite_all) > 0 else 0.0
                },
                "missing_count": int(np.isnan(data).sum()),
                "sample_waveforms": [
                    {
                        "row_index": offset + i,
                        "x": list(range(len(r[:500]))),
                        "y": [float(v) if np.isfinite(v) else 0.0 for v in r[:500]],
                        "min": float(np.min(r[np.isfinite(r)])) if len(r[np.isfinite(r)]) > 0 else 0.0,
                        "max": float(np.max(r[np.isfinite(r)])) if len(r[np.isfinite(r)]) > 0 else 0.0,
                        "mean": float(np.mean(r[np.isfinite(r)])) if len(r[np.isfinite(r)]) > 0 else 0.0,
                        "std": float(np.std(r[np.isfinite(r)])) if len(r[np.isfinite(r)]) > 0 else 0.0
                    } for i, r in enumerate(raw_slice)
                ]
            }

        # CSV / TSV / TXT / JSON / JSONL
        df = DataManager._read_tabular_dataframe(
            p, delimiter=delimiter, has_header=has_header, encoding=encoding
        )

        # Apply column splits before copying df_original or generating schema/slices
        parsed_splits = DataManager._parse_column_splits(column_splits)
        if parsed_splits:
            pre_cols_prev = [str(c) for c in df.columns]
            alias_prev: Dict[str, str] = {c: c for c in pre_cols_prev}
            if not has_header:
                for idx_c, actual_c in enumerate(pre_cols_prev):
                    alias_prev[f"sample_{idx_c}"] = actual_c
            resolved_prev_splits = DataManager._resolve_column_splits_aliases(parsed_splits, alias_prev)
            df, split_created_cols, export_only_created_cols = DataManager.apply_column_splits(df, resolved_prev_splits)
        else:
            split_created_cols, export_only_created_cols = [], []

        export_only_set = set(export_only_created_cols)

        # Copy original DataFrame BEFORE comma-decimal normalization or numeric coercion
        df_original = df.copy()
        all_columns = [str(c) for c in df.columns]

        # Normalize comma decimals ONLY on non-null matching numeric-comma strings
        for col in df.columns:
            df[col] = DataManager._normalize_comma_decimals_series(df[col])

        # Auto-detect ID or index columns
        suggested_id_cols = []
        for c in all_columns:
            if c in export_only_set:
                continue
            c_low = str(c).lower().strip()
            if c_low in ("id", "_id", "index", "idx", "uid", "sample_id", "patient_id", "record_id", "signal_id"):
                suggested_id_cols.append(c)

        # Parse excluded columns
        parsed_exclude = DataManager._parse_exclude_cols(exclude_cols)

        # Extract label column if specified
        label_values = None
        if label_col is not None and str(label_col).strip() != "":
            target_col = None
            l_str = str(label_col).strip()
            if l_str in df.columns:
                target_col = l_str
            elif l_str.isdigit() and int(l_str) < len(df.columns):
                target_col = df.columns[int(l_str)]
            if target_col is not None:
                label_values = df[target_col].tolist()
                df = df.drop(columns=[target_col])

        # Exclude selected columns
        cols_to_drop = [c for c in parsed_exclude if c in df.columns]
        if cols_to_drop:
            active_df = df.drop(columns=cols_to_drop)
        else:
            active_df = df

        # Transpose if requested or if 1D continuous column
        did_transpose = bool(transpose or (active_df.shape[1] == 1 and len(active_df) > 10))
        if did_transpose:
            active_df = active_df.T
            active_columns = [f"sample_{i}" for i in range(active_df.shape[1])]
            active_df.columns = active_columns
            all_columns = active_columns
        else:
            active_columns = [str(c) for c in active_df.columns]

        total_rows = len(active_df)
        offset = max(0, min(offset, max(0, total_rows - 1)))
        
        # Paginated rows
        df_slice = active_df.iloc[offset : offset + max_rows]
        ml_preview_cols = [c for c in active_df.columns if str(c) not in export_only_set]
        df_slice_numeric_src = df_slice[ml_preview_cols] if ml_preview_cols else df_slice
        numeric_slice = df_slice_numeric_src.apply(pd.to_numeric, errors="coerce")
        slice_matrix = numeric_slice.to_numpy(dtype=np.float32)

        # Stats on numeric data
        finite_vals = slice_matrix[np.isfinite(slice_matrix)]
        if len(finite_vals) > 0:
            stats = {
                "min": float(np.min(finite_vals)),
                "max": float(np.max(finite_vals)),
                "mean": float(np.mean(finite_vals)),
                "std": float(np.std(finite_vals))
            }
        else:
            stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}

        # Build sample waveforms
        waveforms = []
        for i in range(len(df_slice)):
            row_idx = offset + i
            row_arr = slice_matrix[i]
            finite_row = row_arr[np.isfinite(row_arr)]
            seq_len = len(row_arr)
            step = max(1, int(np.ceil(seq_len / 500)))
            waveforms.append({
                "row_index": row_idx,
                "label": label_values[row_idx] if label_values and row_idx < len(label_values) else None,
                "x": list(range(0, seq_len, step)),
                "y": [float(v) if np.isfinite(v) else 0.0 for v in row_arr[::step]],
                "min": float(np.min(finite_row)) if len(finite_row) > 0 else 0.0,
                "max": float(np.max(finite_row)) if len(finite_row) > 0 else 0.0,
                "mean": float(np.mean(finite_row)) if len(finite_row) > 0 else 0.0,
                "std": float(np.std(finite_row)) if len(finite_row) > 0 else 0.0,
            })

        # Format preview rows values strictly JSON-compliant
        preview_rows = []
        for _, row in df_slice.iterrows():
            formatted_row = []
            for v in row.values:
                if pd.isna(v) or v is None:
                    formatted_row.append(None)
                elif isinstance(v, (np.floating, float)):
                    formatted_row.append(float(v) if np.isfinite(v) else None)
                elif isinstance(v, (np.integer, int)):
                    formatted_row.append(int(v))
                else:
                    formatted_row.append(str(v))
            preview_rows.append(formatted_row)

        suggested_groups = DataManager.detect_sequence_groups(all_columns)
        column_schema = DataManager._build_column_schema(
            all_columns,
            df=None if did_transpose else df_original,
            data_arr=active_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32) if did_transpose else None,
            suggested_id_cols=[] if did_transpose else suggested_id_cols,
            label_col=None if did_transpose else label_col,
            excluded_cols=[] if did_transpose else parsed_exclude,
            suggested_groups=suggested_groups,
            export_only_cols=[] if did_transpose else export_only_created_cols
        )

        return {
            "file_name": p.name,
            "total_rows": total_rows,
            "row_count": total_rows,
            "num_rows": total_rows,
            "total_cols": len(active_columns),
            "col_count": len(active_columns),
            "num_cols": len(active_columns),
            "all_columns": all_columns,
            "active_columns": active_columns,
            "excluded_columns": parsed_exclude,
            "split_columns": split_created_cols,
            "export_only_columns": export_only_created_cols,
            "suggested_id_cols": suggested_id_cols,
            "column_schema": column_schema,
            "suggested_sequence_groups": suggested_groups,
            "offset": offset,
            "max_rows": max_rows,
            "preview_rows": preview_rows,
            "summary_stats": stats,
            "missing_count": int(numeric_slice.isna().sum().sum()),
            "sample_waveforms": waveforms
        }

    @staticmethod
    def get_dataset_io_schema(dataset_id: str) -> Dict[str, Any]:
        """
        Inspects dataset record and .npz file to report IO schema:
        signal sequence length, channels, tabular dimensions, classification classes,
        available derived signal channels, and target sources.
        """
        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise ValueError(f"Dataset {dataset_id} not found")

        file_path = resolve_storage_path(record["file_path"])
        if not file_path or not file_path.exists():
            cand = DATASETS_DIR / record.get("project_id", "") / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing on disk: {record.get('file_path')}")

        with np.load(str(file_path), allow_pickle=False) as npz:
            keys = list(npz.keys())
            data = npz["data"] if "data" in npz else None
            X_seq = npz["X_seq"] if "X_seq" in npz else None
            X_tabular = npz["X_tabular"] if "X_tabular" in npz else None
            labels = npz["labels"] if "labels" in npz else (npz["y"] if "y" in npz else None)
            has_region_labels = "region_labels" in keys

        n_samples = 0
        for cand in (X_seq, data, X_tabular):
            if cand is not None:
                n_samples = int(cand.shape[0])
                break

        seq_len = 0
        if X_seq is not None and X_seq.ndim >= 2:
            seq_len = int(X_seq.shape[1])
        elif data is not None and data.ndim >= 2:
            seq_len = int(data.shape[1])

        tabular_dim = 0
        if X_tabular is not None and X_tabular.ndim >= 2:
            tabular_dim = int(X_tabular.shape[1])

        has_labels = labels is not None and len(labels) > 0
        n_classes = 0
        label_values = []
        if has_labels:
            unique_vals = np.unique(labels)
            n_classes = int(len(unique_vals))
            for v in unique_vals[:20]:
                if isinstance(v, (np.integer, int)):
                    label_values.append(int(v))
                elif isinstance(v, (np.floating, float)):
                    label_values.append(float(v))
                else:
                    label_values.append(str(v))

        metadata = record.get("metadata", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}

        pipeline_state = metadata.get("pipeline_state", {})
        if isinstance(pipeline_state, str):
            try:
                pipeline_state = json.loads(pipeline_state)
            except Exception:
                pipeline_state = {}

        raw_channels = 1
        if X_seq is not None and X_seq.ndim == 3:
            raw_channels = int(X_seq.shape[2])
        elif data is not None and data.ndim == 3:
            raw_channels = int(data.shape[2])
        else:
            raw_channels = int(pipeline_state.get("seq_channels") or metadata.get("seq_channels") or 1)
        raw_channels = max(1, raw_channels)

        seq_groups_raw = pipeline_state.get("sequence_groups") or metadata.get("sequence_groups")
        if not seq_groups_raw and metadata.get("schema_config"):
            seq_groups_raw = metadata["schema_config"].get("sequence_groups", [])

        sequence_groups: List[Dict[str, Any]] = []
        if seq_groups_raw and isinstance(seq_groups_raw, list):
            for sg in seq_groups_raw:
                c_name = sg.get("channel_name") or sg.get("name", "").replace("channel_", "").replace("sequence_", "")
                raw_pfx = sg.get("prefix", "")
                sequence_groups.append({
                    "name": sg.get("name") or f"channel_{c_name}",
                    "channel_name": c_name,
                    "prefix": raw_pfx,
                    "pattern": sg.get("pattern", ""),
                    "count": sg.get("count", len(sg.get("columns", [])))
                })

        if sequence_groups and any(sg.get("channel_name") for sg in sequence_groups):
            channel_names = [str(sg["channel_name"]) for sg in sequence_groups if sg.get("channel_name")]
        elif pipeline_state.get("sequence_group_names"):
            channel_names = [str(n) for n in pipeline_state["sequence_group_names"]]
        elif metadata.get("sequence_group_names"):
            channel_names = [str(n) for n in metadata["sequence_group_names"]]
        elif raw_channels > 1:
            channel_names = [f"ch_{i}" for i in range(raw_channels)]
        else:
            channel_names = ["raw"]

        recommended_channels = ["raw_all"] if raw_channels > 1 else ["raw"]

        columns = metadata.get("columns", [f"col_{i}" for i in range(seq_len or tabular_dim or 1)])
        tabular_columns = metadata.get("tabular_columns", [f"tab_{i}" for i in range(tabular_dim)]) if tabular_dim > 0 else []

        standard_derived_channels = [
            {"id": "raw", "label": "Raw Signal x(t)", "description": "Original 1D waveform"},
            {"id": "derivative_1", "label": "1st Derivative (dx/dt)", "description": "Central finite difference first derivative"},
            {"id": "derivative_2", "label": "2nd Derivative (d²x/dt²)", "description": "Second derivative (curvature / inflection)"},
            {"id": "region_mask", "label": "Regional Labels (Bölgesel Etiket)", "description": "Pointwise regional event / peak mask"},
            {"id": "envelope_rms", "label": "RMS Envelope", "description": "Moving root-mean-square amplitude envelope"},
            {"id": "rolling_mean", "label": "Rolling Mean", "description": "Smoothed baseline signal"},
            {"id": "fft_magnitude", "label": "FFT Spectrum", "description": "Frequency domain magnitude profile"}
        ]

        # Preserve exact 7-entry schema for 1-channel datasets with at most 1 sequence group
        if raw_channels == 1 and len(sequence_groups) <= 1:
            available_signal_channels = standard_derived_channels
        else:
            available_signal_channels = [
                {
                    "id": "raw_all",
                    "label": f"All Dataset Channels ({raw_channels} ch)",
                    "description": f"All {raw_channels} dataset channels stacked together",
                    "kind": "dataset_all",
                    "channel_count": raw_channels,
                }
            ]
            for i in range(raw_channels):
                sg = sequence_groups[i] if i < len(sequence_groups) else None
                if sg and sg.get("channel_name"):
                    c_name = str(sg["channel_name"])
                    pattern_suffix = f" ({sg.get('pattern', '')})" if sg.get("pattern") else ""
                    available_signal_channels.append({
                        "id": f"group:{c_name}",
                        "label": f"Channel {i}: {c_name}{pattern_suffix}",
                        "description": f"Pre-grouped channel '{c_name}' from dataset",
                        "kind": "dataset",
                        "channel_index": i,
                        "channel_name": c_name,
                    })
                else:
                    c_name = channel_names[i] if i < len(channel_names) else f"ch_{i}"
                    available_signal_channels.append({
                        "id": f"ch:{i}",
                        "label": f"Channel {i}: {c_name}",
                        "description": f"Dataset channel index {i}",
                        "kind": "dataset",
                        "channel_index": i,
                        "channel_name": c_name,
                    })
            for ch in standard_derived_channels:
                available_signal_channels.append({**ch, "kind": "derived"})

        available_target_sources = [
            {"id": "reconstruction", "label": "Signal Reconstruction (Autoencoder)", "default_loss": "mse", "default_activation": "linear"},
            {"id": "region_labels", "label": "Regional Labels / 1D Segmentation (Bölgesel Etiketler)", "default_loss": "binary_crossentropy", "default_activation": "sigmoid"},
            {"id": "label_class", "label": "Class Label (Classification y)", "default_loss": "sparse_categorical_crossentropy", "default_activation": "softmax"},
            {"id": "regression", "label": "Continuous Target (Regression)", "default_loss": "mse", "default_activation": "linear"},
            {"id": "clustering", "label": "Cluster Probabilities (IDEC)", "default_loss": "kld", "default_activation": "softmax"}
        ]

        return {
            "dataset_id": dataset_id,
            "name": record.get("name", "Dataset"),
            "row_count": n_samples,
            "num_rows": n_samples,
            "total_rows": n_samples,
            "seq_len": seq_len,
            "raw_channels": raw_channels,
            "channel_names": channel_names,
            "recommended_channels": recommended_channels,
            "sequence_groups": sequence_groups,
            "tabular_dim": tabular_dim,
            "has_labels": has_labels,
            "n_classes": n_classes,
            "label_values": label_values,
            "has_region_labels": has_region_labels,
            "columns": columns,
            "tabular_columns": tabular_columns,
            "label_col": record.get("label_col"),
            "available_signal_channels": available_signal_channels,
            "available_target_sources": available_target_sources
        }

    @staticmethod
    def split_dataset(
        dataset_id: str,
        test_size: float = 0.2,
        val_size: float = 0.0,
        seed: Optional[int] = 42,
        shuffle: bool = True,
        stratify: bool = False,
        name_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Splits a registered dataset into persistent child datasets (Train, optional Val, optional Test)
        using deterministic seeded splitting, preserving sample_ids, labels, multi-modal arrays,
        extra columns, and export_only column metadata without mutating the source dataset.
        """
        from app.services.split_utils import compute_train_val_test_split

        test_r = float(test_size or 0.0)
        val_r = float(val_size or 0.0)
        if test_r < 0.0 or val_r < 0.0 or (test_r + val_r) <= 0.0 or (test_r + val_r) >= 1.0:
            raise ValueError(
                f"Invalid split ratios: test_size={test_r}, val_size={val_r}. "
                "Both must be >= 0, their sum must be > 0 and < 1.0."
            )

        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise DatasetNotFoundError(f"Dataset {dataset_id} not found")

        project_id = str(record["project_id"])
        parent_name = str(record.get("name") or dataset_id)
        prefix = (name_prefix or "").strip() or parent_name

        file_path = resolve_storage_path(record.get("file_path"))
        if not file_path or not file_path.exists():
            cand = DATASETS_DIR / project_id / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing: {record.get('file_path')}")

        with np.load(str(file_path), allow_pickle=False) as npz:
            npz_contents = {k: npz[k] for k in npz.files}

        primary_arr = npz_contents.get("data")
        if primary_arr is None:
            primary_arr = npz_contents.get("X_seq")
        if primary_arr is None:
            primary_arr = npz_contents.get("X_tabular")
        if primary_arr is None:
            raise ValueError("Dataset contains no data arrays to split.")

        if primary_arr.ndim == 0:
            raise ValueError("Dataset must have at least 2 samples to split.")
        n_rows = int(primary_arr.shape[0])
        min_required = 3 if (test_r > 0.0 and val_r > 0.0) else 2
        if n_rows < min_required:
            raise ValueError(
                f"Dataset has only {n_rows} sample(s); at least {min_required} required for this split."
            )

        labels_arr = npz_contents.get("labels")
        if labels_arr is None:
            labels_arr = npz_contents.get("y")

        # Resolve sample_ids & extra_columns from parent lineage BEFORE slicing so children are self-contained
        try:
            parent_sample_ids = DataManager.load_sample_ids(dataset_id, expected_count=n_rows)
        except Exception:
            parent_sample_ids = [str(i) for i in range(n_rows)]
        if len(parent_sample_ids) < n_rows:
            parent_sample_ids = list(parent_sample_ids) + [str(i) for i in range(len(parent_sample_ids), n_rows)]
        elif len(parent_sample_ids) > n_rows:
            parent_sample_ids = list(parent_sample_ids[:n_rows])

        try:
            parent_extra_cols = DataManager.load_extra_columns(dataset_id, expected_count=n_rows)
        except Exception:
            parent_extra_cols = {}

        parent_meta = record.get("metadata") or {}
        if isinstance(parent_meta, str):
            try:
                parent_meta = json.loads(parent_meta)
            except Exception:
                parent_meta = {}

        export_only_cols = parent_meta.get("export_only_columns", [])
        if "export_only_columns_json" in npz_contents:
            try:
                parsed_eo = json.loads(str(npz_contents["export_only_columns_json"].item()))
                if isinstance(parsed_eo, list):
                    export_only_cols = parsed_eo
            except Exception:
                pass

        train_idx, val_idx, test_idx, split_info = compute_train_val_test_split(
            n_samples=n_rows,
            val_split=val_r,
            test_split=test_r,
            shuffle=shuffle,
            seed=seed,
            stratify=stratify,
            labels=labels_arr if stratify else None,
        )

        role_indices: List[Tuple[str, np.ndarray]] = [("train", train_idx)]
        if val_idx is not None and len(val_idx) > 0:
            role_indices.append(("val", val_idx))
        if test_idx is not None and len(test_idx) > 0:
            role_indices.append(("test", test_idx))

        dest_dir = DATASETS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()
        file_format = str(record.get("file_format") or "npz")
        has_header = bool(record.get("has_header", False))
        label_col = record.get("label_col")

        splits_out: Dict[str, Dict[str, Any]] = {}
        created_datasets: List[Dict[str, Any]] = []

        # Row-aligned array keys to slice; other scalar/metadata keys copied verbatim
        row_aligned_keys = {"data", "X_seq", "X_tabular", "labels", "y", "region_labels"}

        with get_db_connection() as conn:
            for role, idx in role_indices:
                child_id = str(uuid.uuid4())
                child_name = f"{prefix}_{role}"
                child_path = dest_dir / f"{child_id}.npz"

                child_npz: Dict[str, Any] = {}
                for k, arr in npz_contents.items():
                    if k in ("sample_ids", "extra_columns_json", "export_only_columns_json", "source_row_indices", "is_synthetic"):
                        continue
                    if k in row_aligned_keys and hasattr(arr, "ndim") and arr.ndim >= 1 and arr.shape[0] == n_rows:
                        child_npz[k] = arr[idx]
                    elif hasattr(arr, "ndim") and arr.ndim >= 1 and arr.shape[0] == n_rows:
                        child_npz[k] = arr[idx]
                    else:
                        child_npz[k] = arr

                sliced_sids = np.array([parent_sample_ids[int(i)] for i in idx], dtype=str)
                child_npz["sample_ids"] = sliced_sids
                child_npz["source_row_indices"] = np.asarray(idx, dtype=np.int64)
                child_npz["export_only_columns_json"] = np.array(json.dumps(export_only_cols))

                sliced_extra: Dict[str, List[str]] = {}
                for col_name, col_vals in parent_extra_cols.items():
                    if isinstance(col_vals, list) and len(col_vals) >= n_rows:
                        sliced_extra[col_name] = [str(col_vals[int(i)]) for i in idx]
                if sliced_extra:
                    child_npz["extra_columns_json"] = np.array(json.dumps(sliced_extra))

                np.savez_compressed(str(child_path), **child_npz)

                child_data = child_npz.get("data")
                if child_data is None:
                    child_data = child_npz.get("X_seq")
                if child_data is None:
                    child_data = child_npz.get("X_tabular")
                child_rows = int(len(idx))
                child_cols = int(child_data.shape[1]) if (child_data is not None and child_data.ndim >= 2) else int(record.get("col_count") or 0)

                # Recompute basic stats for the child slice
                stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
                if child_data is not None and child_data.size > 0:
                    finite_vals = child_data[np.isfinite(child_data)]
                    if len(finite_vals) > 0:
                        stats = {
                            "min": float(np.min(finite_vals)),
                            "max": float(np.max(finite_vals)),
                            "mean": float(np.mean(finite_vals)),
                            "std": float(np.std(finite_vals)),
                        }

                # Build self-contained metadata (do NOT copy top-level original_dataset_id / parent_dataset_id
                # so resolve_dataset_chain stays on the self-contained child slice and never mismatches row count)
                child_meta = {
                    k: v for k, v in parent_meta.items()
                    if k not in ("original_dataset_id", "parent_dataset_id", "source_feature_id")
                }
                child_meta["row_count"] = child_rows
                child_meta["num_rows"] = child_rows
                child_meta["col_count"] = child_cols
                child_meta["num_cols"] = child_cols
                child_meta["sample_ids_count"] = child_rows
                child_meta["stats"] = stats
                child_meta["export_only_columns"] = list(export_only_cols)
                if sliced_extra:
                    child_meta["extra_columns"] = list(sliced_extra.keys())
                if "X_seq" in child_npz and hasattr(child_npz["X_seq"], "shape"):
                    child_meta["seq_shape"] = list(child_npz["X_seq"].shape)
                if "X_tabular" in child_npz and hasattr(child_npz["X_tabular"], "shape"):
                    child_meta["tabular_shape"] = list(child_npz["X_tabular"].shape)
                child_meta["split_info"] = {
                    "source_dataset_id": dataset_id,
                    "source_dataset_name": parent_name,
                    "split_role": role,
                    "seed": split_info["seed"],
                    "shuffle": split_info["shuffle"],
                    "stratify_requested": split_info["stratify_requested"],
                    "stratify_applied": split_info["stratify_applied"],
                    "ratio": round(child_rows / n_rows, 4),
                    "total_source_rows": n_rows,
                    "requested_ratios": {
                        "train": round(1.0 - val_r - test_r, 4),
                        "val": val_r,
                        "test": test_r,
                    },
                }
                child_meta["derived_from_kind"] = "split"

                conn.execute(
                    """
                    INSERT INTO datasets (
                        id, project_id, name, file_path, file_format,
                        row_count, col_count, has_header, label_col,
                        created_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        child_id, project_id, child_name, str(child_path), file_format,
                        child_rows, child_cols, 1 if has_header else 0, label_col,
                        now, json.dumps(child_meta)
                    ),
                )

                entry = {
                    "dataset_id": child_id,
                    "id": child_id,
                    "name": child_name,
                    "role": role,
                    "row_count": child_rows,
                    "col_count": child_cols,
                    "ratio": round(child_rows / n_rows, 4),
                }
                splits_out[role] = entry
                created_datasets.append(entry)

            conn.commit()

        return {
            "parent_dataset_id": dataset_id,
            "parent_name": parent_name,
            "total_rows": n_rows,
            "seed": split_info["seed"],
            "shuffle": split_info["shuffle"],
            "stratify_requested": split_info["stratify_requested"],
            "stratify_applied": split_info["stratify_applied"],
            "split_info": split_info,
            "splits": splits_out,
            "created_datasets": created_datasets,
        }

    @staticmethod
    def _load_balance_context(dataset_id: str) -> Dict[str, Any]:
        """Loads dataset record, NPZ contents, primary array, 1D labels, extra columns, and metadata."""
        from app.services.balance_utils import normalize_group_value

        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise DatasetNotFoundError(f"Dataset {dataset_id} not found")

        project_id = str(record["project_id"])
        parent_name = str(record.get("name") or dataset_id)

        file_path = resolve_storage_path(record.get("file_path"))
        if not file_path or not file_path.exists():
            cand = DATASETS_DIR / project_id / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing: {record.get('file_path')}")

        with np.load(str(file_path), allow_pickle=False) as npz:
            npz_contents = {k: npz[k] for k in npz.files}

        primary_key = None
        primary_arr = None
        for k in ("data", "X_seq", "X_tabular"):
            if k in npz_contents:
                primary_key = k
                primary_arr = npz_contents[k]
                break
        if primary_arr is None:
            raise ValueError("Dataset contains no data arrays.")

        n_rows = int(primary_arr.shape[0]) if primary_arr.ndim >= 1 else 0

        labels_arr = npz_contents.get("labels")
        if labels_arr is None:
            labels_arr = npz_contents.get("y")

        usable_labels_1d = None
        if labels_arr is not None and hasattr(labels_arr, "ndim"):
            if labels_arr.ndim == 1 and len(labels_arr) == n_rows:
                usable_labels_1d = labels_arr
            elif labels_arr.ndim == 2 and labels_arr.shape[0] == n_rows and labels_arr.shape[1] == 1:
                usable_labels_1d = labels_arr.reshape(-1)

        try:
            extra_cols = DataManager.load_extra_columns(dataset_id, expected_count=n_rows)
        except Exception:
            extra_cols = {}

        parent_meta = record.get("metadata") or {}
        if isinstance(parent_meta, str):
            try:
                parent_meta = json.loads(parent_meta)
            except Exception:
                parent_meta = {}

        columns_data: Dict[str, List[Any]] = {}
        available_columns: List[Dict[str, Any]] = []

        if usable_labels_1d is not None:
            label_vals = usable_labels_1d.tolist()
            columns_data["label"] = label_vals
            available_columns.append({
                "name": "label",
                "source": "label",
                "unique_count": len({normalize_group_value(v) for v in label_vals}),
            })

        for col_name, col_vals in extra_cols.items():
            if col_name in columns_data:
                continue
            vals_list = list(col_vals)
            columns_data[col_name] = vals_list
            available_columns.append({
                "name": col_name,
                "source": "extra_column",
                "unique_count": len({normalize_group_value(v) for v in vals_list}),
            })

        return {
            "record": record,
            "project_id": project_id,
            "parent_name": parent_name,
            "file_path": file_path,
            "npz_contents": npz_contents,
            "primary_key": primary_key,
            "primary_arr": primary_arr,
            "n_rows": n_rows,
            "labels_arr": labels_arr,
            "extra_cols": extra_cols,
            "parent_meta": parent_meta,
            "columns_data": columns_data,
            "available_columns": available_columns,
        }

    @staticmethod
    def get_balance_preview(
        dataset_id: str,
        balance_columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Inspects available label and extra/metadata columns for balancing and returns
        the current group frequency distribution and split-role metadata.
        """
        from app.services.balance_utils import VALID_BALANCE_STRATEGIES, compute_group_keys

        ctx = DataManager._load_balance_context(dataset_id)
        n_rows = ctx["n_rows"]
        primary_arr = ctx["primary_arr"]
        parent_meta = ctx["parent_meta"]
        columns_data = ctx["columns_data"]
        available_columns = ctx["available_columns"]

        split_info = parent_meta.get("split_info") if isinstance(parent_meta, dict) else None
        split_role = split_info.get("split_role") if isinstance(split_info, dict) else None
        is_split_child = bool(split_role == "train")

        requested = [str(c).strip() for c in (balance_columns or []) if str(c).strip()]
        if requested:
            selected_columns = requested
        elif "label" in columns_data:
            selected_columns = ["label"]
        elif available_columns:
            selected_columns = [available_columns[0]["name"]]
        else:
            selected_columns = []

        if selected_columns and n_rows > 0:
            _, distribution = compute_group_keys(columns_data, selected_columns, n_samples=n_rows)
            counts = list(distribution.values())
            num_groups = len(distribution)
            min_count = int(min(counts)) if counts else 0
            max_count = int(max(counts)) if counts else 0
            median_count = max(1, int(round(float(np.median(counts))))) if counts else 0
        else:
            distribution = {}
            num_groups = 0
            min_count = 0
            max_count = 0
            median_count = 0

        return {
            "dataset_id": dataset_id,
            "name": ctx["parent_name"],
            "total_rows": n_rows,
            "shape": list(primary_arr.shape),
            "available_columns": available_columns,
            "selected_columns": selected_columns,
            "distribution": distribution,
            "num_groups": num_groups,
            "min_count": min_count,
            "max_count": max_count,
            "median_count": median_count,
            "is_split_child": is_split_child,
            "split_role": split_role,
            "valid_strategies": list(VALID_BALANCE_STRATEGIES),
        }

    @staticmethod
    def balance_dataset(
        dataset_id: str,
        balance_columns: List[str],
        strategy: str = "undersample",
        target_count: Optional[int] = None,
        seed: Optional[int] = 42,
        noise_std: float = 0.01,
        k_neighbors: int = 5,
        shuffle: bool = True,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Creates a new persistent balanced dataset from a registered dataset using one or more
        label / extra-metadata columns and a deterministic balancing strategy, preserving
        aligned labels, extra columns, unique sample IDs, and schema metadata.
        """
        from app.services.balance_utils import (
            compute_group_keys,
            balance_samples,
            make_unique_sample_ids,
        )

        ctx = DataManager._load_balance_context(dataset_id)
        record = ctx["record"]
        project_id = ctx["project_id"]
        parent_name = ctx["parent_name"]
        npz_contents = ctx["npz_contents"]
        primary_key = ctx["primary_key"]
        primary_arr = ctx["primary_arr"]
        n_rows = ctx["n_rows"]
        parent_extra_cols = ctx["extra_cols"]
        parent_meta = ctx["parent_meta"]
        columns_data = ctx["columns_data"]

        if n_rows == 0:
            raise ValueError("Cannot balance an empty dataset (0 samples).")

        clean_cols = [str(c).strip() for c in (balance_columns or []) if str(c).strip()]
        if not clean_cols:
            raise ValueError("At least one balance column must be specified.")
        missing_cols = [c for c in clean_cols if c not in columns_data]
        if missing_cols:
            raise ValueError(
                f"Balance column(s) not found in dataset: {', '.join(missing_cols)}."
            )

        group_keys, _ = compute_group_keys(columns_data, clean_cols, n_samples=n_rows)
        bal_res = balance_samples(
            primary_arr,
            group_keys,
            strategy=strategy,
            target_count=target_count,
            seed=seed,
            noise_std=noise_std,
            k_neighbors=k_neighbors,
            shuffle=shuffle,
        )

        X_bal = bal_res["X_balanced"]
        source_indices = bal_res["source_indices"]
        is_synthetic = bal_res["is_synthetic"]
        before_distribution = bal_res["before_distribution"]
        after_distribution = bal_res["after_distribution"]
        resolved_strategy = bal_res["strategy"]
        resolved_target = bal_res["target_count"]
        n_before = bal_res["n_before"]
        n_after = bal_res["n_after"]
        n_synthetic = bal_res["n_synthetic"]
        n_duplicated = bal_res["n_duplicated"]

        # Resolve parent sample_ids so balanced child is self-contained
        try:
            parent_sample_ids = DataManager.load_sample_ids(dataset_id, expected_count=n_rows)
        except Exception:
            parent_sample_ids = [str(i) for i in range(n_rows)]
        if len(parent_sample_ids) < n_rows:
            parent_sample_ids = list(parent_sample_ids) + [str(i) for i in range(len(parent_sample_ids), n_rows)]
        elif len(parent_sample_ids) > n_rows:
            parent_sample_ids = list(parent_sample_ids[:n_rows])

        export_only_cols = parent_meta.get("export_only_columns", [])
        if "export_only_columns_json" in npz_contents:
            try:
                parsed_eo = json.loads(str(npz_contents["export_only_columns_json"].item()))
                if isinstance(parsed_eo, list):
                    export_only_cols = parsed_eo
            except Exception:
                pass

        new_id = str(uuid.uuid4())
        child_name = name.strip() if (name and name.strip()) else f"{parent_name}_balanced_{resolved_strategy}"
        dest_dir = DATASETS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        child_path = dest_dir / f"{new_id}.npz"

        row_aligned_keys = {"data", "X_seq", "X_tabular", "labels", "y", "region_labels"}
        child_npz: Dict[str, Any] = {}
        for k, arr in npz_contents.items():
            if k in ("sample_ids", "extra_columns_json", "export_only_columns_json", "source_row_indices", "is_synthetic"):
                continue
            if k == primary_key:
                child_npz[k] = X_bal
            elif (
                k == "X_seq"
                and primary_key == "data"
                and n_synthetic > 0
                and hasattr(arr, "ndim")
                and arr.ndim >= 2
                and arr.shape[0] == n_rows
                and int(np.prod(arr.shape[1:])) == int(np.prod(X_bal.shape[1:]))
            ):
                child_npz[k] = X_bal.reshape((n_after,) + arr.shape[1:]).astype(arr.dtype, copy=False)
            elif k in row_aligned_keys and hasattr(arr, "ndim") and arr.ndim >= 1 and arr.shape[0] == n_rows:
                child_npz[k] = arr[source_indices]
            elif hasattr(arr, "ndim") and arr.ndim >= 1 and arr.shape[0] == n_rows:
                child_npz[k] = arr[source_indices]
            else:
                child_npz[k] = arr

        sample_ids_bal = make_unique_sample_ids(parent_sample_ids, source_indices, is_synthetic)
        child_npz["sample_ids"] = np.array(sample_ids_bal, dtype=str)
        is_synthetic_arr = np.asarray(is_synthetic, dtype=bool)
        source_row_indices_arr = np.where(
            is_synthetic_arr, -1, np.asarray(source_indices, dtype=np.int64)
        ).astype(np.int64)
        child_npz["source_row_indices"] = source_row_indices_arr
        child_npz["is_synthetic"] = is_synthetic_arr
        child_npz["export_only_columns_json"] = np.array(json.dumps(export_only_cols))

        extra_columns_bal: Dict[str, List[str]] = {}
        for col_name, col_vals in parent_extra_cols.items():
            if isinstance(col_vals, list) and len(col_vals) >= n_rows:
                extra_columns_bal[col_name] = [str(col_vals[int(i)]) for i in source_indices]
        if extra_columns_bal:
            child_npz["extra_columns_json"] = np.array(json.dumps(extra_columns_bal))

        np.savez_compressed(str(child_path), **child_npz)

        child_data = child_npz.get("data")
        if child_data is None:
            child_data = child_npz.get("X_seq")
        if child_data is None:
            child_data = child_npz.get("X_tabular")
        child_rows = int(n_after)
        child_cols = (
            int(child_data.shape[1])
            if (child_data is not None and child_data.ndim >= 2)
            else int(record.get("col_count") or 0)
        )

        stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        if child_data is not None and child_data.size > 0:
            finite_vals = child_data[np.isfinite(child_data)]
            if len(finite_vals) > 0:
                stats = {
                    "min": float(np.min(finite_vals)),
                    "max": float(np.max(finite_vals)),
                    "mean": float(np.mean(finite_vals)),
                    "std": float(np.std(finite_vals)),
                }

        parent_split_info = parent_meta.get("split_info") if isinstance(parent_meta, dict) else None
        parent_split_role = parent_split_info.get("split_role") if isinstance(parent_split_info, dict) else None
        is_train_split = (parent_split_role == "train")

        balance_info = {
            "source_dataset_id": dataset_id,
            "source_dataset_name": parent_name,
            "balance_columns": clean_cols,
            "strategy": resolved_strategy,
            "target_count": resolved_target,
            "seed": bal_res["seed"],
            "noise_std": float(noise_std),
            "k_neighbors": int(k_neighbors),
            "shuffle": bool(shuffle),
            "before_distribution": before_distribution,
            "after_distribution": after_distribution,
            "n_before": n_before,
            "n_after": n_after,
            "n_synthetic": n_synthetic,
            "n_duplicated": n_duplicated,
        }
        if not is_train_split:
            balance_info["split_recommended_before_balancing"] = True

        child_meta = {
            k: v for k, v in parent_meta.items()
            if k not in ("original_dataset_id", "parent_dataset_id", "source_feature_id")
        }
        child_meta["row_count"] = child_rows
        child_meta["num_rows"] = child_rows
        child_meta["col_count"] = child_cols
        child_meta["num_cols"] = child_cols
        child_meta["sample_ids_count"] = child_rows
        child_meta["stats"] = stats
        child_meta["export_only_columns"] = list(export_only_cols)
        if extra_columns_bal:
            child_meta["extra_columns"] = list(extra_columns_bal.keys())
        if "X_seq" in child_npz and hasattr(child_npz["X_seq"], "shape"):
            child_meta["seq_shape"] = list(child_npz["X_seq"].shape)
        if "X_tabular" in child_npz and hasattr(child_npz["X_tabular"], "shape"):
            child_meta["tabular_shape"] = list(child_npz["X_tabular"].shape)
        child_meta["balance_info"] = balance_info
        child_meta["derived_from_kind"] = "balanced"
        if not is_train_split:
            child_meta["split_recommended_before_balancing"] = True

        now = datetime.now(timezone.utc).isoformat()
        file_format = str(record.get("file_format") or "npz")
        has_header = bool(record.get("has_header", False))
        label_col = record.get("label_col")

        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, project_id, name, file_path, file_format,
                    row_count, col_count, has_header, label_col,
                    created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id, project_id, child_name, str(child_path), file_format,
                    child_rows, child_cols, 1 if has_header else 0, label_col,
                    now, json.dumps(child_meta),
                ),
            )
            conn.commit()

        return {
            "dataset_id": new_id,
            "id": new_id,
            "project_id": project_id,
            "name": child_name,
            "file_path": str(child_path),
            "file_format": file_format,
            "row_count": child_rows,
            "num_rows": child_rows,
            "col_count": child_cols,
            "num_cols": child_cols,
            "has_header": has_header,
            "label_col": label_col,
            "created_at": now,
            "metadata": child_meta,
            "before_distribution": before_distribution,
            "after_distribution": after_distribution,
            "balance_info": balance_info,
        }

    @staticmethod
    def shuffle_dataset(
        dataset_id: str,
        n_shuffles: int = 1,
        seed: Optional[int] = 42,
        mode: str = "full",
        group_by: Optional[str] = None,
        shuffle_group_order: bool = False,
        block_size: int = 10,
        shuffle_within_blocks: bool = False,
        preserve_head: int = 0,
        preserve_tail: int = 0,
        avoid_identity: bool = False,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Creates a new persistent dataset with rows deterministically shuffled across n_shuffles
        sequential passes while keeping all row-aligned arrays (2D/3D signals, labels,
        sample_ids, extra columns) strictly synchronized and recording source_row_indices.
        """
        from app.services.shuffle_utils import (
            compute_shuffle_permutation,
            apply_permutation_to_array,
        )

        record = DataManager.get_dataset(dataset_id)
        if not record:
            raise DatasetNotFoundError(f"Dataset {dataset_id} not found")

        project_id = str(record["project_id"])
        parent_name = str(record.get("name") or dataset_id)

        file_path = resolve_storage_path(record.get("file_path"))
        if not file_path or not file_path.exists():
            cand = DATASETS_DIR / project_id / f"{dataset_id}.npz"
            if cand.exists():
                file_path = cand
            else:
                raise FileNotFoundError(f"Dataset file missing: {record.get('file_path')}")

        with np.load(str(file_path), allow_pickle=False) as npz:
            npz_contents = {k: npz[k] for k in npz.files}

        primary_arr = npz_contents.get("data")
        if primary_arr is None:
            primary_arr = npz_contents.get("X_seq")
        if primary_arr is None:
            primary_arr = npz_contents.get("X_tabular")
        if primary_arr is None or not hasattr(primary_arr, "ndim") or primary_arr.ndim == 0:
            raise ValueError("Dataset contains no row-aligned data arrays to shuffle.")

        n_rows = int(primary_arr.shape[0])

        # Load parent sample_ids, extra_columns, and export_only_columns BEFORE permuting
        try:
            parent_sample_ids = DataManager.load_sample_ids(dataset_id, expected_count=n_rows)
        except Exception:
            parent_sample_ids = [str(i) for i in range(n_rows)]
        if len(parent_sample_ids) < n_rows:
            parent_sample_ids = list(parent_sample_ids) + [str(i) for i in range(len(parent_sample_ids), n_rows)]
        elif len(parent_sample_ids) > n_rows:
            parent_sample_ids = list(parent_sample_ids[:n_rows])

        try:
            parent_extra_cols = DataManager.load_extra_columns(dataset_id, expected_count=n_rows)
        except Exception:
            parent_extra_cols = {}

        parent_meta = record.get("metadata") or {}
        if isinstance(parent_meta, str):
            try:
                parent_meta = json.loads(parent_meta)
            except Exception:
                parent_meta = {}

        export_only_cols = parent_meta.get("export_only_columns", [])
        if "export_only_columns_json" in npz_contents:
            try:
                parsed_eo = json.loads(str(npz_contents["export_only_columns_json"].item()))
                if isinstance(parsed_eo, list):
                    export_only_cols = parsed_eo
            except Exception:
                pass

        norm_mode = str(mode or "full").strip().lower()
        clean_group_by = str(group_by).strip() if group_by is not None else ""
        group_keys: Optional[List[Any]] = None
        resolved_group_by: Optional[str] = None

        if norm_mode == "within_groups":
            if clean_group_by.lower() in ("", "label", "labels"):
                labels_arr = npz_contents.get("labels")
                if labels_arr is None:
                    labels_arr = npz_contents.get("y")
                if labels_arr is None or not hasattr(labels_arr, "ndim"):
                    raise ValueError(
                        "Cannot shuffle mode='within_groups' by label because the dataset has no labels."
                    )
                if labels_arr.ndim == 1 and len(labels_arr) == n_rows:
                    group_keys = labels_arr.tolist()
                elif labels_arr.ndim == 2 and labels_arr.shape[0] == n_rows and labels_arr.shape[1] == 1:
                    group_keys = labels_arr.reshape(-1).tolist()
                else:
                    raise ValueError(
                        f"Dataset labels shape {tuple(labels_arr.shape)} cannot be used as group keys for {n_rows} rows."
                    )
                resolved_group_by = "label"
            else:
                if clean_group_by not in parent_extra_cols:
                    raise ValueError(
                        f"Group column '{clean_group_by}' not found in dataset extra columns."
                    )
                col_vals = parent_extra_cols[clean_group_by]
                if not isinstance(col_vals, list) or len(col_vals) < n_rows:
                    raise ValueError(
                        f"Group column '{clean_group_by}' does not have {n_rows} aligned values."
                    )
                group_keys = col_vals[:n_rows]
                resolved_group_by = clean_group_by

        shuf_res = compute_shuffle_permutation(
            n_samples=n_rows,
            n_shuffles=n_shuffles,
            seed=seed,
            mode=norm_mode,
            group_keys=group_keys,
            shuffle_group_order=shuffle_group_order,
            block_size=block_size,
            shuffle_within_blocks=shuffle_within_blocks,
            preserve_head=preserve_head,
            preserve_tail=preserve_tail,
            avoid_identity=avoid_identity,
        )
        perm = shuf_res["permutation"]

        new_id = str(uuid.uuid4())
        child_name = name.strip() if (name and name.strip()) else f"{parent_name}_shuffled_{shuf_res['n_shuffles']}x"
        dest_dir = DATASETS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        child_path = dest_dir / f"{new_id}.npz"

        row_aligned_keys = {"data", "X_seq", "X_tabular", "labels", "y", "region_labels"}
        child_npz: Dict[str, Any] = {}
        for k, arr in npz_contents.items():
            if k in ("sample_ids", "extra_columns_json", "export_only_columns_json", "source_row_indices", "is_synthetic"):
                continue
            if k in row_aligned_keys and hasattr(arr, "ndim") and arr.ndim >= 1 and arr.shape[0] == n_rows:
                child_npz[k] = apply_permutation_to_array(arr, perm)
            elif hasattr(arr, "ndim") and arr.ndim >= 1 and arr.shape[0] == n_rows:
                child_npz[k] = apply_permutation_to_array(arr, perm)
            else:
                child_npz[k] = arr

        shuffled_sids = np.array([parent_sample_ids[int(i)] for i in perm], dtype=str)
        child_npz["sample_ids"] = shuffled_sids
        child_npz["source_row_indices"] = perm.astype(np.int64)
        child_npz["export_only_columns_json"] = np.array(json.dumps(export_only_cols))

        shuffled_extra: Dict[str, List[str]] = {}
        for col_name, col_vals in parent_extra_cols.items():
            if isinstance(col_vals, list) and len(col_vals) >= n_rows:
                shuffled_extra[col_name] = [str(col_vals[int(i)]) for i in perm]
        if shuffled_extra:
            child_npz["extra_columns_json"] = np.array(json.dumps(shuffled_extra))

        DataManager._save_npz_atomically(child_path, child_npz)

        child_data = child_npz.get("data")
        if child_data is None:
            child_data = child_npz.get("X_seq")
        if child_data is None:
            child_data = child_npz.get("X_tabular")
        child_rows = int(n_rows)
        child_cols = (
            int(child_data.shape[1])
            if (child_data is not None and child_data.ndim >= 2)
            else int(record.get("col_count") or 0)
        )

        stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        if child_data is not None and child_data.size > 0:
            finite_vals = child_data[np.isfinite(child_data)]
            if len(finite_vals) > 0:
                stats = {
                    "min": float(np.min(finite_vals)),
                    "max": float(np.max(finite_vals)),
                    "mean": float(np.mean(finite_vals)),
                    "std": float(np.std(finite_vals)),
                }

        shuffle_info = {
            "source_dataset_id": dataset_id,
            "source_dataset_name": parent_name,
            "n_shuffles": shuf_res["n_shuffles"],
            "seed": shuf_res["seed"],
            "mode": shuf_res["mode"],
            "group_by": resolved_group_by,
            "shuffle_group_order": bool(shuffle_group_order) if norm_mode == "within_groups" else False,
            "block_size": shuf_res["block_size"],
            "shuffle_within_blocks": bool(shuffle_within_blocks) if norm_mode == "block" else False,
            "preserve_head": shuf_res["preserve_head"],
            "preserve_tail": shuf_res["preserve_tail"],
            "avoid_identity": bool(avoid_identity),
            "group_count": shuf_res["group_count"],
            "n_samples": shuf_res["n_samples"],
            "moved_count": shuf_res["moved_count"],
            "fixed_points": shuf_res["fixed_points"],
            "displacement_mean": shuf_res["displacement_mean"],
            "is_identity": shuf_res["is_identity"],
        }

        # Strip top-level parent pointers so resolve_dataset_chain stays on the self-contained
        # shuffled child and never walks up to unshuffled parent sample_ids / extra_columns.
        child_meta = {
            k: v for k, v in parent_meta.items()
            if k not in ("original_dataset_id", "parent_dataset_id", "source_feature_id")
        }
        child_meta["row_count"] = child_rows
        child_meta["num_rows"] = child_rows
        child_meta["col_count"] = child_cols
        child_meta["num_cols"] = child_cols
        child_meta["sample_ids_count"] = child_rows
        child_meta["stats"] = stats
        child_meta["export_only_columns"] = list(export_only_cols)
        if shuffled_extra:
            child_meta["extra_columns"] = list(shuffled_extra.keys())
        if "X_seq" in child_npz and hasattr(child_npz["X_seq"], "shape"):
            child_meta["seq_shape"] = list(child_npz["X_seq"].shape)
        if "X_tabular" in child_npz and hasattr(child_npz["X_tabular"], "shape"):
            child_meta["tabular_shape"] = list(child_npz["X_tabular"].shape)
        child_meta["shuffle_info"] = shuffle_info
        child_meta["derived_from_kind"] = "shuffled"

        now = datetime.now(timezone.utc).isoformat()
        file_format = str(record.get("file_format") or "npz")
        has_header = bool(record.get("has_header", False))
        label_col = record.get("label_col")

        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, project_id, name, file_path, file_format,
                    row_count, col_count, has_header, label_col,
                    created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id, project_id, child_name, str(child_path), file_format,
                    child_rows, child_cols, 1 if has_header else 0, label_col,
                    now, json.dumps(child_meta),
                ),
            )
            conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (now, project_id),
            )
            conn.commit()

        return {
            "dataset_id": new_id,
            "id": new_id,
            "project_id": project_id,
            "name": child_name,
            "file_path": str(child_path),
            "file_format": file_format,
            "row_count": child_rows,
            "num_rows": child_rows,
            "col_count": child_cols,
            "num_cols": child_cols,
            "has_header": has_header,
            "label_col": label_col,
            "created_at": now,
            "metadata": child_meta,
            "shuffle_info": shuffle_info,
        }
