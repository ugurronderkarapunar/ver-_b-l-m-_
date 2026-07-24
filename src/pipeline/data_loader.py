"""
Multi-format data loader with validation and metadata extraction.

Supports: CSV, Excel (xlsx/xls), JSON, Parquet
Features:
- Automatic encoding detection
- Type inference and validation
- Memory usage optimization
- Metadata extraction (shape, dtypes, missing count, cardinality)
"""

import io
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union
from dataclasses import dataclass, field

import pandas as pd
import numpy as np
import streamlit as st


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class DataLoadResult:
    """Container for loaded DataFrame and its metadata."""
    df: pd.DataFrame
    file_name: str
    file_format: str
    file_size_mb: float
    shape: Tuple[int, int]
    memory_usage_mb: float
    dtypes: Dict[str, str]
    missing_summary: Dict[str, Any]
    cardinality: Dict[str, int]
    numeric_columns: list
    categorical_columns: list
    datetime_columns: list
    text_columns: list

    def to_summary_text(self) -> str:
        """Generate a text summary for DeepSeek prompt."""
        lines = [
            f"Dosya: {self.file_name} ({self.file_format}, {self.file_size_mb:.2f} MB)",
            f"Boyut: {self.shape[0]} satır, {self.shape[1]} sütun",
            f"Bellek Kullanımı: {self.memory_usage_mb:.2f} MB",
            "",
            "--- Sütun Tipleri ---",
        ]
        for col, dtype in self.dtypes.items():
            lines.append(f"  {col}: {dtype}")

        lines.append("")
        lines.append("--- Eksik Veri Özeti ---")
        lines.append(f"  Toplam eksik hücre: {self.missing_summary['total_missing']}")
        lines.append(f"  Eksik oranı: %{self.missing_summary['missing_percentage']:.2f}")
        if self.missing_summary["columns_with_missing"]:
            lines.append("  Eksik olan sütunlar:")
            for col, pct in self.missing_summary["columns_with_missing"].items():
                lines.append(f"    - {col}: %{pct:.1f}")

        lines.append("")
        lines.append("--- Kardinalite (Unique Değer Sayısı) ---")
        for col, card in sorted(self.cardinality.items(), key=lambda x: x[1], reverse=True)[:10]:
            lines.append(f"  {col}: {card}")

        lines.append("")
        lines.append("--- İstatistiksel Özet (Sayısal Sütunlar) ---")
        if self.numeric_columns:
            desc = self.df[self.numeric_columns].describe().to_string()
            lines.append(desc)
        else:
            lines.append("  Sayısal sütun bulunamadı.")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loader Functions
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Load data from various file formats with validation.

    Usage:
        loader = DataLoader(max_file_size_mb=200)
        result = loader.load(uploaded_file)
        st.dataframe(result.df.head())
    """

    MAX_FILE_SIZE_MB = 200
    ENCODINGS_TO_TRY = ["utf-8", "utf-8-sig", "latin-1", "iso-8859-9", "cp1254", "cp1252"]

    def __init__(self, max_file_size_mb: int = 200):
        self.max_file_size_mb = max_file_size_mb

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def load(self, uploaded_file) -> DataLoadResult:
        """
        Load a Streamlit UploadedFile into a validated DataFrame.

        Args:
            uploaded_file: st.file_uploader() return value.

        Returns:
            DataLoadResult with DataFrame and metadata.

        Raises:
            ValueError: If file format is unsupported or file is empty.
        """
        file_name = uploaded_file.name
        file_format = self._detect_format(file_name)

        # Read file bytes
        file_bytes = uploaded_file.read()
        file_size_mb = len(file_bytes) / (1024 * 1024)

        if file_size_mb > self.max_file_size_mb:
            raise ValueError(
                f"Dosya boyutu ({file_size_mb:.1f} MB) maksimum limiti "
                f"({self.max_file_size_mb} MB) aşıyor."
            )

        # Parse based on format
        df = self._parse_bytes(file_bytes, file_format)
        if df.empty:
            raise ValueError("Dosya boş veya okunabilir veri içermiyor.")

        # Optimize memory
        df = self._optimize_memory(df)

        # Build metadata
        return self._build_result(df, file_name, file_format, file_size_mb)

    # -------------------------------------------------------------------
    # Format Detection & Parsing
    # -------------------------------------------------------------------

    @staticmethod
    def _detect_format(file_name: str) -> str:
        """Detect file format from extension."""
        ext = Path(file_name).suffix.lower()
        format_map = {
            ".csv": "csv",
            ".tsv": "tsv",
            ".txt": "csv",
            ".xlsx": "excel",
            ".xls": "excel",
            ".json": "json",
            ".parquet": "parquet",
        }
        fmt = format_map.get(ext)
        if fmt is None:
            raise ValueError(
                f"Desteklenmeyen dosya formatı: {ext}. "
                f"Desteklenenler: {list(format_map.keys())}"
            )
        return fmt

    def _parse_bytes(self, file_bytes: bytes, file_format: str) -> pd.DataFrame:
        """Parse raw bytes into DataFrame based on format."""
        buffer = io.BytesIO(file_bytes)

        if file_format == "csv":
            return self._read_csv_robust(buffer)
        elif file_format == "tsv":
            return self._read_csv_robust(buffer, sep="\t")
        elif file_format == "excel":
            return pd.read_excel(buffer, engine="openpyxl")
        elif file_format == "json":
            return self._read_json_robust(file_bytes)
        elif file_format == "parquet":
            return pd.read_parquet(buffer)
        else:
            raise ValueError(f"Bilinmeyen format: {file_format}")

    def _read_csv_robust(self, buffer: io.BytesIO, sep: str = ",") -> pd.DataFrame:
        """
        Try multiple encodings and delimiters to parse CSV robustly.

        Returns the most successful parse (most columns, least errors).
        """
        best_df = None
        best_cols = 0
        last_error = None

        for encoding in self.ENCODINGS_TO_TRY:
            try:
                buffer.seek(0)
                # Try to sniff delimiter
                sample = buffer.read(10000).decode(encoding, errors="replace")
                buffer.seek(0)
                # Fallback: just try given separator
                df = pd.read_csv(
                    buffer,
                    sep=sep,
                    encoding=encoding,
                    on_bad_lines="skip",
                    low_memory=False,
                )
                if len(df.columns) > best_cols:
                    best_df = df
                    best_cols = len(df.columns)
            except Exception as e:
                last_error = e
                continue

        if best_df is None:
            raise ValueError(
                f"CSV dosyası hiçbir encoding ile okunamadı. "
                f"Son hata: {last_error}"
            )

        return best_df

    @staticmethod
    def _read_json_robust(file_bytes: bytes) -> pd.DataFrame:
        """Handle both list-of-dicts and line-delimited JSON."""
        try:
            # Try standard JSON
            return pd.read_json(io.BytesIO(file_bytes))
        except ValueError:
            # Try line-delimited JSON (JSONL)
            try:
                return pd.read_json(io.BytesIO(file_bytes), lines=True)
            except ValueError as e:
                raise ValueError(f"JSON dosyası okunamadı: {e}")

    # -------------------------------------------------------------------
    # Memory Optimization
    # -------------------------------------------------------------------

    @staticmethod
    def _optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
        """
        Downcast numeric types to reduce memory usage.

        - int64 → int32/16/8 where possible
        - float64 → float32 where precision allows
        - object → category for low-cardinality columns
        """
        df = df.copy()

        for col in df.columns:
            col_type = df[col].dtype

            # Optimize integers
            if pd.api.types.is_integer_dtype(col_type):
                c_min, c_max = df[col].min(), df[col].max()
                if c_min >= 0:
                    if c_max < 255:
                        df[col] = df[col].astype(np.uint8)
                    elif c_max < 65535:
                        df[col] = df[col].astype(np.uint16)
                    elif c_max < 4294967295:
                        df[col] = df[col].astype(np.uint32)
                else:
                    if c_min > -128 and c_max < 127:
                        df[col] = df[col].astype(np.int8)
                    elif c_min > -32768 and c_max < 32767:
                        df[col] = df[col].astype(np.int16)
                    elif c_min > -2147483648 and c_max < 2147483647:
                        df[col] = df[col].astype(np.int32)

            # Optimize floats
            elif pd.api.types.is_float_dtype(col_type):
                df[col] = pd.to_numeric(df[col], downcast="float")

            # Optimize objects → category
            elif col_type == "object":
                n_unique = df[col].nunique()
                n_total = len(df[col])
                if n_unique / n_total < 0.5:  # Less than 50% unique
                    df[col] = df[col].astype("category")

        return df

    # -------------------------------------------------------------------
    # Metadata Extraction
    # -------------------------------------------------------------------

    @staticmethod
    def _build_result(
        df: pd.DataFrame,
        file_name: str,
        file_format: str,
        file_size_mb: float,
    ) -> DataLoadResult:
        """Extract metadata and build DataLoadResult."""
        # Column classification
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["category", "object", "bool"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()
        text_cols = [
            col for col in categorical_cols
            if df[col].nunique() > 50 and df[col].dtype == "object"
        ]

        # Missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        total_cells = df.shape[0] * df.shape[1]
        missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0
        cols_with_missing = {
            col: round(missing_counts[col] / len(df) * 100, 1)
            for col in df.columns
            if missing_counts[col] > 0
        }

        # Cardinality
        cardinality = {col: df[col].nunique() for col in df.columns}

        return DataLoadResult(
            df=df,
            file_name=file_name,
            file_format=file_format,
            file_size_mb=file_size_mb,
            shape=df.shape,
            memory_usage_mb=df.memory_usage(deep=True).sum() / (1024 * 1024),
            dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
            missing_summary={
                "total_missing": int(total_missing),
                "missing_percentage": round(missing_pct, 2),
                "columns_with_missing": cols_with_missing,
            },
            cardinality=cardinality,
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            datetime_columns=datetime_cols,
            text_columns=text_cols,
        )
