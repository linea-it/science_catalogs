"""File readers and format detection."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

HDF5_SUFFIXES = frozenset({".h5", ".hdf5"})


def _pandas_fixed_table(handle, path):
    """Find a single pandas fixed-format frame and its row count."""
    import h5py

    for name, node in handle.items():
        if not isinstance(node, h5py.Group):
            continue
        if node.attrs.get("pandas_type") not in {"frame", b"frame"}:
            continue
        if len(handle) != 1:
            raise ValueError(f"{path}: expected one HDF5 table, found {list(handle)}")
        if any(dataset.attrs.get("CLASS") in {"VLARRAY", b"VLARRAY"} for dataset in node.values()):
            raise ValueError(
                f"{path}: pandas fixed tables with variable-length arrays cannot be read in blocks"
            )
        return name, len(node["axis1"])
    return None


def iter_hdf5_blocks(path, columns=None, *, rows_per_block=100_000):
    """Yield row slices from a single HDF5 table."""
    import h5py

    if rows_per_block <= 0:
        raise ValueError("rows_per_block must be positive")

    names = None if columns is None else list(columns)
    with h5py.File(path, "r") as handle:
        fixed_table = _pandas_fixed_table(handle, path)

    if fixed_table is not None:
        key, row_count = fixed_table
        with pd.HDFStore(path, mode="r") as store:
            for start in range(0, max(row_count, 1), rows_per_block):
                stop = min(start + rows_per_block, row_count)
                frame = store.select(key, start=start, stop=stop)
                if names is not None:
                    missing = [name for name in names if name not in frame.columns]
                    if missing:
                        raise ValueError(f"{path}: missing columns {missing}")
                    frame = frame.loc[:, names]
                yield frame
        return

    with h5py.File(path, "r") as handle:
        table = handle
        if len(handle) == 1:
            child = next(iter(handle.values()))
            if isinstance(child, h5py.Group):
                table = child
        if len(table) == 0 or not all(
            isinstance(dataset, h5py.Dataset) and dataset.ndim == 1 for dataset in table.values()
        ):
            raise ValueError(f"{path}: expected one HDF5 table of 1-D columns, found {list(handle)}")
        lengths = {len(dataset) for dataset in table.values()}
        if len(lengths) != 1:
            raise ValueError(f"{path}: HDF5 columns must have equal row counts")
        names = list(table) if names is None else names
        missing = [name for name in names if name not in table]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")

        row_count = lengths.pop()
        for start in range(0, max(row_count, 1), rows_per_block):
            stop = min(start + rows_per_block, row_count)
            yield pd.DataFrame(
                {name: _as_native_endian(table[name][start:stop]) for name in names},
                index=pd.RangeIndex(start, stop),
            )


def iter_indexed_parquet_blocks(path, columns=None):
    """Read Parquet blocks with their original pandas index."""
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as parquet:
        index_metadata = (parquet.schema_arrow.pandas_metadata or {}).get("index_columns", [])
        range_index = next((entry for entry in index_metadata if isinstance(entry, dict)), None)
        offset = 0
        for batch in parquet.iter_batches(columns=columns, use_pandas_metadata=True):
            frame = batch.to_pandas()
            if not index_metadata or range_index is not None:
                start = range_index["start"] if range_index else 0
                step = range_index["step"] if range_index else 1
                name = range_index["name"] if range_index else None
                frame.index = pd.RangeIndex(
                    start + offset * step, start + (offset + len(frame)) * step, step, name=name
                )
                offset += len(frame)
            yield frame


def _as_native_endian(values):
    """Return an array that pandas can handle on the current platform."""
    array = np.asarray(values)
    if array.dtype.byteorder in {"=", "|"}:
        return array
    return array.astype(array.dtype.newbyteorder("="), copy=False)


def read_fits_to_df_no_fix(filename, columns=None):
    """Read a FITS table into a dataframe."""
    with fits.open(filename, memmap=True) as hdul:
        data = hdul[1].data
        selected_columns = list(columns) if columns is not None and len(columns) > 0 else data.names
        df = pd.DataFrame({column: _as_native_endian(data[column]) for column in selected_columns})
    return df


def detect_and_read(path: str, columns: Iterable[str] | None):
    """Read CSV/Parquet/FITS files based on their extension."""
    suffix = Path(path).suffix.lower()
    columns = list(columns) if columns else None

    if suffix == ".csv":
        return pd.read_csv(path, usecols=columns)
    if suffix in {".parquet", ".pq", ".parq"}:
        try:
            return pd.read_parquet(path, columns=columns)
        except Exception:
            return pd.read_csv(path, usecols=columns)
    if suffix in {".fits", ".fit"}:
        return read_fits_to_df_no_fix(path, columns=columns)

    raise ValueError(f"Unsupported input file extension '{suffix}' for {path}")


__all__ = ["detect_and_read", "read_fits_to_df_no_fix"]
