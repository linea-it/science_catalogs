"""Define the input preparation contract for LSDB processing."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from typing import Any


@dataclass(frozen=True)
class PreparedHatsInput:
    """Describe a HATS catalog ready for processing."""

    catalog_path: Path
    temporary_dir: Path | None = None

    @property
    def temporary(self) -> bool:
        """Return whether this input owns a temporary directory."""
        return self.temporary_dir is not None

    def cleanup(self) -> None:
        """Remove the directory owned by this input, if it still exists."""
        if self.temporary_dir is not None:
            try:
                rmtree(self.temporary_dir)
            except FileNotFoundError:
                if self.temporary_dir.exists():
                    raise


class HatsConverter:
    """Convert supported input files into a HATS catalog."""

    def convert(
        self,
        input_files: list[str],
        input_config: Mapping[str, Any],
        working_dir: Path,
        client=None,
    ) -> PreparedHatsInput:
        """Create an intermediate HATS catalog."""
        from hats.io.validation import is_valid_catalog
        from hats_import.catalog.arguments import ImportArguments
        from hats_import.catalog.file_readers import ParquetPyarrowReader
        from hats_import.pipeline import pipeline_with_client
        from pyarrow import types as arrow_types
        from pyarrow.parquet import read_schema

        from science_catalogs.utils.io_readers import HDF5_SUFFIXES, detect_and_read, iter_hdf5_blocks
        from science_catalogs.utils.writers import (
            _HATS_CLIENT_CLOSE_TIMEOUT_SECONDS,
            _create_hats_client,
        )

        ra_column = input_config.get("ra_col")
        dec_column = input_config.get("dec_col")
        if not input_files:
            raise ValueError("At least one input file is required")
        if not all(isinstance(name, str) and name.strip() for name in (ra_column, dec_column)):
            raise ValueError("HATS conversion requires input.ra_col and input.dec_col")

        run_dir = Path(mkdtemp(prefix="input-hats-", dir=working_dir))
        staging_dir = run_dir / "staging"
        catalog_path = run_dir / "catalog"
        safe_to_clean = True
        try:
            parquet_paths = []
            for index, path in enumerate(map(Path, input_files)):
                suffix = path.suffix.lower()
                if suffix in {".parquet", ".pq", ".parq"}:
                    parts = [path]
                else:
                    frames = (
                        iter_hdf5_blocks(path)
                        if suffix in HDF5_SUFFIXES
                        else (detect_and_read(str(path), columns=None),)
                    )
                    staging_dir.mkdir(exist_ok=True)
                    parts = []
                    for block, frame in enumerate(frames):
                        parquet_path = staging_dir / f"part-{index:06d}-{block:06d}.parquet"
                        frame.to_parquet(parquet_path, index=False)
                        parts.append(parquet_path)
                        del frame

                for parquet_path in parts:
                    schema = read_schema(parquet_path)
                    for column in (ra_column, dec_column):
                        if schema.names.count(column) != 1:
                            raise ValueError(f"{path}: expected exactly one column named {column!r}")
                        dtype = schema.field(column).type
                        if not (arrow_types.is_integer(dtype) or arrow_types.is_floating(dtype)):
                            raise ValueError(
                                f"{path}: coordinate column {column!r} must be numeric, got {dtype}"
                            )
                    parquet_paths.append(parquet_path)

            args = ImportArguments(
                input_file_list=parquet_paths,
                file_reader=ParquetPyarrowReader(),
                ra_column=ra_column,
                dec_column=dec_column,
                output_path=run_dir,
                output_artifact_name=catalog_path.name,
            )

            hats_client = _create_hats_client(client)
            safe_to_clean = False
            import_error = None
            try:
                with hats_client.as_current():
                    pipeline_with_client(args, hats_client)
            except BaseException as exc:
                import_error = exc
                raise
            finally:
                try:
                    hats_client.close(timeout=_HATS_CLIENT_CLOSE_TIMEOUT_SECONDS)
                    safe_to_clean = True
                except Exception as exc:
                    message = f"Could not close the HATS import client. Preserved {run_dir}."
                    if import_error is None:
                        raise RuntimeError(message) from exc
                    import_error.add_note(f"{message} Close error: {exc}")

            if not is_valid_catalog(catalog_path):
                raise RuntimeError(f"HATS import produced an invalid catalog: {catalog_path}")
            if staging_dir.exists():
                rmtree(staging_dir)
            return PreparedHatsInput(catalog_path=catalog_path, temporary_dir=run_dir)
        except BaseException as exc:
            if safe_to_clean:
                try:
                    rmtree(run_dir)
                except OSError as cleanup_error:
                    exc.add_note(f"Could not remove {run_dir}: {cleanup_error}")
            raise


class InputPreparer:
    """Prepare an input catalog for LSDB processing."""

    def prepare(
        self,
        input_source: Mapping[str, Any],
        input_config: Mapping[str, Any],
        working_dir: Path,
        client=None,
    ) -> PreparedHatsInput:
        """Resolve the input as a HATS catalog."""
        source = input_source.get("source")

        if source == "hats":
            return PreparedHatsInput(
                catalog_path=Path(input_source["catalog_path"]),
            )

        if source == "files":
            return HatsConverter().convert(
                input_files=input_source["input_files"],
                input_config=input_config,
                working_dir=working_dir,
                client=client,
            )

        raise ValueError(f"Unsupported input source: {source!r}")
