"""Tests for prepare_catalog input resolution."""

from pathlib import Path

import dask.dataframe as dd
import pandas as pd
import pytest

from science_catalogs.catalog import (
    _is_hats_catalog_path,
    _preflight_input_source,
    _resolve_input_source,
    prepare_catalog,
    write_catalog,
)


def _base_cfg():
    return {
        "input": {
            "ra_col": "ra",
            "dec_col": "dec",
            "user_selected_cols": ["object_id", "ra", "dec", "MAG_G_DERED", "MAGERR_G"],
            "col_pattern": "MAG_BAND_DERED",
            "err_pattern": "MAGERR_BAND",
            "selected_bands": ["G"],
            "band_case": "lower_case",
            "keep_input_columns_after_filters_or_transformations": False,
        },
        "output": {
            "col_final_pattern": "mag_BAND",
            "err_final_pattern": "magerr_BAND",
            "band_case": "lower_case",
        },
    }


def test_resolve_input_source_defaults_to_files(tmp_path):
    """Treat a regular directory catalog_path as a file collection."""
    first = tmp_path / "part1.csv"
    second = tmp_path / "part2.csv"
    first.write_text("id\n1\n", encoding="utf-8")
    second.write_text("id\n2\n", encoding="utf-8")

    resolved = _resolve_input_source(
        {
            "catalog_path": str(tmp_path),
            "catalog_pattern": "*.csv",
        }
    )

    assert resolved["source"] == "files"
    assert set(resolved["input_files"]) == {str(first), str(second)}


def test_resolve_input_source_accepts_single_file(tmp_path):
    """Treat a single file catalog_path as a one-file catalog input."""
    input_file = tmp_path / "part1.parquet"
    input_file.write_text("placeholder", encoding="utf-8")

    resolved = _resolve_input_source({"catalog_path": str(input_file)})

    assert resolved["source"] == "files"
    assert resolved["input_files"] == [str(input_file)]


def test_resolve_input_source_detects_hats(monkeypatch, tmp_path):
    """Treat a valid HATS directory as an LSDB-opened input."""
    monkeypatch.setattr("science_catalogs.catalog._is_hats_catalog_path", lambda path: True)

    resolved = _resolve_input_source({"catalog_path": str(tmp_path)})

    assert resolved["source"] == "hats"
    assert resolved["catalog_path"] == str(tmp_path)


@pytest.mark.parametrize(
    ("valid_catalog", "valid_collection"),
    [(True, False), (False, True)],
    ids=["hats-catalog", "hats-collection"],
)
def test_hats_input_detection_accepts_catalogs_and_collections(
    monkeypatch,
    tmp_path,
    valid_catalog,
    valid_collection,
):
    """Recognize both supported HATS directory layouts as catalog inputs."""
    monkeypatch.setattr("hats.io.validation.is_valid_catalog", lambda path: valid_catalog)
    monkeypatch.setattr("hats.io.validation.is_valid_collection", lambda path: valid_collection)

    assert _is_hats_catalog_path(tmp_path) is True


def test_resolve_input_source_requires_catalog_path():
    """Reject configs without the unified input path."""
    with pytest.raises(ValueError, match="input.catalog_path is required"):
        _resolve_input_source({})


def test_prepare_catalog_disables_legacy_photometry_transforms_by_default(monkeypatch, tmp_path):
    """Require legacy magnitude and dereddening transformations to be explicit opt-ins."""
    input_path = tmp_path / "input.csv"
    input_path.write_text("ra,dec\n10.0,-20.0\n", encoding="utf-8")
    captured = {}

    def fake_decide(input_cfg, compute_mag, compute_dered, dust_cfg):
        captured["flags"] = (compute_mag, compute_dered)
        return "_demo", False, False, False

    monkeypatch.setattr("science_catalogs.catalog.decide_suffix_and_flags", fake_decide)
    monkeypatch.setattr("science_catalogs.catalog.configure_dustmaps_path", lambda dust, client=None: None)
    monkeypatch.setattr("science_catalogs.catalog.reorder_and_rechunk", lambda ddf, output_cfg, **kwargs: ddf)

    prepared = prepare_catalog(
        "unused.yml",
        config={
            "input": {
                "catalog_path": str(input_path),
                "user_selected_cols": ["ra", "dec"],
                "ra_col": "ra",
                "dec_col": "dec",
            },
            "output": {},
        },
        working_dir=tmp_path,
    )
    try:
        result = prepared.ddf.compute()
    finally:
        prepared.close()

    assert captured["flags"] == (False, False)
    assert result.to_dict("records") == [{"ra": 10.0, "dec": -20.0}]


def test_preflight_batches_files_and_reads_parquet_footer_counts(tmp_path):
    """Build a compact graph and exact partition sizes without reading table data."""
    for index in range(5):
        pd.DataFrame({"value": [index, index + 1]}).to_parquet(tmp_path / f"part{index}.parq")

    source = _preflight_input_source(
        {
            "input": {
                "catalog_path": str(tmp_path),
                "catalog_pattern": "*.parq",
                "files_per_partition": 2,
                "parquet_metadata_workers": 2,
            },
            "output": {"target_rows_per_part": 3},
        }
    )

    assert [len(batch) for batch in source["file_batches"]] == [2, 2, 1]
    assert source["partition_row_counts"] == [4, 4, 2]


def test_preflight_defaults_to_one_file_per_partition(tmp_path):
    """Favor bounded worker memory when no file grouping is configured."""
    for index in range(3):
        (tmp_path / f"part{index}.csv").write_text("value\n1\n", encoding="utf-8")

    source = _preflight_input_source(
        {
            "input": {"catalog_path": str(tmp_path), "catalog_pattern": "*.csv"},
            "output": {},
        }
    )

    assert [len(batch) for batch in source["file_batches"]] == [1, 1, 1]


def test_preflight_defaults_to_eight_parquet_metadata_workers(tmp_path, monkeypatch):
    """Bound concurrent footer access when metadata concurrency is omitted."""
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "part.parq")
    captured = {}

    class _InlineExecutor:
        def __init__(self, max_workers):
            captured["max_workers"] = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def map(self, function, values):
            return map(function, values)

    monkeypatch.setattr("science_catalogs.catalog.ThreadPoolExecutor", _InlineExecutor)

    source = _preflight_input_source(
        {
            "input": {"catalog_path": str(tmp_path), "catalog_pattern": "*.parq"},
            "output": {"target_rows_per_part": 1},
        }
    )

    assert captured["max_workers"] == 8
    assert source["partition_row_counts"] == [1]


def test_preflight_does_not_use_source_counts_when_filter_removes_rows(tmp_path, monkeypatch):
    """Fall back to computed processed lengths when filters invalidate footer counts."""
    pd.DataFrame({"keep": [True, False]}).to_parquet(tmp_path / "part.parq")
    monkeypatch.setattr(
        "science_catalogs.catalog._parquet_batch_row_count",
        lambda paths: (_ for _ in ()).throw(AssertionError("footer count should not be read")),
    )

    source = _preflight_input_source(
        {
            "input": {
                "catalog_path": str(tmp_path),
                "catalog_pattern": "*.parq",
                "filter": {"enabled": True, "column": "keep", "value": True},
            },
            "output": {"target_rows_per_part": 1},
        }
    )

    assert source["partition_row_counts"] is None


def test_prepare_catalog_converts_multiple_files(tmp_path):
    """Convert all discovered files and keep their intermediate available until close."""
    first = tmp_path / "part1.csv"
    second = tmp_path / "part2.csv"
    first.write_text("id,ra,dec\n1,10.0,-20.0\n", encoding="utf-8")
    second.write_text("id,ra,dec\n2,11.0,-21.0\n", encoding="utf-8")
    config = {
        "input": {
            "catalog_path": str(tmp_path),
            "catalog_pattern": "*.csv",
            "ra_col": "ra",
            "dec_col": "dec",
        },
        "photometry": {"enabled": False},
    }

    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    intermediate = prepared.prepared_input.catalog_path
    try:
        assert prepared.input_files == [str(first), str(second)]
        assert intermediate.is_dir()
        assert sorted(prepared.ddf.compute()["id"]) == [1, 2]
    finally:
        prepared.close()

    assert not intermediate.parent.exists()
    assert first.is_file() and second.is_file()


def test_prepare_catalog_reads_hats_input(monkeypatch, tmp_path):
    """Open an existing HATS catalog and process it lazily per partition."""
    hats_path = tmp_path / "demo_hats_catalog"
    hats_path.mkdir()

    cfg = _base_cfg()
    cfg["input"].update(
        {
            "catalog_path": str(hats_path),
        }
    )

    source_df = pd.DataFrame(
        {
            "object_id": [1, 2],
            "ra": [10.0, 11.0],
            "dec": [-20.0, -21.0],
            "MAG_G_DERED": [22.5, 23.0],
            "MAGERR_G": [0.1, 0.2],
        }
    )
    calls = {}
    fake_client = object()

    class _LsdbBackedDataFrame:
        """Expose the LSDB conversion surface that regressed with clear_divisions."""

        def __init__(self, ddf):
            self._ddf = ddf
            self._meta = ddf._meta

        def to_delayed(self):
            return self._ddf.to_delayed()

        def clear_divisions(self):
            raise AssertionError("clear_divisions must not be called on an LSDB-backed dataframe")

    class _FakeProcessedCatalog:
        def __init__(self, ddf):
            self._ddf = ddf

        def to_dask_dataframe(self):
            return _LsdbBackedDataFrame(self._ddf)

    class _FakeCatalog:
        def __init__(self, ddf):
            self._ddf = ddf

        def to_dask_dataframe(self):
            return self._ddf

        def map_partitions(self, func, *args, **kwargs):
            calls["map_partitions_kwargs"] = dict(kwargs)
            meta = kwargs.pop("meta")
            mapped = self._ddf.map_partitions(func, *args, meta=meta, **kwargs)
            return _FakeProcessedCatalog(mapped)

    monkeypatch.setattr("science_catalogs.catalog.configure_dustmaps_path", lambda dust, client=None: None)
    monkeypatch.setattr(
        "science_catalogs.catalog.decide_suffix_and_flags",
        lambda *args, **kwargs: ("_demo", False, False, False),
    )
    monkeypatch.setattr("science_catalogs.catalog._is_hats_catalog_path", lambda path: True)
    monkeypatch.setattr("science_catalogs.catalog.reorder_and_rechunk", lambda ddf, output_cfg, **kwargs: ddf)

    def fake_open_lsdb_catalog(path, client=None, **kwargs):
        calls["path"] = path
        calls["client"] = client
        calls["columns"] = kwargs.get("columns")
        return _FakeCatalog(dd.from_pandas(source_df, npartitions=2))

    monkeypatch.setattr("science_catalogs.catalog.open_lsdb_catalog", fake_open_lsdb_catalog)

    prepared = prepare_catalog("unused.yml", config=cfg, client=fake_client)
    result = prepared.ddf.compute()

    assert prepared.input_files == [str(hats_path)]
    assert Path(calls["path"]) == hats_path
    prepared.close()
    assert hats_path.is_dir()
    assert calls["client"] is fake_client
    assert calls["columns"] == ["object_id", "ra", "dec", "MAG_G_DERED", "MAGERR_G"]
    assert "transform_divisions" not in calls["map_partitions_kwargs"]
    assert "clear_divisions" not in calls["map_partitions_kwargs"]
    assert isinstance(prepared.ddf.to_delayed(), list)
    assert prepared.ddf.known_divisions is False
    assert list(result.columns) == ["object_id", "ra", "dec", "mag_g", "magerr_g"]
    assert len(result) == 2


def test_prepare_catalog_reads_parquet_input_as_delayed_partitions(tmp_path):
    """Keep Parquet inputs as an iterable collection of dataframe partitions."""
    input_path = tmp_path / "input.parquet"
    pd.DataFrame(
        {
            "object_id": [1, 2],
            "ra": [10.0, 11.0],
            "dec": [-20.0, -21.0],
        }
    ).to_parquet(input_path)
    cfg = {
        "input": {
            "catalog_path": str(input_path),
            "user_selected_cols": ["object_id", "ra", "dec"],
            "ra_col": "ra",
            "dec_col": "dec",
        },
        "photometry": {"enabled": False},
        "output": {},
    }

    prepared = prepare_catalog("unused.yml", config=cfg, working_dir=tmp_path)
    try:
        result = prepared.ddf.compute()
    finally:
        prepared.close()

    assert isinstance(prepared.ddf.to_delayed(), list)
    assert result.sort_values("object_id").to_dict("records") == [
        {"object_id": 1, "ra": 10.0, "dec": -20.0},
        {"object_id": 2, "ra": 11.0, "dec": -21.0},
    ]


def test_prepare_catalog_converts_hdf5_in_blocks(tmp_path, monkeypatch):
    """Read the writer's HDF5 layout through more than one staging block."""
    from science_catalogs.utils import io_readers
    from science_catalogs.utils.writers import _write_pdf

    source = pd.DataFrame({"object_id": [1, 2, 3], "ra": [10.0, 11.0, 12.0], "dec": [-20.0, -21.0, -22.0]})
    path = _write_pdf(source, str(tmp_path), "input", 0, "h5", None)
    read_blocks = io_readers.iter_hdf5_blocks

    def read_small_blocks(path, columns):
        return read_blocks(path, columns, rows_per_block=2)

    monkeypatch.setattr(io_readers, "iter_hdf5_blocks", read_small_blocks)
    config = {
        "input": {"catalog_path": path, "ra_col": "ra", "dec_col": "dec"},
        "photometry": {"enabled": False},
    }
    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        actual = prepared.ddf.compute().sort_values("object_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[source.columns], source, check_dtype=False)
    finally:
        prepared.close()


def test_prepare_catalog_reads_all_hats_columns_by_default(monkeypatch, tmp_path, caplog):
    """Request all HATS columns when no explicit column selection is configured."""
    hats_path = tmp_path / "demo_hats_catalog"
    hats_path.mkdir()

    cfg = {
        "input": {
            "catalog_path": str(hats_path),
            "ra_col": "ra",
            "dec_col": "dec",
            "selected_bands": [],
        },
        "output": {},
    }
    source_df = pd.DataFrame({"ra": [10.0], "dec": [-20.0], "value": [1]})
    calls = {}

    class _FakeCatalog:
        def __init__(self, ddf):
            self._ddf = ddf

        def to_dask_dataframe(self):
            return self._ddf

        def map_partitions(self, func, *args, **kwargs):
            meta = kwargs.pop("meta")
            mapped = self._ddf.map_partitions(func, *args, meta=meta, **kwargs)
            return _FakeCatalog(mapped)

    monkeypatch.setattr("science_catalogs.catalog.configure_dustmaps_path", lambda dust, client=None: None)
    monkeypatch.setattr(
        "science_catalogs.catalog.decide_suffix_and_flags",
        lambda *args, **kwargs: ("_demo", False, False, False),
    )
    monkeypatch.setattr("science_catalogs.catalog._is_hats_catalog_path", lambda path: True)
    monkeypatch.setattr("science_catalogs.catalog.reorder_and_rechunk", lambda ddf, output_cfg, **kwargs: ddf)

    def fake_open_lsdb_catalog(path, client=None, **kwargs):
        calls["columns"] = kwargs.get("columns")
        return _FakeCatalog(dd.from_pandas(source_df, npartitions=1))

    monkeypatch.setattr("science_catalogs.catalog.open_lsdb_catalog", fake_open_lsdb_catalog)

    with caplog.at_level("WARNING"):
        prepared = prepare_catalog("unused.yml", config=cfg)
    result = prepared.ddf.compute()

    assert calls["columns"] == "all"
    assert list(result.columns) == ["ra", "dec", "value"]
    assert "will read every column" in caplog.text
    assert "very high memory use" in caplog.text


def test_prepare_catalog_uses_programmatic_config_on_file_workers(tmp_path):
    """Use one config for metadata inference and delayed file processing."""
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,ra,dec\n1,10.0,-20.0\n", encoding="utf-8")
    config_path = tmp_path / "different-on-disk.yml"
    config_path.write_text("unexpected_root_key: true\n", encoding="utf-8")
    cfg = {
        "metadata": {"release": "TEST"},
        "input": {
            "catalog_path": str(input_path),
            "user_selected_cols": ["id", "ra", "dec"],
            "ra_col": "ra",
            "dec_col": "dec",
        },
        "photometry": {"enabled": False},
        "output": {},
    }

    prepared = prepare_catalog(str(config_path), config=cfg, working_dir=tmp_path)
    try:
        result = prepared.ddf.compute()
    finally:
        prepared.close()

    assert result.to_dict("records") == [{"id": 1, "ra": 10.0, "dec": -20.0}]


def test_prepare_catalog_applies_cone_before_projection(tmp_path):
    """Select across RA zero and omit coordinates from the requested output."""
    path = tmp_path / "input.csv"
    path.write_text("id,ra,dec\n1,359.9,0\n2,0.1,0\n3,20,0\n", encoding="utf-8")
    config = {
        "input": {
            "catalog_path": str(path),
            "ra_col": "ra",
            "dec_col": "dec",
            "user_selected_cols": ["id"],
            "spatial_filter": {"type": "cone", "ra": 0, "dec": 0, "radius": 12, "unit": "arcmin"},
        },
        "photometry": {"enabled": False},
    }

    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        actual = prepared.ddf.compute()
        assert list(actual.columns) == ["id"]
        assert sorted(actual["id"]) == [1, 2]
    finally:
        prepared.close()


@pytest.mark.parametrize(("values", "expected"), [(3828, [1]), ([3828, 3830], [1, 3]), (99, [])])
def test_prepare_catalog_applies_tract_before_projection(tmp_path, values, expected):
    """Select matching rows by a custom tract column and project it out afterward."""
    path = tmp_path / "input.csv"
    path.write_text(
        "id,ra,dec,region_id\n1,10.0,0.0,3828\n2,11.0,0.0,3829\n3,12.0,0.0,3830\n",
        encoding="utf-8",
    )
    config = {
        "input": {
            "catalog_path": str(path),
            "ra_col": "ra",
            "dec_col": "dec",
            "user_selected_cols": ["id"],
            "spatial_filter": {"type": "tract", "column": "region_id", "values": values},
        },
        "photometry": {"enabled": False},
    }

    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        actual = prepared.ddf.compute()
        assert list(actual.columns) == ["id"]
        assert sorted(actual["id"]) == expected
    finally:
        prepared.close()


def test_prepare_catalog_named_field_matches_explicit_cone(tmp_path):
    """Reuse one HATS catalog and obtain the same rows for both cone definitions."""
    source = tmp_path / "input.csv"
    source.write_text(
        "id,ra,dec\n1,150.1,2.1\n2,151.0,2.1\n3,160.0,2.1\n",
        encoding="utf-8",
    )
    config = {
        "input": {"catalog_path": str(source), "ra_col": "ra", "dec_col": "dec"},
        "photometry": {"enabled": False},
    }
    original = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        config["input"]["catalog_path"] = str(original.prepared_input.catalog_path)
        config["input"]["user_selected_cols"] = ["id"]
        filters = (
            {"type": "named_field", "name": "DDF COSMOS"},
            {"type": "cone", "ra": 150.1, "dec": 2.1, "radius": 2.15},
        )
        for spatial_filter in filters:
            config["input"]["spatial_filter"] = spatial_filter
            prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
            try:
                result = prepared.ddf.compute()
                assert list(result.columns) == ["id"]
                assert sorted(result["id"]) == [1, 2]
            finally:
                prepared.close()
            assert original.prepared_input.catalog_path.is_dir()
    finally:
        original.close()


def test_prepare_catalog_preserves_original_parquet_index(tmp_path):
    """Materialize the scientific ID instead of the HATS spatial index."""
    source = tmp_path / "indexed.parquet"
    pd.DataFrame(
        {"ra": [10.0], "dec": [-20.0], "x": [2.5]},
        index=pd.Index([812], name="object_id"),
    ).to_parquet(source)
    config = {
        "input": {
            "catalog_path": str(source),
            "ra_col": "ra",
            "dec_col": "dec",
            "is_id_in_index": True,
            "user_selected_cols": ["ra", "dec", "x"],
        },
        "photometry": {"enabled": False},
    }
    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        result = prepared.ddf.compute()
        assert list(result.columns) == ["object_id", "ra", "dec", "x"]
        assert result["object_id"].tolist() == [812]
    finally:
        prepared.close()


@pytest.mark.parametrize(
    ("spatial_filter", "output"),
    [
        ({"type": "cone", "ra": 190, "dec": 20, "radius": 0.001}, {}),
        ({"type": "tract", "values": [99]}, {"target_rows_per_part": 10}),
    ],
    ids=["cone-outside-coverage", "tract-with-rechunking"],
)
def test_prepare_catalog_empty_filter_preserves_schema(tmp_path, spatial_filter, output):
    """Return a typed empty frame for both spatial and row-level empty selections."""
    source = tmp_path / "objects.parquet"
    frame = pd.DataFrame({"object_id": [812], "ra": [10.0], "dec": [-20.0], "tract": [1]})
    frame.to_parquet(source)
    config = {
        "input": {
            "catalog_path": str(source),
            "ra_col": "ra",
            "dec_col": "dec",
            "user_selected_cols": ["object_id", "ra"],
            "spatial_filter": spatial_filter,
        },
        "photometry": {"enabled": False},
        "output": output,
    }
    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        result = prepared.ddf.compute()
        assert result.empty
        assert list(result.columns) == ["object_id", "ra"]
        assert result.dtypes["object_id"].kind == "i"
        assert result.dtypes["ra"].kind == "f"
    finally:
        prepared.close()


def test_prepare_catalog_projects_fits_before_loading_vector_column(tmp_path):
    """Only read requested scalar columns and columns required by conversion or filtering."""
    from astropy.io import fits

    source = tmp_path / "objects.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="id", format="K", array=[812, 813]),
            fits.Column(name="ra", format="D", array=[10.0, 11.0]),
            fits.Column(name="dec", format="D", array=[-20.0, -21.0]),
            fits.Column(name="tract", format="K", array=[1, 2]),
            fits.Column(name="vector", format="2D", array=[[1.0, 2.0], [3.0, 4.0]]),
        ]
    ).writeto(source)
    config = {
        "input": {
            "catalog_path": str(source),
            "ra_col": "ra",
            "dec_col": "dec",
            "user_selected_cols": ["id"],
            "spatial_filter": {"type": "tract", "values": 1},
        },
        "photometry": {"enabled": False},
    }
    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        assert prepared.ddf.compute().to_dict("records") == [{"id": 812}]
    finally:
        prepared.close()


def test_prepare_catalog_cleans_intermediate_when_tract_column_is_missing(tmp_path):
    """Remove the converted input if building the filter graph fails."""
    source = tmp_path / "objects.parquet"
    pd.DataFrame({"ra": [10.0], "dec": [-20.0]}).to_parquet(source)
    config = {
        "input": {
            "catalog_path": str(source),
            "ra_col": "ra",
            "dec_col": "dec",
            "spatial_filter": {"type": "tract", "column": "missing_tract", "values": 1},
        },
        "photometry": {"enabled": False},
    }
    with pytest.raises(ValueError, match="missing_tract.*missing from the catalog"):
        prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    assert not list(tmp_path.glob("input-hats-*"))
    assert source.is_file()


def test_empty_cone_cannot_replace_existing_hats_collection(tmp_path):
    """Reject an empty HATS output before removing the previous collection."""
    from hats.io.validation import is_valid_collection

    source = tmp_path / "objects.parquet"
    pd.DataFrame({"id": [812], "ra": [10.0], "dec": [-20.0]}).to_parquet(source)
    config = {
        "input": {"catalog_path": str(source), "ra_col": "ra", "dec_col": "dec"},
        "photometry": {"enabled": False},
        "output": {"save_as": "hats", "hats_artifact_name": "objects", "on_existing": "replace"},
    }
    output_dir = str(tmp_path / "output")
    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        (collection_path,) = write_catalog(prepared, output_dir)
    finally:
        prepared.close()
    assert is_valid_collection(collection_path)

    config["input"]["spatial_filter"] = {"type": "cone", "ra": 190, "dec": 20, "radius": 0.001}
    prepared = prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    try:
        with pytest.raises(ValueError, match="HATS collection from a catalog with zero rows"):
            write_catalog(prepared, output_dir)
    finally:
        prepared.close()
    assert is_valid_collection(collection_path)


def test_prepare_catalog_cleans_intermediate_for_invalid_rechunk_order(tmp_path):
    """Remove temporary input when order validation fails before submitting reads."""
    source = tmp_path / "objects.parquet"
    pd.DataFrame({"ra": [10.0], "dec": [-20.0]}).to_parquet(source)
    config = {
        "input": {"catalog_path": str(source), "ra_col": "ra", "dec_col": "dec"},
        "photometry": {"enabled": False},
        "output": {"target_rows_per_part": 10, "order_by": "missing"},
    }

    with pytest.raises(ValueError, match="order_by columns not found"):
        prepare_catalog("unused.yml", config=config, working_dir=tmp_path)
    assert not list(tmp_path.glob("input-hats-*"))
