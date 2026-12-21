"""Tests for spatial configuration parsing."""

import pytest

from science_catalogs.spatial import (
    ConeFilterConfig,
    NamedFieldFilterConfig,
    TractFilterConfig,
    parse_spatial_filter,
)


def test_parse_spatial_filter_modes():
    """Parse the frontend's three modes and apply their defaults."""
    assert parse_spatial_filter(None) is None
    assert parse_spatial_filter({"type": "cone", "ra": 0, "dec": -90, "radius": 180}) == ConeFilterConfig(
        0, -90, 180
    )
    assert parse_spatial_filter(
        {"type": "cone", "ra": 359.9, "dec": 90, "radius": 10800, "unit": "arcmin"}
    ) == (ConeFilterConfig(359.9, 90, 10800, "arcmin"))
    assert parse_spatial_filter({"type": "tract", "values": 0}) == TractFilterConfig((0,))
    assert parse_spatial_filter({"type": "tract", "values": [8, 3, 8]}) == TractFilterConfig((8, 3))
    assert parse_spatial_filter({"type": "named_field", "name": "DDF COSMOS"}) == NamedFieldFilterConfig(
        "DDF COSMOS"
    )


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "mapping"),
        ({}, "type"),
        ({"type": "cone", "ra": 0, "dec": 0}, "Missing.*radius"),
        ({"type": "cone", "ra": 360, "dec": 0, "radius": 1}, "spatial_filter.ra"),
        ({"type": "cone", "ra": 0, "dec": -91, "radius": 1}, "spatial_filter.dec"),
        ({"type": "cone", "ra": False, "dec": 0, "radius": 1}, "spatial_filter.ra"),
        ({"type": "cone", "ra": 0, "dec": float("nan"), "radius": 1}, "spatial_filter.dec"),
        ({"type": "cone", "ra": 0, "dec": 0, "radius": float("inf")}, "spatial_filter.radius"),
        ({"type": "cone", "ra": 0, "dec": 0, "radius": 0}, "spatial_filter.radius"),
        ({"type": "cone", "ra": 0, "dec": 0, "radius": 10801, "unit": "arcmin"}, "spatial_filter.radius"),
        ({"type": "cone", "ra": 0, "dec": 0, "radius": 1, "unit": "arcsec"}, "spatial_filter.unit"),
        ({"type": "tract", "values": 1, "radius": 1}, "Unknown.*radius"),
        ({"type": "tract", "values": []}, "spatial_filter.values"),
        ({"type": "tract", "values": [True]}, "spatial_filter.values"),
        ({"type": "tract", "values": [-1]}, "spatial_filter.values"),
        ({"type": "tract", "values": 1, "column": " "}, "spatial_filter.column"),
        ({"type": "named_field", "name": " "}, "spatial_filter.name"),
    ],
)
def test_reject_invalid_spatial_filter(raw, message):
    """Identify malformed fields before opening a catalog."""
    with pytest.raises(ValueError, match=message):
        parse_spatial_filter(raw)


def test_named_field_uses_predefined_cone():
    """Pass the supplied COSMOS coordinates and radius to LSDB."""
    from unittest.mock import Mock

    from science_catalogs.spatial import create_spatial_filter

    catalog = Mock()
    spatial_filter = create_spatial_filter(NamedFieldFilterConfig("DDF COSMOS"))
    assert spatial_filter.apply(catalog) is catalog.cone_search.return_value
    catalog.cone_search.assert_called_once_with(ra=150.10, dec=2.10, radius_arcsec=7740.0, fine=True)


def test_config_rejects_unknown_named_field():
    """Report an unknown field before preparing the catalog."""
    from science_catalogs.utils.config import validate_catalog_config

    with pytest.raises(ValueError, match="Unknown named field.*DDF COSMOS"):
        validate_catalog_config({"input": {"spatial_filter": {"type": "named_field", "name": "unknown"}}})


def test_load_relative_named_field_registry(tmp_path, monkeypatch):
    """Resolve the registry beside the main YAML, regardless of the working directory."""
    from science_catalogs.catalog import load_catalog_config
    from science_catalogs.spatial import create_spatial_filter

    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    registry = config_dir / "regions.yml"
    registry.write_text("Custom sky: {ra: 12, dec: -5, radius: 30, unit: arcmin}\n")
    config_path = config_dir / "catalog.yml"
    config_path.write_text(
        "input:\n  spatial_filter: {type: named_field, name: Custom sky, registry_path: regions.yml}\n"
    )

    config = load_catalog_config(str(config_path))
    spatial_filter = create_spatial_filter(parse_spatial_filter(config["input"]["spatial_filter"]))
    assert spatial_filter.registry.resolve("Custom sky") == ConeFilterConfig(12, -5, 30, "arcmin")
    with pytest.raises(ValueError, match="Unknown named field"):
        spatial_filter.registry.resolve("DDF COSMOS")
