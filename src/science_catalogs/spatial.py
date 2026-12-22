"""Spatial filtering design skeleton; not yet connected to the catalog pipeline.

Proposed workflow in ``prepare_catalog``:

1. Parse the optional ``input.spatial_filter`` configuration.
2. Use InputPreparer to reuse existing HATS input or convert files with HatsConverter.
3. If configured, create the filter and include its required columns in the input projection.
4. Open the prepared HATS catalog with LSDB and apply any spatial filter lazily.
5. Continue with existing row filters, photometry, repartitioning and output.

Branches:
    cone -> validate coordinates/radius -> convert radius -> LSDB cone search
    tract -> normalize identifiers -> check column -> select matching rows
    named_field -> resolve predefined cone -> delegate to ConeSpatialFilter

Select at most one mode per execution. Input preparation also runs when
spatial filtering is disabled. Tract identifiers refer to a survey column, not HATS pixels.
The future cone implementation may push its search into catalog opening to
prune partitions earlier. Keep LSDB metadata until spatial selection is done.

The parser validates configuration independently of the catalog pipeline.
Cone, named field and tract searches are available through YAML.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from lsdb import Catalog


RadiusUnit = Literal["degree", "arcmin"]


@dataclass(frozen=True)
class ConeFilterConfig:
    """Cone center in degrees and radius in the selected unit (default degrees)."""

    ra: float
    dec: float
    radius: float
    unit: RadiusUnit = "degree"

    def validate(self) -> None:
        """Check finite values, 0 <= RA < 360, -90 <= Dec <= 90 and 0 < radius <= 180 deg."""
        if self.unit not in ("degree", "arcmin"):
            raise ValueError("input.spatial_filter.unit must be 'degree' or 'arcmin'")
        max_radius = 180 if self.unit == "degree" else 10_800
        for name, value, lower, upper, lower_open, upper_open in (
            ("ra", self.ra, 0, 360, False, True),
            ("dec", self.dec, -90, 90, False, False),
            ("radius", self.radius, 0, max_radius, True, False),
        ):
            if (
                type(value) in (int, float)
                and lower <= value <= upper
                and not (lower_open and value == lower)
                and not (upper_open and value == upper)
            ):
                continue
            bounds = f"{'(' if lower_open else '['}{lower}, {upper}{')' if upper_open else ']'}"
            raise ValueError(f"input.spatial_filter.{name} must be a number in {bounds}")

    def radius_arcsec(self) -> float:
        """Adapt degrees/arcmin to LSDB's internal radius unit."""
        self.validate()
        return self.radius * (3600 if self.unit == "degree" else 60)


@dataclass(frozen=True)
class TractFilterConfig:
    """Normalized survey partition identifiers; select the union of these values."""

    values: tuple[int, ...]
    column: str = "tract"

    def validate(self) -> None:
        """Require a nonempty list of nonnegative integer IDs and a column name."""
        if not self.values or any(type(value) is not int or value < 0 for value in self.values):
            raise ValueError("input.spatial_filter.values must contain nonnegative integers")
        if not isinstance(self.column, str) or not self.column.strip():
            raise ValueError("input.spatial_filter.column must be a nonempty string")


@dataclass(frozen=True)
class NamedFieldFilterConfig:
    """One field name from the shared, documented registry of predefined cones."""

    name: str
    registry_path: str | None = None

    def validate(self) -> None:
        """Require a nonempty field name; registry lookup checks whether it exists."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("input.spatial_filter.name must be a nonempty string")
        if self.registry_path is not None and (
            not isinstance(self.registry_path, str) or not self.registry_path.strip()
        ):
            raise ValueError("input.spatial_filter.registry_path must be a nonempty string")


SpatialFilterConfig = ConeFilterConfig | TractFilterConfig | NamedFieldFilterConfig


class NamedFieldRegistry:
    """Resolve the field definitions supplied for the frontend into cone configs."""

    def __init__(self, registry_path: str | None = None):
        import yaml

        source = (
            Path(registry_path)
            if registry_path is not None
            else files(__package__).joinpath("named_fields.yml")
        )
        try:
            definitions = yaml.safe_load(source.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not read named field registry {source}: {exc}") from exc
        if not isinstance(definitions, dict) or not definitions:
            raise ValueError(f"{source}: expected a nonempty mapping of named fields")
        self._cones: dict[str, ConeFilterConfig] = {}
        for name, settings in definitions.items():
            NamedFieldFilterConfig(name).validate()
            if not isinstance(settings, dict) or "type" in settings:
                raise ValueError(f"{source}: expected cone parameters for field {name!r}")
            try:
                cone = parse_spatial_filter({"type": "cone", **settings})
            except ValueError as exc:
                raise ValueError(f"{source}: invalid field {name!r}: {exc}") from exc
            assert isinstance(cone, ConeFilterConfig)
            self._cones[name] = cone

    def resolve(self, name: str) -> ConeFilterConfig:
        """Return the predefined center and radius or report an unknown field."""
        try:
            return self._cones[name]
        except KeyError:
            available = ", ".join(self._cones)
            raise ValueError(f"Unknown named field {name!r}. Available fields: {available}") from None


class SpatialFilter(ABC):
    """Common contract: select rows lazily while retaining an LSDB Catalog."""

    @abstractmethod
    def required_columns(self, ra_column: str, dec_column: str) -> tuple[str, ...]:
        """Declare columns needed for selection, even if omitted from output columns."""
        raise NotImplementedError

    @abstractmethod
    def apply(self, catalog: Catalog) -> Catalog:
        """Validate and filter without materializing the catalog in memory."""
        raise NotImplementedError


@dataclass(frozen=True)
class ConeSpatialFilter(SpatialFilter):
    """Execute a user-defined cone through LSDB."""

    config: ConeFilterConfig

    def required_columns(self, ra_column: str, dec_column: str) -> tuple[str, ...]:
        """Declare the coordinate columns used by the cone."""
        return ra_column, dec_column

    def apply(self, catalog: Catalog) -> Catalog:
        """Select objects within the cone, including an exact boundary check."""
        return catalog.cone_search(
            ra=self.config.ra,
            dec=self.config.dec,
            radius_arcsec=self.config.radius_arcsec(),
            fine=True,
        )


@dataclass(frozen=True)
class TractSpatialFilter(SpatialFilter):
    """Select objects by membership in survey tract identifiers."""

    config: TractFilterConfig

    def required_columns(self, ra_column: str, dec_column: str) -> tuple[str, ...]:
        """Declare the tract column used for membership selection."""
        return (self.config.column,)

    def apply(self, catalog: Catalog) -> Catalog:
        """Select rows belonging to any requested tract."""
        self.config.validate()
        column = self.config.column
        meta = catalog.to_dask_dataframe()._meta
        if column not in meta.columns:
            raise ValueError(f"input.spatial_filter.column {column!r} is missing from the catalog")

        return catalog.map_partitions(
            lambda frame: frame.loc[frame[column].isin(self.config.values)],
            meta=meta,
        )


@dataclass(frozen=True)
class NamedFieldSpatialFilter(SpatialFilter):
    """Resolve a named region and reuse the cone filter."""

    config: NamedFieldFilterConfig
    registry: NamedFieldRegistry

    def required_columns(self, ra_column: str, dec_column: str) -> tuple[str, ...]:
        """Declare the coordinate columns needed by the predefined cone."""
        return ra_column, dec_column

    def apply(self, catalog: Catalog) -> Catalog:
        """Resolve the selected field and delegate its spatial selection."""
        self.config.validate()
        return ConeSpatialFilter(self.registry.resolve(self.config.name)).apply(catalog)


def parse_spatial_filter(raw: Mapping[str, Any] | None) -> SpatialFilterConfig | None:
    """Translate YAML's type discriminator into a validated configuration object."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("input.spatial_filter must be a mapping")

    mode = raw.get("type")
    if mode == "cone":
        required = {"ra", "dec", "radius"}
        optional = {"unit"}
    elif mode == "tract":
        required = {"values"}
        optional = {"column"}
    elif mode == "named_field":
        required = {"name"}
        optional = {"registry_path"}
    else:
        raise ValueError("input.spatial_filter.type must be 'cone', 'tract' or 'named_field'")

    unknown = raw.keys() - required - optional - {"type"}
    if unknown:
        raise ValueError(f"Unknown input.spatial_filter keys: {sorted(map(repr, unknown))}")
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"Missing input.spatial_filter keys: {sorted(missing)}")

    config: SpatialFilterConfig
    if mode == "cone":
        config = ConeFilterConfig(raw["ra"], raw["dec"], raw["radius"], raw.get("unit", "degree"))
    elif mode == "tract":
        values = raw["values"]
        if type(values) is int:
            values = [values]
        if not isinstance(values, list):
            raise ValueError("input.spatial_filter.values must be an integer or a list")
        config = TractFilterConfig(tuple(values), raw.get("column", "tract"))
        config.validate()
        return TractFilterConfig(tuple(dict.fromkeys(config.values)), config.column)
    else:
        config = NamedFieldFilterConfig(raw["name"], raw.get("registry_path"))
    config.validate()
    return config


def create_spatial_filter(config: SpatialFilterConfig) -> SpatialFilter:
    """Select the concrete filter class; inject the registry for named fields."""
    if isinstance(config, ConeFilterConfig):
        return ConeSpatialFilter(config)
    if isinstance(config, NamedFieldFilterConfig):
        return NamedFieldSpatialFilter(config, NamedFieldRegistry(config.registry_path))
    return TractSpatialFilter(config)
