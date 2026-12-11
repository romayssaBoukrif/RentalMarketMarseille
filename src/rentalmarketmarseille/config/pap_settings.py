"""Load and validate PAP collection and parsing configuration."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlsplit

import soupsieve

from . import shared
from .utils import _read_fields

_SEARCH_FIELDS = {"transaction", "city", "department", "location_id"}
_SELECTORS = (
    "title",
    "search_cards",
    "listing_link",
    "status_headings",
    "challenge_frame",
)
_PATTERN_GROUPS = {
    "category_token": 0,
    "euro": 2,
    "charges_label": 0,
    "deposit_label": 0,
    "money_label_boundary": 0,
    "surface": 1,
    "rooms": 1,
    "bedrooms": 1,
    "postcode": 0,
    "dpe": 1,
    "ges": 1,
    "unfurnished": 1,
    "furnished": 1,
    "equipment": 0,
    "unknown_equipment": 0,
    "negated_equipment": 0,
    "empty_search_prefix": 0,
    "empty_search_suffix": 0,
    "blocked": 0,
    "missing_page": 0,
}


def _validate_search_origin(base_url: str) -> None:
    message = (
        "base_url must be an absolute HTTP(S) origin without credentials or a path"
    )
    if not isinstance(base_url, str) or re.search(r"[\s\\?#\x00-\x1f\x7f]", base_url):
        raise ValueError(message)
    try:
        parts = urlsplit(base_url)
        port = parts.port
    except ValueError as exc:
        raise ValueError(message) from exc
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.path not in {"", "/"}
        or port == 0
    ):
        raise ValueError(message)


def _validate_search_template(template: str) -> None:
    """Require a path on the configured origin with plain, named placeholders."""
    placeholder = r"\{([a-z_]+)\}"
    if (
        not isinstance(template, str)
        or set(re.findall(placeholder, template)) != _SEARCH_FIELDS
    ):
        raise ValueError(
            "search_path_template must include transaction, city, department and location_id"
        )
    path = re.sub(placeholder, "value", template)
    if (
        not re.fullmatch(r"/[A-Za-z0-9._~/-]+", path)
        or "//" in path
        or any(part in {".", ".."} for part in path.split("/"))
    ):
        raise ValueError(
            "search_path_template must be a path relative to the configured origin"
        )


def _validate_categories(values: tuple[str, ...], name: str) -> None:
    if (
        not isinstance(values, tuple)
        or not values
        or any(
            not isinstance(word, str)
            or not word
            or word != word.casefold()
            or any(char.isspace() for char in word)
            for word in values
        )
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{name} must contain distinct, non-empty lowercase tokens")


def _compile_pattern(
    name: str, expression: str, groups: int, flags: int = re.IGNORECASE
) -> re.Pattern[str]:
    try:
        pattern = re.compile(expression, flags)
    except (re.error, OverflowError) as exc:
        raise ValueError(f"parsing.patterns.{name}: {exc}") from exc
    if pattern.groups != groups:
        raise ValueError(f"parsing.patterns.{name} must have {groups} capture group(s)")
    return pattern


def _substitute_pattern(expression: str, name: str, key: str, value: str) -> str:
    """Substitute one named fragment while leaving regex quantifiers intact."""
    placeholder = "{" + key + "}"
    if set(re.findall(r"\{[a-zA-Z_]\w*\}", expression)) != {placeholder}:
        raise ValueError(
            f"parsing.patterns.{name} must use the {placeholder} placeholder"
        )
    return expression.replace(placeholder, value)


@dataclass(frozen=True)
class PapParsingSettings:
    """Immutable PAP extraction rules with patterns prepared for reuse."""

    max_text_length: int
    amount_search_window: int
    listing_path_prefix: str
    residential: tuple[str, ...]
    non_residential: tuple[str, ...]
    title_exclusions: tuple[tuple[str, ...], ...]
    aliases: Mapping[str, str]
    selectors: Mapping[str, str]
    pattern_sources: Mapping[str, str]
    patterns: Mapping[str, re.Pattern[str]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        for name in ("max_text_length", "amount_search_window"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"parsing.{name} must be a positive integer")
        prefix = self.listing_path_prefix
        if not isinstance(prefix, str) or not re.fullmatch(
            r"/(?:[A-Za-z0-9_~-]+/)+", prefix
        ):
            raise ValueError(
                "parsing.listing_path_prefix must be an absolute path prefix ending in '/'"
            )

        _validate_categories(self.residential, "parsing.categories.residential")
        _validate_categories(self.non_residential, "parsing.categories.non_residential")
        if set(self.residential).intersection(self.non_residential):
            raise ValueError(
                "parsing residential and non_residential categories overlap"
            )
        if not isinstance(self.title_exclusions, tuple):
            raise TypeError(
                "parsing.categories.title_exclusions must be an array of token groups"
            )
        for group in self.title_exclusions:
            _validate_categories(group, "parsing.categories.title_exclusions")
            if not set(group).issubset(self.non_residential):
                raise ValueError(
                    "parsing.categories.title_exclusions must use non-residential tokens"
                )
        if not isinstance(self.aliases, Mapping):
            raise TypeError("parsing.aliases must be a table")
        if self.aliases:
            _validate_categories(tuple(self.aliases), "parsing.aliases")
        for alias, category in self.aliases.items():
            if (
                alias in self.residential
                or alias in self.non_residential
                or category not in self.residential
            ):
                raise ValueError(
                    f"parsing.aliases.{alias} must map a distinct token to a residential category"
                )

        for table_name, required in (
            ("selectors", _SELECTORS),
            ("pattern_sources", _PATTERN_GROUPS),
        ):
            table = getattr(self, table_name)
            label = "patterns" if table_name == "pattern_sources" else table_name
            if not isinstance(table, Mapping):
                raise TypeError(f"parsing.{label} must be a table")
            for key in required:
                if (
                    key not in table
                    or not isinstance(table[key], str)
                    or not table[key].strip()
                ):
                    raise ValueError(
                        f"parsing.{label}.{key} must be a non-empty string"
                    )
            object.__setattr__(
                self,
                table_name,
                MappingProxyType({key: table[key] for key in required}),
            )
        object.__setattr__(self, "aliases", MappingProxyType(dict(self.aliases)))
        for name in _SELECTORS:
            try:
                soupsieve.compile(self.selectors[name])
            except soupsieve.SelectorSyntaxError as exc:
                raise ValueError(
                    f"parsing.selectors.{name}: invalid CSS selector"
                ) from exc

        sources = self.pattern_sources
        equipment = sources["equipment"]
        expressions = dict(sources)
        for name in ("unknown_equipment", "negated_equipment"):
            expressions[name] = _substitute_pattern(
                sources[name], name, "equipment", f"(?:{equipment})"
            )
        expressions["postcode"] = _substitute_pattern(
            sources["postcode"], "postcode", "prefix", "000"
        )
        patterns = {
            name: _compile_pattern(
                name,
                expressions[name],
                groups,
                0
                if name in {"category_token", "euro", "equipment", "postcode"}
                else re.IGNORECASE,
            )
            for name, groups in _PATTERN_GROUPS.items()
        }
        for word in (*self.residential, *self.non_residential, *self.aliases):
            if not patterns["category_token"].fullmatch(word):
                raise ValueError(
                    f"parsing.patterns.category_token cannot recognize category {word!r}"
                )
        if patterns["equipment"].search("") is not None:
            raise ValueError(
                "parsing.patterns.equipment must match a non-empty mention"
            )

        boundary = sources["money_label_boundary"]
        gap = rf"(?:(?!(?:{boundary})).){{0,{self.amount_search_window}}}?"
        for name, label in (("charges", "charges_label"), ("deposit", "deposit_label")):
            expression = rf"(?:{sources[label]}){gap}(?:{sources['euro']})"
            patterns[name] = _compile_pattern(name, expression, 2)
        patterns["empty_search"] = _compile_pattern(
            "empty_search",
            sources["empty_search_prefix"] + sources["empty_search_suffix"],
            0,
        )
        object.__setattr__(self, "patterns", MappingProxyType(patterns))


@dataclass(frozen=True)
class PapSettings:
    """PAP source settings. All configured timeouts and delays are in seconds."""

    base_url: str
    search_path_template: str
    transaction: str
    location_id: str
    property_types: tuple[str, ...]
    city: str
    postal_code_prefix: str
    city_postcode: str
    valid_arrondissements: tuple[int, ...]
    first_page: int
    max_pages: int
    max_listings: int
    search_timeout_seconds: float
    listing_timeout_seconds: float
    selector_timeout_seconds: float
    search_delay_seconds: float
    listing_delay_seconds: float
    headless: bool
    viewport_width: int
    viewport_height: int
    parsing: PapParsingSettings
    postcode_pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_search_origin(self.base_url)
        _validate_search_template(self.search_path_template)
        for key in ("city", "transaction", "location_id"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string")
        if not isinstance(self.postal_code_prefix, str) or not re.fullmatch(
            r"[0-9]{3}", self.postal_code_prefix
        ):
            raise ValueError("postal_code_prefix must be a string of three digits")
        if not isinstance(self.city_postcode, str) or not re.fullmatch(
            self.postal_code_prefix + r"[0-9]{2}", self.city_postcode
        ):
            raise ValueError(
                "city_postcode must be five digits starting with postal_code_prefix"
            )
        districts = self.valid_arrondissements
        if (
            not isinstance(districts, tuple)
            or not districts
            or any(type(n) is not int or not 1 <= n <= 99 for n in districts)
            or len(set(districts)) != len(districts)
        ):
            raise ValueError(
                "valid_arrondissements must contain distinct integers from 1 to 99"
            )
        if not isinstance(self.parsing, PapParsingSettings):
            raise TypeError("parsing must be PapParsingSettings")
        if (
            not isinstance(self.property_types, tuple)
            or not self.property_types
            or any(
                not isinstance(item, str) or item not in self.parsing.residential
                for item in self.property_types
            )
        ):
            raise ValueError(
                "property_types must select one or more recognized residential types"
            )
        for key in (
            "first_page",
            "max_pages",
            "max_listings",
            "viewport_width",
            "viewport_height",
        ):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.headless) is not bool:
            raise ValueError("headless must be a boolean")
        for key in (
            "search_timeout_seconds",
            "listing_timeout_seconds",
            "selector_timeout_seconds",
            "search_delay_seconds",
            "listing_delay_seconds",
        ):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"{key} must be a finite non-negative number of seconds"
                )
            if key.endswith("_timeout_seconds") and (
                value == 0 or not math.isfinite(value * 1000)
            ):
                raise ValueError(
                    f"{key} must represent a positive finite timeout in milliseconds"
                )
        expression = _substitute_pattern(
            self.parsing.pattern_sources["postcode"],
            "postcode",
            "prefix",
            re.escape(self.postal_code_prefix),
        )
        object.__setattr__(
            self, "postcode_pattern", _compile_pattern("postcode", expression, 0, 0)
        )

    @property
    def department(self) -> str:
        """Return the two-digit department used by the source search path."""
        return self.postal_code_prefix[:2]

    @property
    def arrondissement_postcodes(self) -> tuple[str, ...]:
        """Return the postcodes for the configured arrondissements."""
        return tuple(
            f"{self.postal_code_prefix}{n:02d}" for n in self.valid_arrondissements
        )

    @property
    def search_timeout_ms(self) -> float:
        return self.search_timeout_seconds * 1000

    @property
    def listing_timeout_ms(self) -> float:
        return self.listing_timeout_seconds * 1000

    @property
    def selector_timeout_ms(self) -> float:
        return self.selector_timeout_seconds * 1000


def _category_array(table: Mapping, key: str) -> tuple:
    value = table.get(key)
    if not isinstance(value, list):
        raise TypeError(f"parsing.categories.{key} must be a TOML array")
    return tuple(value)


def load_pap_config(
    shared_path: Path | None = None, *, source_path: Path | None = None
) -> PapSettings:
    """Read shared geography and a PAP TOML relative to the shared file's parent."""
    shared_path = (
        shared.PROJECT_ROOT / shared_path if shared_path else shared.DEFAULT_CONFIG_PATH
    )
    source_path = shared_path.parent / (source_path or Path("config/sources/pap.toml"))
    values = _read_fields(
        shared_path,
        {
            "geography": ("city", "postal_code_prefix", "city_postcode"),
            "bounds": ("valid_arrondissements",),
        },
    )
    values.update(
        _read_fields(
            source_path,
            {
                "search": (
                    "base_url",
                    "search_path_template",
                    "transaction",
                    "location_id",
                    "property_types",
                ),
                "pagination": ("first_page", "max_pages", "max_listings"),
                "requests": (
                    "search_timeout_seconds",
                    "listing_timeout_seconds",
                    "selector_timeout_seconds",
                    "search_delay_seconds",
                    "listing_delay_seconds",
                ),
                "browser": ("headless", "viewport_width", "viewport_height"),
                "parsing": (
                    "max_text_length",
                    "amount_search_window",
                    "listing_path_prefix",
                    "categories",
                    "aliases",
                    "selectors",
                    "patterns",
                ),
            },
        )
    )
    for key in ("valid_arrondissements", "property_types"):
        if not isinstance(values[key], list):
            raise TypeError(f"{key} must be a TOML array")
        values[key] = tuple(values[key])
    categories = values.pop("categories")
    if not isinstance(categories, dict):
        raise TypeError("parsing.categories must be a table")
    exclusions = _category_array(categories, "title_exclusions")
    if any(not isinstance(group, list) for group in exclusions):
        raise ValueError(
            "parsing.categories.title_exclusions must be an array of token groups"
        )
    values["parsing"] = PapParsingSettings(
        max_text_length=values.pop("max_text_length"),
        amount_search_window=values.pop("amount_search_window"),
        listing_path_prefix=values.pop("listing_path_prefix"),
        residential=_category_array(categories, "residential"),
        non_residential=_category_array(categories, "non_residential"),
        title_exclusions=tuple(tuple(group) for group in exclusions),
        aliases=values.pop("aliases"),
        selectors=values.pop("selectors"),
        pattern_sources=values.pop("patterns"),
    )
    return PapSettings(**values)
