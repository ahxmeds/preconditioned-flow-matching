"""Load experiment recipes and apply command-line overrides."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

EXPERIMENTS = {
    "gaussian",
    "gaussian_mixture",
    "mnist",
    "lsun_churches",
    "oxford_flowers",
}


def _merge(parent: dict, child: dict) -> dict:
    result = parent.copy()
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _read(path: Path, visited: frozenset[Path] = frozenset()) -> dict:
    path = path.resolve()
    if path in visited:
        raise ValueError(f"Configuration inheritance contains a cycle at {path}")
    with path.open() as file:
        values = yaml.safe_load(file)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    base = values.pop("extends", None)
    if base is None:
        return values
    if not isinstance(base, str):
        raise ValueError(f"Expected a path for extends in {path}")
    return _merge(_read(path.parent / base, visited | {path}), values)


def load_config(path: Path, overrides: list[str]) -> dict:
    """Resolve a YAML recipe and apply repeated dotted key=value overrides."""
    values = _read(path)
    for override in overrides:
        key, separator, raw_value = override.partition("=")
        if not separator or not key:
            raise ValueError(f"Expected --set section.key=value, got {override!r}")
        keys = key.split(".")
        current = values
        for part in keys[:-1]:
            current = current.get(part) if isinstance(current, dict) else None
        if not isinstance(current, dict) or keys[-1] not in current:
            raise ValueError(f"Unknown configuration setting {key!r}")
        current[keys[-1]] = yaml.safe_load(raw_value)
    experiment = values.get("experiment")
    if not isinstance(experiment, str) or experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {', '.join(sorted(EXPERIMENTS))}")
    for key in ("name", "data_dir", "output_dir", "device"):
        if not isinstance(values.get(key), str) or not values[key]:
            raise ValueError(f"{key} must be a nonempty string")
    count(values, "seed", minimum=0)
    for key in ("training", "preconditioner", "sampling"):
        if not isinstance(values.get(key), dict):
            raise ValueError(f"{key} must be a YAML mapping")
    return values


def count(settings: Mapping[str, Any], key: str, *, minimum: int = 1) -> int:
    value = settings.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer ≥ {minimum}, got {value!r}")
    return value


def number(settings: Mapping[str, Any], key: str, *, minimum: float = 0.0) -> float:
    value = settings.get(key)
    if type(value) not in (int, float) or not minimum <= value < float("inf"):
        raise ValueError(f"{key} must be a finite number ≥ {minimum}, got {value!r}")
    return float(value)


def choice(settings: Mapping[str, Any], key: str, options: set[str]) -> str:
    value = settings.get(key)
    if not isinstance(value, str) or value not in options:
        raise ValueError(
            f"{key} must be one of {', '.join(sorted(options))}, got {value!r}"
        )
    return value
