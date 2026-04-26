from __future__ import annotations

from typing import Mapping

TARGET_FIELD_ALIASES = ("delta_g", "y", "target", "dg", "\u0394g")

CANONICAL_STRATEGIES = ("random", "protein_cluster", "ligand_scaffold", "coldboth")

_STRATEGY_ALIAS_TO_CANONICAL = {
    "random": "random",
    "leakage_aware": "random",
    "protein_cluster": "protein_cluster",
    "cold_prot": "protein_cluster",
    "cold_protein": "protein_cluster",
    "ligand_scaffold": "ligand_scaffold",
    "ligand": "ligand_scaffold",
    "cold_drug": "ligand_scaffold",
    "coldboth": "coldboth",
    "both": "coldboth",
}


def normalize_strategy_identifier(strategy: str) -> str:
    key = strategy.strip().lower()
    if key not in _STRATEGY_ALIAS_TO_CANONICAL:
        available = ", ".join(strategy_cli_choices())
        raise ValueError(f"Unsupported strategy '{strategy}'. Supported: {available}")
    return _STRATEGY_ALIAS_TO_CANONICAL[key]


def strategy_cli_choices() -> tuple[str, ...]:
    ordered = list(CANONICAL_STRATEGIES)
    for alias in _STRATEGY_ALIAS_TO_CANONICAL:
        if alias not in ordered:
            ordered.append(alias)
    return tuple(ordered)


def extract_delta_g(row: Mapping[str, str]) -> tuple[float, str]:
    for field in TARGET_FIELD_ALIASES:
        value = row.get(field)
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        return float(text), field
    raise KeyError(f"Cannot locate target value from aliases: {TARGET_FIELD_ALIASES}")
