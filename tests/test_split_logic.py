import pathlib
import sys
import importlib.util

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path = [str(ROOT)] + [item for item in sys.path if item != str(ROOT)]


def _bootstrap_code_package():
    package_root = ROOT / "code"
    spec = importlib.util.spec_from_file_location(
        "code",
        package_root / "__init__.py",
        submodule_search_locations=[str(package_root)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["code"] = module
    spec.loader.exec_module(module)


def _load_module(relative_path: str, module_name: str):
    file_path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_bootstrap_code_package()
PLACEHOLDER_DATA = _load_module("code/data_processing/placeholder_data.py", "github_placeholder_data")


def test_split_strategies_are_exactly_four():
    assert PLACEHOLDER_DATA.STRATEGIES == ("random", "protein_cluster", "ligand_scaffold", "coldboth")


def test_strategy_assignments_are_exact_count_and_different():
    rows = []
    for drug_id in ("d001", "d002", "d003", "d004", "d005", "d006"):
        for protein_id in ("p001", "p002", "p003", "p004", "p005", "p006"):
            rows.append({
                "sample_id": f"s_{drug_id}_{protein_id}",
                "drug_id": drug_id,
                "protein_id": protein_id,
                "delta_g": "1.0",
            })
    split_ratios = (0.8, 0.1, 0.1)
    assignments = PLACEHOLDER_DATA._strategy_assignments(rows, 114514, split_ratios=split_ratios)
    expected = PLACEHOLDER_DATA._expected_count_map(len(rows), split_ratios)
    signatures = {}
    for strategy, split_map in assignments.items():
        assert len(split_map["train"]) == expected["train"], strategy
        assert len(split_map["val"]) == expected["val"], strategy
        assert len(split_map["test"]) == expected["test"], strategy
        mapping = {}
        for split_name in ("train", "val", "test"):
            for row in split_map[split_name]:
                mapping[row["sample_id"]] = split_name
        signatures[strategy] = tuple(sorted(mapping.items()))
    assert len(set(signatures.values())) == len(signatures)


def test_normalize_sample_rows_recognizes_delta_g_alias():
    rows = [
        {"sample_id": "s1", "drug_id": "d001", "protein_id": "p001", "y": "1.0"},
        {"sample_id": "s2", "drug_id": "d001", "protein_id": "p002", "delta_g": "2.0"},
        {"sample_id": "s3", "drug_id": "d002", "protein_id": "p001", "Δg": "3.0"},
    ]
    normalized = PLACEHOLDER_DATA._normalize_sample_rows(rows)
    assert [row["delta_g"] for row in normalized] == ["1.000000", "2.000000", "3.000000"]
