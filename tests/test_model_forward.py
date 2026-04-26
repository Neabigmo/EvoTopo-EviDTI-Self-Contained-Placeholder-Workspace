import pathlib
import sys
import importlib.util

import torch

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
SURROGATE = _load_module("code/modeling/evotopo_evidti_surrogate.py", "github_evotopo_surrogate")


def test_surrogate_forward_shape():
    model = SURROGATE.EvoTopoSurrogateModel(SURROGATE.EvoTopoSurrogateConfig())
    batch = 4
    output = model(
        protein_tokens=torch.zeros((batch, 24), dtype=torch.long),
        drug_tokens=torch.zeros((batch, 16), dtype=torch.long),
        prior_vector=torch.zeros((batch, 12), dtype=torch.float32),
        topology_tensor=torch.zeros((batch, 3, 6, 4), dtype=torch.float32),
        relation_matrix=torch.zeros((batch, 6, 6), dtype=torch.float32),
        evidence_vector=torch.zeros((batch, 10), dtype=torch.float32),
    )
    assert tuple(output.shape) == (batch,)
