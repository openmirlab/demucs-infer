"""Registry state_dict recipes: exact fractional segment and training-checkpoint unwrap."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

import importlib

from demucs_infer.checkpoint_catalog import get_model_recipe
from demucs_infer.checkpoint_runtime import CheckpointRuntime

# demucs_infer re-exports a function named checkpoint_catalog, so fetch the module itself
catalog_module = importlib.import_module("demucs_infer.checkpoint_catalog")


def test_guitar_recipe_keeps_meta_exact_segment():
    recipe = get_model_recipe("htdemucs_6s_guitar_ft")
    segment = recipe.architecture.kwargs["segment"]
    assert segment == Fraction(39, 5) and isinstance(segment, Fraction)


def test_integer_segment_is_unchanged():
    assert get_model_recipe("msst_htdemucs_vocals").architecture.kwargs["segment"] == 11


@pytest.mark.parametrize("bad", ["7.8", "0/5", "5/0", "a/b", "39/5/1", 0, -1, 7.8, True])
def test_invalid_segment_is_rejected(bad):
    with pytest.raises(ValueError, match="segment"):
        catalog_module._parse_segment(bad, "test")


def _component(tmp_path, monkeypatch, payload):
    path = tmp_path / "ckpt.pt"
    torch.save(payload, path)
    monkeypatch.setattr(CheckpointRuntime, "_build_architecture", staticmethod(lambda arch: torch.nn.Linear(2, 2)))
    recipe = SimpleNamespace(format="state_dict", architecture=None)
    return CheckpointRuntime("htdemucs")._load_recipe_component(path, recipe)


def test_training_checkpoint_is_unwrapped(tmp_path, monkeypatch):
    weights = torch.nn.Linear(2, 2).state_dict()
    model = _component(tmp_path, monkeypatch, {
        "epoch": 3, "model_state_dict": weights, "optimizer_state_dict": {"state": {}}, "val_loss": 0.1})
    assert torch.equal(model.weight, weights["weight"])


def test_plain_state_dict_still_loads(tmp_path, monkeypatch):
    weights = torch.nn.Linear(2, 2).state_dict()
    model = _component(tmp_path, monkeypatch, weights)
    assert torch.equal(model.bias, weights["bias"])
