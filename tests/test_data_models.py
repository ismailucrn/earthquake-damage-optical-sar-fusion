import numpy as np
import pytest
import torch

from gated_fusion.data.bright import BrightTiles, load_sar_stats, make_target
from gated_fusion.models import build_model


def test_make_target_footprint_and_full():
    label = np.array([[0, 1], [2, 3]])
    assert make_target(label, "footprint").tolist() == [[255, 0], [1, 2]]
    assert make_target(label, "full").tolist() == [[0, 1], [2, 3]]


def test_cache_and_dataset(synthetic_data):
    stats = load_sar_stats(synthetic_data["cache"] / "sar_stats.json")
    assert stats["log"] is False and stats["source_dtype"] == "uint8"
    ds = BrightTiles(synthetic_data["cache"], synthetic_data["ids"]["train"], stats, train=True, crop_size=32)
    item = ds[0]
    assert item["optical"].shape == (3, 32, 32) and item["sar"].shape == (1, 32, 32)
    assert item["footprint"].shape == (1, 32, 32) and item["target"].shape == (32, 32)
    # footprint channel and target agree
    assert torch.equal(item["footprint"][0] > 0, item["target"] != 255)
    full = BrightTiles(synthetic_data["cache"], synthetic_data["ids"]["val"], stats, train=False)[0]
    assert full["optical"].shape[-1] == 64


@pytest.mark.parametrize("inputs,k", [(["optical", "sar", "footprint"], 3), (["sar", "footprint"], 3),
                                      (["optical", "footprint"], 4)])
def test_early_fusion_shapes(inputs, k):
    model = build_model({"name": "early_fusion", "inputs": inputs, "encoder_weights": None}, k)
    batch = {"optical": torch.randn(2, 3, 64, 64), "sar": torch.randn(2, 1, 64, 64),
             "footprint": torch.ones(2, 1, 64, 64)}
    assert model(batch).shape == (2, k, 64, 64)
