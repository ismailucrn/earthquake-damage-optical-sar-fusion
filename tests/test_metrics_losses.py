import numpy as np
import torch
import torch.nn.functional as F

from gated_fusion.losses import CELovaszLoss, lovasz_softmax
from gated_fusion.metrics import ConfusionMatrix, building_instances, building_predictions


def test_confusion_matrix_hand_example():
    cm = ConfusionMatrix(3)
    target = np.array([0, 0, 1, 1, 2, 255])
    pred = np.array([0, 1, 1, 1, 0, 2])
    cm.update(pred, target)
    out = cm.compute(["a", "b", "c"])
    # class a: tp1 fn1 fp1 -> IoU 1/3 ; b: tp2 fp1 -> 2/3 ; c: tp0 -> 0
    assert np.isclose(out["IoU"]["a"], 1 / 3)
    assert np.isclose(out["IoU"]["b"], 2 / 3)
    assert out["IoU"]["c"] == 0
    assert np.isclose(out["mIoU"], (1 / 3 + 2 / 3 + 0) / 3)
    assert np.isclose(out["OA"], 3 / 5)  # ignored pixel excluded


def test_absent_class_not_in_mean():
    cm = ConfusionMatrix(3)
    cm.update(np.array([0, 1]), np.array([0, 1]))
    assert cm.compute()["mIoU"] == 1.0


def test_building_instances_split_touching_buildings():
    label = np.zeros((6, 6), np.uint8)
    label[0:2, 0:2] = 1
    label[0:2, 2:4] = 3  # touches the first one, different class
    label[4:6, 4:6] = 1
    inst, cls = building_instances(label)
    assert sorted(cls.tolist()) == [1, 1, 3]
    assert inst.max() == 3


def test_building_predictions_mean_prob():
    label = np.zeros((4, 4), np.uint8)
    label[:2, :2] = 2
    probs = np.zeros((3, 4, 4), np.float32)
    probs[1] = 0.7
    probs[2] = 0.3
    b = building_predictions(probs, label, task="footprint")
    assert b["gt"].tolist() == [1]
    assert b["pred"].tolist() == [1]
    assert np.isclose(b["conf"][0], 0.7)
    assert b["area"].tolist() == [4]


def test_lovasz_zero_for_perfect_prediction():
    target = torch.tensor([[[0, 1], [2, 255]]])
    probs = F.one_hot(target.clamp(max=2), 3).permute(0, 3, 1, 2).float()
    assert lovasz_softmax(probs, target).item() < 1e-6


def test_loss_ignores_background_and_backprops():
    logits = torch.randn(2, 3, 8, 8, requires_grad=True)
    target = torch.full((2, 8, 8), 255)
    target[:, :4] = 1
    loss = CELovaszLoss()(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad.abs().sum() > 0
    all_ignored = CELovaszLoss()(logits, torch.full((2, 8, 8), 255))
    assert all_ignored.item() == 0


def test_building_loss_matches_manual_per_building_ce():
    import torch
    import torch.nn.functional as F

    from gated_fusion.losses import building_loss

    torch.manual_seed(0)
    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    inst = torch.zeros(2, 4, 4, dtype=torch.long)
    target = torch.full((2, 4, 4), 255, dtype=torch.long)
    inst[0, :2, :2], target[0, :2, :2] = 1, 2      # tile 0: one destroyed building
    inst[1, 2:, :], target[1, 2:, :] = 1, 0        # tile 1: one intact building
    inst[1, 0, 0], target[1, 0, 0] = 2, 1          # and a one-pixel damaged one
    loss = building_loss(logits, inst, target)
    p = F.softmax(logits, 1)
    m0 = p[0, :, :2, :2].mean((1, 2))
    m1 = p[1, :, 2:, :].mean((1, 2))
    m2 = p[1, :, 0, 0]
    manual = -(torch.log(m0[2]) + torch.log(m1[0]) + torch.log(m2[1])) / 3
    assert torch.allclose(loss, manual, atol=1e-5)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    empty = building_loss(logits, torch.zeros_like(inst), target)
    assert float(empty) == 0.0
