from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PIL import Image

from app.services.ml.xfeat_matcher import (
    XFeatImageFeatures,
    XFeatMatcher,
    load_xfeat_image,
    xfeat_resize_tag,
)


def _fake_features(tag: str) -> XFeatImageFeatures:
    idx = {"a": 0, "b": 1, "c": 2}[tag]
    keypoints = torch.tensor([[float(idx), 0.0]], dtype=torch.float32)
    descriptors = torch.tensor([[float(idx)] * 64], dtype=torch.float32)
    scores = torch.tensor([1.0], dtype=torch.float32)
    return XFeatImageFeatures(keypoints=keypoints, descriptors=descriptors, scores=scores)


def test_compute_shortlist_similarity_only_fills_shortlist():
    matcher = XFeatMatcher.__new__(XFeatMatcher)
    matcher.match_count = MagicMock(side_effect=[7, 8, 9])

    sim = matcher.compute_shortlist_similarity(
        [_fake_features("a"), _fake_features("b")],
        [_fake_features("a"), _fake_features("b"), _fake_features("c")],
        shortlists=[[1, 2], [0]],
    )

    assert sim.shape == (2, 3)
    assert sim[0, 0] == -np.inf
    assert sim[0, 1] == 7
    assert sim[0, 2] == 8
    assert sim[1, 0] == 9
    assert matcher.match_count.call_count == 3


def test_feature_roundtrip_cpu_dict():
    feat = _fake_features("c")
    restored = XFeatImageFeatures.from_cpu_dict(feat.to_cpu_dict())
    assert torch.equal(restored.keypoints, feat.keypoints)
    assert torch.equal(restored.descriptors, feat.descriptors)
    assert torch.equal(restored.scores, feat.scores)


def test_xfeat_resize_tag():
    assert xfeat_resize_tag(max_size=800, square_size=None) == "max800"
    assert xfeat_resize_tag(max_size=None, square_size=512) == "sq512"
    assert xfeat_resize_tag(max_size=None, square_size=None) == "native"


def _matcher_without_model() -> XFeatMatcher:
    matcher = XFeatMatcher.__new__(XFeatMatcher)
    matcher.device = torch.device("cpu")
    matcher.square_size = 512
    matcher.max_size = None
    matcher.lighterglue_top_k = 800
    matcher._lighterglue = None
    return matcher


def test_match_count_lighterglue_returns_zero_when_empty():
    matcher = _matcher_without_model()
    empty = XFeatImageFeatures(
        keypoints=torch.zeros(0, 2),
        descriptors=torch.zeros(0, 64),
        scores=torch.zeros(0),
    )
    other = _fake_features("a")
    assert matcher.match_count_lighterglue(empty, other) == 0
    assert matcher.match_count_lighterglue(other, empty) == 0


def test_match_count_lighterglue_counts_glue_matches():
    matcher = _matcher_without_model()
    glue = MagicMock()
    glue.return_value = {"matches": [torch.tensor([[0, 1], [1, 0], [2, 2]])]}
    matcher._lighterglue = glue

    left = XFeatImageFeatures(
        keypoints=torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
        descriptors=torch.ones(3, 64),
        scores=torch.ones(3),
    )
    right = XFeatImageFeatures(
        keypoints=torch.tensor([[3.0, 3.0], [4.0, 4.0], [5.0, 5.0]]),
        descriptors=torch.ones(3, 64),
        scores=torch.ones(3),
    )

    assert matcher.match_count_lighterglue(left, right) == 3
    glue.assert_called_once()
    payload = glue.call_args.args[0]
    assert payload["keypoints0"].shape == (1, 3, 2)
    assert payload["descriptors1"].shape == (1, 3, 64)
    assert torch.equal(payload["image_size0"], torch.tensor([[512, 512]]))


def test_match_counts_lighterglue_batches_equal_shapes_and_preserves_order():
    matcher = _matcher_without_model()
    glue = MagicMock()
    glue.side_effect = [
        {"matches": [torch.tensor([[0, 0]]), torch.tensor([[0, 0], [1, 1]])]},
        {"matches": [torch.tensor([[0, 0], [1, 1], [2, 2]])]},
    ]
    matcher._lighterglue = glue
    left = _fake_features("a")
    rights = [_fake_features("b"), _fake_features("c"), _fake_features("a")]

    assert matcher.match_counts_lighterglue(left, rights, batch_size=2) == [1, 2, 3]
    assert glue.call_count == 2
    assert glue.call_args_list[0].args[0]["keypoints0"].shape[0] == 2


def test_match_counts_lighterglue_handles_empty_and_variable_lengths():
    matcher = _matcher_without_model()
    glue = MagicMock(return_value={"matches": [torch.tensor([[0, 0]])]})
    matcher._lighterglue = glue
    left = _fake_features("a")
    empty = XFeatImageFeatures(torch.zeros(0, 2), torch.zeros(0, 64), torch.zeros(0))
    short = XFeatImageFeatures(torch.zeros(2, 2), torch.ones(2, 64), torch.ones(2))

    assert matcher.match_counts_lighterglue(left, [empty, short], batch_size=4) == [0, 1]
    assert glue.call_count == 1


def test_match_count_lighterglue_keeps_highest_scoring_keypoints():
    matcher = _matcher_without_model()
    matcher.lighterglue_top_k = 2
    glue = MagicMock()
    glue.return_value = {"matches": [torch.tensor([[0, 0]])]}
    matcher._lighterglue = glue

    left = XFeatImageFeatures(
        keypoints=torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
        descriptors=torch.arange(4).float().unsqueeze(1).expand(4, 64),
        scores=torch.tensor([0.1, 0.9, 0.2, 0.8]),
    )
    right = XFeatImageFeatures(
        keypoints=torch.tensor([[10.0, 0.0], [11.0, 1.0], [12.0, 2.0], [13.0, 3.0]]),
        descriptors=torch.arange(4, 8).float().unsqueeze(1).expand(4, 64),
        scores=torch.tensor([0.05, 0.4, 0.95, 0.3]),
    )

    matcher.match_count_lighterglue(left, right)
    payload = glue.call_args.args[0]
    assert payload["keypoints0"].shape == (1, 2, 2)
    assert payload["keypoints1"].shape == (1, 2, 2)
    assert torch.equal(payload["keypoints0"][0], torch.tensor([[1.0, 1.0], [3.0, 3.0]]))
    assert torch.equal(payload["keypoints1"][0], torch.tensor([[12.0, 2.0], [11.0, 1.0]]))


def test_load_xfeat_image_square_vs_native(tmp_path: Path):
    path = tmp_path / "im.png"
    Image.new("RGB", (800, 600), color=(10, 20, 30)).save(path)
    device = torch.device("cpu")

    square = load_xfeat_image(
        path, flip=False, device=device, max_size=None, square_size=512
    )
    native = load_xfeat_image(
        path, flip=False, device=device, max_size=None, square_size=None
    )
    assert square.shape == (1, 3, 512, 512)
    assert native.shape == (1, 3, 600, 800)


def test_match_lighterglue_returns_keypoint_pairs():
    matcher = _matcher_without_model()
    glue = MagicMock()
    glue.return_value = {
        "matches": [torch.tensor([[0, 1], [2, 0]])],
        "scores": [torch.tensor([0.9, 0.4])],
    }
    matcher._lighterglue = glue
    left = XFeatImageFeatures(
        keypoints=torch.tensor([[0.0, 0.0], [1.0, 1.0], [10.0, 20.0]]),
        descriptors=torch.ones(3, 64),
        scores=torch.ones(3),
    )
    right = XFeatImageFeatures(
        keypoints=torch.tensor([[3.0, 3.0], [4.0, 5.0], [5.0, 5.0]]),
        descriptors=torch.ones(3, 64),
        scores=torch.ones(3),
    )
    pairs = matcher.match_lighterglue(left, right)
    assert pairs.left_xy.tolist() == [[0.0, 0.0], [10.0, 20.0]]
    assert pairs.right_xy.tolist() == [[4.0, 5.0], [3.0, 3.0]]
    assert pairs.scores == pytest.approx([0.9, 0.4], rel=1e-5)
    assert matcher.match_count_lighterglue(left, right) == 2
