"""Core unit tests for cyclic loss, CNN architectures, MC-Dropout, and FastAPI security guards."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from server import TrainStartRequest, app, resolve_within, sanitize_csv_cell
from src.losses import CyclicOrdinalLoss, build_cyclic_distance_matrix
from src.models import VirtualStainDecoder, build_model
from src.trainer import safe_exp_dir


def test_cyclic_distance_matrix_is_circular():
    d = build_cyclic_distance_matrix(7)
    assert d.shape == (7, 7)
    assert float(d[0, 0]) == 0.0
    assert float(d[0, 6]) == 1.0  # Telophase wraps back to G1
    assert float(d[6, 0]) == 1.0
    assert float(d[0, 3]) == 3.0
    assert torch.equal(d, d.T)


def test_cyclic_ordinal_loss_penalizes_distant_errors_more():
    crit = CyclicOrdinalLoss(num_classes=7)
    target = torch.tensor([0])
    logits_near = torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    logits_far = torch.tensor([[0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]], requires_grad=True)
    loss_near = crit(logits_near, target)
    loss_far = crit(logits_far, target)
    assert float(loss_far.detach()) > float(loss_near.detach())
    loss_far.backward()
    assert logits_far.grad is not None


@pytest.mark.parametrize(
    ("model_name", "in_ch"),
    [
        ("simple_cnn", 3),
        ("bio_cnn", 3),
        ("cbam_cellnet", 2),
        ("resnet18", 2),
        ("resnet18", 3),
    ],
)
def test_models_forward_and_mc_dropout_eval_bn(model_name: str, in_ch: int):
    model = build_model(model_name, in_channels=in_ch, num_classes=7, pretrained=False)
    model.eval()
    x = torch.randn(2, in_ch, 66, 66)
    logits = model(x)
    assert logits.shape == (2, 7)
    probs, ent = model.predict_with_uncertainty(x, n_samples=4)
    assert probs.shape == (2, 7)
    assert ent.shape == (2,)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-4)
    # BatchNorm must remain in eval mode after MC-Dropout
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            assert not m.training


def test_virtual_stain_decoder_output_shape():
    m6 = build_model("resnet18", in_channels=2, num_classes=7, pretrained=False)
    dec = VirtualStainDecoder()
    x = torch.randn(2, 2, 66, 66)
    feat, pyr = m6.forward_pyramid(x)
    ch4 = dec(pyr)
    assert feat.shape == (2, 512)
    assert ch4.shape == (2, 1, 66, 66)
    assert float(ch4.detach().min()) >= 0.0 and float(ch4.detach().max()) <= 1.0


def test_path_containment_and_exp_name_validation(tmp_path: Path):
    good = resolve_within(tmp_path, "sub/file.pt")
    assert good.is_relative_to(tmp_path.resolve())
    with pytest.raises(HTTPException):
        resolve_within(tmp_path, "../../etc/passwd")
    with pytest.raises(HTTPException):
        resolve_within(tmp_path, "/etc/passwd")
    with pytest.raises(ValueError):
        safe_exp_dir(tmp_path, "../escape")
    with pytest.raises(ValidationError):
        TrainStartRequest(exp_name="../bad")
    with pytest.raises(ValidationError):
        TrainStartRequest(lr=5.0)
    ok = TrainStartRequest(exp_name="Valid_Run-01", lr=0.001, epochs=6)
    assert ok.exp_name == "Valid_Run-01"


def test_csv_formula_injection_sanitization():
    assert sanitize_csv_cell("=CMD|' /C calc'!A0").startswith("'")
    assert sanitize_csv_cell("+1+1").startswith("'")
    assert sanitize_csv_cell("-2+3").startswith("'")
    assert sanitize_csv_cell("@SUM(A1)").startswith("'")
    assert sanitize_csv_cell("cell_31563.png") == "cell_31563.png"
    assert sanitize_csv_cell(0.935) == 0.935


def test_api_security_routes(monkeypatch: pytest.MonkeyPatch):
    import numpy as np
    import server

    fake_packed = {
        "images": np.zeros((14, 3, 66, 66), dtype=np.uint8),
        "labels": np.arange(14, dtype=np.int64) % 7,
        "train_idx": np.arange(0, 10, dtype=np.int64),
        "val_idx": np.arange(10, 12, dtype=np.int64),
        "test_idx": np.arange(12, 14, dtype=np.int64),
        "ch_mean": np.array([0.5, 0.5, 0.5], dtype=np.float32),
        "ch_std": np.array([0.2, 0.2, 0.2], dtype=np.float32),
    }
    monkeypatch.setattr(server, "get_runtime", lambda: (fake_packed, torch.device("cpu"), None))

    client = TestClient(app)
    res_404 = client.get("/api/does-not-exist")
    assert res_404.status_code == 404
    res_meta = client.get("/api/meta")
    assert res_meta.status_code == 200
    assert "checkpoints" in res_meta.json() and "phases" in res_meta.json()
    res_bad_train = client.post("/api/train/start", json={"exp_name": "../escape", "lr": 0.001})
    assert res_bad_train.status_code == 422
    res_bad_fig = client.get("/api/figures/..%2Fserver.py")
    assert res_bad_fig.status_code in (400, 404)
    res_bad_csv = client.get("/api/batch/csv/nonexistent-token")
    assert res_bad_csv.status_code == 400
    res_missing_csv = client.get("/api/batch/csv/" + "0" * 32)
    assert res_missing_csv.status_code == 404
