import torch

from app.core.device import resolve_device


def test_resolve_device_auto_returns_cpu_when_no_accelerator(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    device = resolve_device("auto")

    assert device.type == "cpu"


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu").type == "cpu"
