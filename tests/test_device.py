"""web.device: CUDA, else MPS, else CPU, with the FRC_DEVICE override."""

import sys
import types

import pytest

from web import device as D


def _fake_torch(cuda: bool, mps: bool):
    t = types.SimpleNamespace()
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    t.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return t


@pytest.fixture
def fake_torch(monkeypatch):
    def install(cuda=False, mps=False):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda, mps))
    monkeypatch.delenv("FRC_DEVICE", raising=False)
    return install


@pytest.mark.parametrize("cuda,mps,want", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_automatic_order(fake_torch, cuda, mps, want):
    fake_torch(cuda=cuda, mps=mps)
    assert D.torch_device() == want


def test_override_picks_available_device(fake_torch, monkeypatch):
    fake_torch(cuda=False, mps=True)
    monkeypatch.setenv("FRC_DEVICE", "cpu")
    assert D.torch_device() == "cpu"


def test_override_to_missing_device_falls_back(fake_torch, monkeypatch, capsys):
    fake_torch(cuda=False, mps=True)
    monkeypatch.setenv("FRC_DEVICE", "cuda")
    assert D.torch_device() == "mps"
    assert "unavailable" in capsys.readouterr().err
