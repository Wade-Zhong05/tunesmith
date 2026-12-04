"""Device selection across CPU and CUDA environments, including failed GPU setup.

AI attribution: OpenAI Codex, 2026-12-04. See ATTRIBUTION.md.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
import uvicorn

from tunesmith.app import runtime, server


@pytest.fixture
def cpu_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(runtime.sys, "executable", str(tmp_path / ".pixi/envs/default/python.exe"))
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.delenv("PIXI_ENVIRONMENT_NAME", raising=False)
    monkeypatch.setattr(runtime.importlib.metadata, "version", lambda _: "2.5.0+cpu")
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "pixi" if name == "pixi" else None)


def test_no_gpu_starts_cpu_without_preparing_cuda(cpu_runtime, monkeypatch):
    def unexpected_probe(*args, **kwargs):
        pytest.fail("A CPU-only machine should not prepare a CUDA environment")

    monkeypatch.setattr(runtime, "_cuda_works", unexpected_probe)
    assert runtime.select_runtime() == ("cpu", None)


def test_cpu_pytorch_switches_to_working_cuda_environment(cpu_runtime, monkeypatch):
    monkeypatch.setattr(runtime, "_nvidia_present", lambda: True)
    probes = []

    def probe(command, timeout):
        probes.append(command)
        return True

    monkeypatch.setattr(runtime, "_cuda_works", probe)
    device, command = runtime.select_runtime()
    assert device == "cuda"
    assert command == ["pixi", "run", "--locked", "-e", "cuda", "python"]
    assert probes == [command]


@pytest.mark.parametrize("failure", ["exit", "timeout", "missing"])
def test_failed_cuda_setup_falls_back_to_cpu(cpu_runtime, monkeypatch, failure):
    monkeypatch.setattr(runtime, "_nvidia_present", lambda: True)

    def failed_probe(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 600)
        if failure == "missing":
            raise FileNotFoundError("pixi is no longer available")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(runtime.subprocess, "run", failed_probe)
    assert runtime.select_runtime() == ("cpu", None)


def test_working_current_cuda_environment_is_reused(cpu_runtime, monkeypatch):
    monkeypatch.setattr(runtime.importlib.metadata, "version", lambda _: "2.5.0+cu126")
    monkeypatch.setattr(runtime, "_cuda_works", lambda command: True)
    assert runtime.select_runtime() == ("cuda", None)


def test_broken_cuda_environment_switches_to_default(cpu_runtime, monkeypatch):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "cuda")
    monkeypatch.setattr(runtime.importlib.metadata, "version", lambda _: "2.5.0+cu126")
    monkeypatch.setattr(runtime, "_cuda_works", lambda command: False)
    assert runtime.select_runtime() == ("cpu", ["pixi", "run", "--locked", "-e", "default", "python"])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_explicit_device_skips_environment_selection(monkeypatch, device):
    config = {}
    calls = []
    monkeypatch.setattr(server, "load_yaml", lambda path: {"device": "auto"})
    monkeypatch.setattr(server, "create_app", lambda cfg: config.update(cfg) or "app")
    monkeypatch.setattr(server.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    monkeypatch.setattr(runtime, "select_runtime", lambda: pytest.fail("An explicit device must skip selection"))
    server.main(["--device", device, "--port", "8765"])
    assert config["device"] == device
    assert calls == [("app", {"host": "127.0.0.1", "port": 8765})]


def test_environment_handoff_preserves_arguments_and_cannot_recurse(monkeypatch):
    prefix = ["pixi", "run", "--locked", "-e", "cuda", "python"]
    monkeypatch.setattr(server, "load_yaml", lambda path: {"device": "auto"})
    monkeypatch.setattr(runtime, "select_runtime", lambda: ("cuda", prefix))
    calls = []
    monkeypatch.setattr(subprocess, "call", lambda command, **kw: calls.append((command, kw)) or 0)
    monkeypatch.setattr(server, "create_app", lambda cfg: pytest.fail("Only the selected child should start the app"))
    argv = ["--config", "custom config.yaml", "--host", "127.0.0.1", "--port", "8765"]
    with pytest.raises(SystemExit) as exit_info:
        server.main(argv)
    assert exit_info.value.code == 0
    assert calls == [([*prefix, "-m", "tunesmith.app.server", *argv, "--device", "cuda"], {"cwd": server.ROOT})]
