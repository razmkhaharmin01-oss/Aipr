import importlib.util
from pathlib import Path


def load_download_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_reports_missing_s669_without_crashing(tmp_path, monkeypatch, capsys):
    module = load_download_script()
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(module, "VENDOR", tmp_path / "vendor")

    def fail_fetch(url, dest, timeout=120):
        raise OSError("network unavailable")

    monkeypatch.setattr(module, "fetch", fail_fetch)
    assert module.main() == 1
    output = capsys.readouterr().out
    assert "S669 CSV unavailable; skipping structure download" in output
    assert "network unavailable" in output
