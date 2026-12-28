"""Day03/Day05 A：fetch_data 的本地小例子测试（不联网，用小表与假文件）。

FULL_TRAIN_COUNT/FULL_VAL_COUNT/FULL_TEST_COUNT 用 monkeypatch 改成小数字，
验证清单、下载校验与续传逻辑；`--split test` 只列出 fold 10 的记录。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fetch_data  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def header_text(name: str = "00001_lr", fs: int = 100, unit: str = "mV") -> str:
    lines = [f"{name} 12 {fs} 1000"]
    for lead in LEADS:
        lines.append(f"{name}.dat 16 1000.0(0)/{unit} 16 0 0 0 0 {lead}")
    return "\n".join(lines) + "\n"


def good_dat() -> bytes:
    return b"\x00" * (12 * 1000 * 2)


def write_record(root: Path, base_rel: str) -> None:
    base = root / base_rel
    base.parent.mkdir(parents=True, exist_ok=True)
    name = base.name
    Path(str(base) + ".hea").write_text(header_text(name), encoding="utf-8")
    Path(str(base) + ".dat").write_bytes(good_dat())


def make_data_root(
    tmp_path: Path, *, n_train: int = 2, n_val: int = 1, n_test: int = 0
) -> Path:
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(1, n_train + 1):
        rows.append(
            {
                "ecg_id": index,
                "patient_id": 100 + index,
                "strat_fold": 1,
                "filename_lr": f"records100/00000/{index:05d}_lr",
                "scp_codes": "{'NORM': 100.0}",
            }
        )
    for index in range(n_train + 1, n_train + n_val + 1):
        rows.append(
            {
                "ecg_id": index,
                "patient_id": 100 + index,
                "strat_fold": 9,
                "filename_lr": f"records100/00000/{index:05d}_lr",
                "scp_codes": "{'NORM': 100.0}",
            }
        )
    for offset in range(1, n_test + 1):
        index = 50 + offset
        rows.append(
            {
                "ecg_id": index,
                "patient_id": 200 + offset,
                "strat_fold": 10,
                "filename_lr": f"records100/00000/{index:05d}_lr",
                "scp_codes": "{'NORM': 100.0}",
            }
        )
    import pandas as pd

    pd.DataFrame(rows).to_csv(data_root / "ptbxl_database.csv", index=False)
    pd.DataFrame(
        {"diagnostic": [1.0], "diagnostic_class": ["NORM"]}, index=["NORM"]
    ).to_csv(data_root / "scp_statements.csv")
    return data_root


@pytest.fixture
def small_counts(monkeypatch):
    monkeypatch.setattr(fetch_data, "FULL_TRAIN_COUNT", 2)
    monkeypatch.setattr(fetch_data, "FULL_VAL_COUNT", 1)
    monkeypatch.setattr(fetch_data, "FULL_TEST_COUNT", 0)


def test_check_lists_missing_without_network(tmp_path, small_counts, monkeypatch):
    data_root = make_data_root(tmp_path)
    monkeypatch.setattr(
        fetch_data,
        "_download_file",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("检查模式不应联网")),
    )
    manifest_path = tmp_path / "artifacts" / "data" / "manifest.json"
    manifest = fetch_data.run_check(data_root, manifest_path)

    assert manifest["splits"]["train"] == {"records": 2, "ready": 0, "missing": 2}
    assert manifest["splits"]["val"] == {"records": 1, "ready": 0, "missing": 1}
    assert manifest["total_records"] == 3
    assert manifest["ready_records"] == 0
    assert manifest["missing_records"] == 3
    assert manifest["missing_files"] == 6
    assert len(manifest["missing"]) == 3
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["missing_records"] == 3


def test_check_counts_existing_files(tmp_path, small_counts):
    data_root = make_data_root(tmp_path)
    write_record(data_root, "records100/00000/00001_lr")
    manifest = fetch_data.run_check(data_root, tmp_path / "manifest.json")
    assert manifest["splits"]["train"] == {"records": 2, "ready": 1, "missing": 1}
    assert manifest["splits"]["val"] == {"records": 1, "ready": 0, "missing": 1}


def test_download_skips_existing_files(tmp_path, monkeypatch):
    data_root = make_data_root(tmp_path)
    write_record(data_root, "records100/00000/00001_lr")
    monkeypatch.setattr(
        fetch_data,
        "_download_file",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("已有文件不应再下载")),
    )
    result = fetch_data._download_record(
        data_root,
        "records100/00000/00001_lr",
        download_base="https://example.invalid/",
        timeout=1.0,
        retries=1,
    )
    assert result["ok"] is True
    assert result["failed"] == []


def test_download_only_missing_part_and_validate_then_rename(tmp_path, monkeypatch):
    data_root = make_data_root(tmp_path)
    base_rel = "records100/00000/00002_lr"
    write_record(data_root, base_rel)
    dat_path = data_root / f"{base_rel}.dat"
    dat_path.unlink()

    calls = []

    def fake_download(url, dst, *, timeout, retries):
        calls.append(url)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(good_dat())

    monkeypatch.setattr(fetch_data, "_download_file", fake_download)
    result = fetch_data._download_record(
        data_root, base_rel, download_base="https://example.invalid/", timeout=1.0, retries=1
    )
    assert result["ok"] is True
    assert calls == [f"https://example.invalid/{base_rel}.dat"]
    assert dat_path.is_file()
    assert not list(data_root.rglob("*.part"))


def test_download_rejects_bad_header_and_removes_temp(tmp_path, monkeypatch):
    data_root = make_data_root(tmp_path)
    base_rel = "records100/00000/00003_lr"

    def fake_download(url, dst, *, timeout, retries):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".hea"):
            dst.write_text(header_text("00003_lr", fs=50), encoding="utf-8")
        else:
            dst.write_bytes(good_dat())

    monkeypatch.setattr(fetch_data, "_download_file", fake_download)
    result = fetch_data._download_record(
        data_root, base_rel, download_base="https://example.invalid/", timeout=1.0, retries=1
    )
    assert result["ok"] is False
    assert "100 Hz" in result["error"]
    assert not (data_root / f"{base_rel}.hea").exists()
    assert not (data_root / f"{base_rel}.dat").exists()
    assert not list(data_root.rglob("*.part"))


def test_download_failure_recorded_without_raising(tmp_path, monkeypatch):
    data_root = make_data_root(tmp_path)

    def fake_download(url, dst, *, timeout, retries):
        raise RuntimeError(f"连接失败：{url}")

    monkeypatch.setattr(fetch_data, "_download_file", fake_download)
    result = fetch_data._download_record(
        data_root,
        "records100/00000/00004_lr",
        download_base="https://example.invalid/",
        timeout=1.0,
        retries=1,
    )
    assert result["ok"] is False
    assert "连接失败" in result["error"]
    assert result["failed"]


def test_validate_downloaded_files_checks_units_and_size(tmp_path):
    hea = tmp_path / "rec.hea"
    dat = tmp_path / "rec.dat"
    hea.write_text(header_text("rec"), encoding="utf-8")
    dat.write_bytes(good_dat())
    fetch_data.validate_downloaded_files(hea, dat)

    hea.write_text(header_text("rec", unit="uV"), encoding="utf-8")
    with pytest.raises(ValueError, match="mV"):
        fetch_data.validate_downloaded_files(hea, dat)

    hea.write_text(header_text("rec"), encoding="utf-8")
    dat.write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="24000"):
        fetch_data.validate_downloaded_files(hea, dat)


def test_split_test_lists_only_fold10(tmp_path, small_counts, monkeypatch):
    data_root = make_data_root(tmp_path, n_train=2, n_val=1, n_test=2)
    monkeypatch.setattr(fetch_data, "FULL_TEST_COUNT", 2)
    monkeypatch.setattr(
        fetch_data,
        "_download_file",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("检查模式不应联网")),
    )
    manifest_path = tmp_path / "artifacts" / "data" / "day05_test.json"
    manifest = fetch_data.run_check(data_root, manifest_path, split="test")

    assert manifest["split"] == "test"
    assert set(manifest["splits"]) == {"test"}
    assert manifest["splits"]["test"] == {"records": 2, "ready": 0, "missing": 2}
    assert manifest["total_records"] == 2
    assert {item["ecg_id"] for item in manifest["missing"]} == {51, 52}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["split"] == "test"


def test_default_split_stays_train_val(tmp_path, small_counts, monkeypatch):
    data_root = make_data_root(tmp_path, n_train=2, n_val=1, n_test=2)
    monkeypatch.setattr(fetch_data, "FULL_TEST_COUNT", 2)
    manifest = fetch_data.run_check(data_root, tmp_path / "manifest.json")
    assert set(manifest["splits"]) == {"train", "val"}
    assert manifest["split"] == "trainval"
    assert manifest["total_records"] == 3


def test_test_split_rejects_patient_overlap(tmp_path, small_counts, monkeypatch):
    data_root = make_data_root(tmp_path, n_train=2, n_val=1, n_test=1)
    monkeypatch.setattr(fetch_data, "FULL_TEST_COUNT", 1)
    import pandas as pd

    path = data_root / "ptbxl_database.csv"
    database = pd.read_csv(path)
    database.loc[database["ecg_id"] == 51, "patient_id"] = 101
    database.to_csv(path, index=False)

    with pytest.raises(ValueError, match="患者"):
        fetch_data.run_check(data_root, tmp_path / "manifest.json", split="test")


def test_download_split_test_only_downloads_test_files(tmp_path, small_counts, monkeypatch):
    data_root = make_data_root(tmp_path, n_train=2, n_val=1, n_test=2)
    monkeypatch.setattr(fetch_data, "FULL_TEST_COUNT", 2)
    monkeypatch.setattr(
        fetch_data, "resolve_download_base", lambda timeout=20.0: "https://example.invalid/"
    )
    downloaded = []

    def fake_download(url, dst, *, timeout, retries):
        downloaded.append(url)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".hea"):
            dst.write_text(header_text("rec"), encoding="utf-8")
        else:
            dst.write_bytes(good_dat())

    monkeypatch.setattr(fetch_data, "_download_file", fake_download)
    manifest_path = tmp_path / "day05_test.json"
    code = fetch_data.run_download(
        data_root, manifest_path, split="test", workers=2, timeout=1.0, retries=1
    )

    assert code == 0
    assert sorted(downloaded) == [
        "https://example.invalid/records100/00000/00051_lr.dat",
        "https://example.invalid/records100/00000/00051_lr.hea",
        "https://example.invalid/records100/00000/00052_lr.dat",
        "https://example.invalid/records100/00000/00052_lr.hea",
    ]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["split"] == "test"
    assert manifest["splits"]["test"] == {"records": 2, "ready": 2, "missing": 0}
    assert manifest["missing_records"] == 0
