"""Day01 A 第一轮：标签映射与记录读取的手写小例子测试。

全部用小例子验证，不依赖真实数据；本机存在真实数据时额外核对一次形状。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    CLASSES,
    first_eligible_ecg_id,
    labels_from_codes,
    load_sample,
    parse_scp_codes,
)


def make_statements(rows: list[tuple[str, object, object]]) -> pd.DataFrame:
    """由 (代码, diagnostic, diagnostic_class) 构造小号 scp_statements 表。"""
    return pd.DataFrame(
        [
            {"code": code, "diagnostic": diag, "diagnostic_class": cls}
            for code, diag, cls in rows
        ]
    ).set_index("code")


@pytest.fixture
def statements() -> pd.DataFrame:
    return make_statements(
        [
            ("NORM", 1.0, "NORM"),
            ("IMI", 1.0, "MI"),
            ("AMI", 1.0, "MI"),  # 两个不同代码归到同一类 MI
            ("ST1", 1.0, "STTC"),
            ("CD1", 1.0, "CD"),
            ("LVH", 1.0, "HYP"),
            ("SR", np.nan, np.nan),  # 节律码，非诊断
            ("LVOLT", np.nan, np.nan),  # 形态码，非诊断
            ("NOCLASS", 1.0, np.nan),  # 诊断=1 但没有类别，应忽略
            ("ODD", 1.0, "XYZ"),  # 类别不在五类内，应忽略
        ]
    )


def test_column_order_is_fixed(statements: pd.DataFrame) -> None:
    """五列顺序固定为 NORM, MI, STTC, CD, HYP。"""
    y = labels_from_codes(
        {"HYP": 1.0, "HYP_L": 0.0, "LVH": 100.0, "CD1": 100.0, "ST1": 100.0,
         "AMI": 100.0, "NORM": 100.0},
        statements,
    )
    assert np.array_equal(y, [1, 1, 1, 1, 1])
    assert y.dtype.kind == "i"
    assert list(CLASSES) == ["NORM", "MI", "STTC", "CD", "HYP"]

    only_hyp = labels_from_codes({"LVH": 100.0}, statements)
    assert np.array_equal(only_hyp, [0, 0, 0, 0, 1])
    norm_and_mi = labels_from_codes({"NORM": 100.0, "IMI": 100.0}, statements)
    assert np.array_equal(norm_and_mi, [1, 1, 0, 0, 0])


def test_two_codes_same_class_deduplicated(statements: pd.DataFrame) -> None:
    """IMI 和 AMI 都归 MI，结果只置 1，不累加。"""
    y = labels_from_codes({"IMI": 100.0, "AMI": 80.0}, statements)
    assert np.array_equal(y, [0, 1, 0, 0, 0])
    assert set(np.unique(y)) <= {0, 1}


def test_non_diagnostic_codes_ignored(statements: pd.DataFrame) -> None:
    """SR、LVOLT 这类非诊断码不产生标签。"""
    y = labels_from_codes({"SR": 100.0, "LVOLT": 50.0, "NORM": 80.0}, statements)
    assert np.array_equal(y, [1, 0, 0, 0, 0])
    assert np.array_equal(
        labels_from_codes({"NOCLASS": 100.0, "ODD": 100.0}, statements),
        [0, 0, 0, 0, 0],
    )


def test_zero_likelihood_valid_code_kept(statements: pd.DataFrame) -> None:
    """likelihood 为 0 的有效诊断码仍算存在。"""
    assert np.array_equal(
        labels_from_codes({"NORM": 0.0}, statements), [1, 0, 0, 0, 0]
    )
    assert np.array_equal(
        labels_from_codes({"IMI": 0.0, "SR": 100.0}, statements), [0, 1, 0, 0, 0]
    )


def test_all_zero_is_not_normal(statements: pd.DataFrame) -> None:
    """只有非诊断码时保持全零，不能转成 NORM。"""
    y = labels_from_codes({"SR": 100.0, "LVOLT": 0.0}, statements)
    assert np.array_equal(y, [0, 0, 0, 0, 0])
    assert y[CLASSES.index("NORM")] == 0


def test_parse_scp_codes_is_safe(tmp_path, monkeypatch) -> None:
    """安全解析：正常字典可解析，代码注入不被执行。"""
    assert parse_scp_codes("{'NORM': 100.0, 'SR': 0.0}") == {
        "NORM": 100.0,
        "SR": 0.0,
    }
    assert parse_scp_codes("{'NORM': 0.0}") == {"NORM": 0.0}
    assert parse_scp_codes(None) == {}
    assert parse_scp_codes(float("nan")) == {}

    monkeypatch.chdir(tmp_path)
    payload = "__import__('pathlib').Path('pwned.txt').write_text('x')"
    with pytest.raises(ValueError):
        parse_scp_codes(payload)
    assert not (tmp_path / "pwned.txt").exists()

    with pytest.raises(ValueError):
        parse_scp_codes("123")
    with pytest.raises(ValueError):
        parse_scp_codes("{'NORM': 'high'}")


def test_first_eligible_ecg_id(statements: pd.DataFrame) -> None:
    """按 ecg_id 升序取 fold 1–8 且映射后至少一个标签的第一条。"""
    database = pd.DataFrame(
        [
            {"ecg_id": 7, "strat_fold": 1, "scp_codes": "{'SR': 100.0}"},
            {"ecg_id": 5, "strat_fold": 9, "scp_codes": "{'NORM': 100.0}"},
            {"ecg_id": 3, "strat_fold": 2, "scp_codes": "{'IMI': 0.0}"},
            {"ecg_id": 2, "strat_fold": 10, "scp_codes": "{'NORM': 100.0}"},
        ]
    )
    assert first_eligible_ecg_id(database, statements) == 3


def test_first_eligible_ecg_id_none(statements: pd.DataFrame) -> None:
    database = pd.DataFrame(
        [{"ecg_id": 1, "strat_fold": 9, "scp_codes": "{'NORM': 100.0}"}]
    )
    with pytest.raises(ValueError):
        first_eligible_ecg_id(database, statements)


def test_load_sample_reports_missing_files(tmp_path) -> None:
    """缺真实数据时说清楚缺哪个文件，不改用假数据。"""
    with pytest.raises(FileNotFoundError) as excinfo:
        load_sample(1, data_root=tmp_path)
    assert "ptbxl_database.csv" in str(excinfo.value)

    (tmp_path / "ptbxl_database.csv").write_text(
        "ecg_id,strat_fold,filename_lr,scp_codes\n"
        "1,3,records100/00000/00001_lr,\"{'NORM': 100.0}\"\n",
        encoding="utf-8",
    )
    (tmp_path / "scp_statements.csv").write_text(
        "Unnamed: 0,description,diagnostic,diagnostic_class\n"
        "NORM,normal ECG,1.0,NORM\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError) as excinfo:
        load_sample(1, data_root=tmp_path)
    message = str(excinfo.value)
    assert "00001_lr.hea" in message
    assert "00001_lr.dat" in message


HAS_CSV = (ROOT / "data" / "ptbxl_database.csv").is_file() and (
    ROOT / "data" / "scp_statements.csv"
).is_file()


@pytest.mark.skipif(not HAS_CSV, reason="本机没有 PTB-XL 真实数据文件")
def test_real_sample_read() -> None:
    """本机有真实数据时核对：一条记录读出 [12, 1000] float32 与五位标签。"""
    from src.data import load_database, load_statements

    data_root = ROOT / "data"
    database = load_database(data_root)
    statements = load_statements(data_root)
    ecg_id = first_eligible_ecg_id(database, statements)
    try:
        signal, leads, y = load_sample(ecg_id, data_root=data_root)
    except FileNotFoundError:
        pytest.skip("本机只有 CSV，缺少所选记录的 .hea/.dat 波形文件")

    assert signal.shape == (12, 1000)
    assert signal.dtype == np.float32
    assert np.isfinite(signal).all()
    assert len(leads) == 12 and all(isinstance(name, str) and name for name in leads)
    assert y.shape == (5,)
    assert set(np.unique(y)) <= {0, 1}
    assert int(y.sum()) >= 1
