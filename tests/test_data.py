"""Day01 A 第一、二轮：标签映射、记录读取与全库汇总的手写小例子测试。

全部用小例子验证，不依赖真实数据；本机存在真实数据时额外核对一次形状。
"""

from __future__ import annotations

import json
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
    build_labeled_table,
    build_summary,
    first_eligible_ecg_id,
    labels_from_codes,
    load_database,
    load_sample,
    load_statements,
    parse_scp_codes,
    split_ids,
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


# ---------------------------------------------------------------------------
# Day01 第二轮：全库汇总、划分检查与异常输入
# ---------------------------------------------------------------------------


def make_database(rows: list[dict]) -> pd.DataFrame:
    """小号记录表，至少包含 ecg_id、patient_id、strat_fold、scp_codes 四列。"""
    return pd.DataFrame(rows)


def test_build_summary_small_example(statements: pd.DataFrame) -> None:
    """任务书小例子：MI、MI+STTC、NORM 加一条全零。"""
    database = make_database(
        [
            {"ecg_id": 1, "patient_id": 101, "strat_fold": 1, "scp_codes": "{'IMI': 100.0}"},
            {"ecg_id": 2, "patient_id": 102, "strat_fold": 2, "scp_codes": "{'IMI': 80.0, 'ST1': 0.0}"},
            {"ecg_id": 3, "patient_id": 103, "strat_fold": 3, "scp_codes": "{'NORM': 0.0}"},
            {"ecg_id": 4, "patient_id": 104, "strat_fold": 4, "scp_codes": "{'SR': 100.0}"},
        ]
    )
    summary = build_summary(database, statements)

    assert summary["labels"] == ["NORM", "MI", "STTC", "CD", "HYP"]
    assert summary["before"] == {"records": 4, "patients": 4}
    assert summary["after"] == {"records": 3, "patients": 3}
    assert summary["excluded_no_label"] == 1
    assert summary["multi_label_records"] == 1
    assert summary["positive_counts"] == [1, 2, 1, 0, 0]
    assert summary["positive_rates"] == pytest.approx([1 / 3, 2 / 3, 1 / 3, 0.0, 0.0])
    assert summary["splits"]["train"] == {"records": 3, "patients": 3}
    assert summary["splits"]["val"] == {"records": 0, "patients": 0}
    assert summary["splits"]["test"] == {"records": 0, "patients": 0}
    assert summary["patient_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    assert summary["cooccurrence"][1][2] == 1
    assert summary["cooccurrence"][2][1] == 1


def test_build_summary_conservation_and_splits(statements: pd.DataFrame) -> None:
    """计数守恒、各集合加总、患者交集、共现矩阵对称与对角线。"""
    database = make_database(
        [
            {"ecg_id": 1, "patient_id": 1, "strat_fold": 1, "scp_codes": "{'NORM': 100.0}"},
            {"ecg_id": 2, "patient_id": 1, "strat_fold": 4, "scp_codes": "{'IMI': 100.0}"},
            {"ecg_id": 3, "patient_id": 2, "strat_fold": 8, "scp_codes": "{'ST1': 100.0, 'NORM': 100.0}"},
            {"ecg_id": 4, "patient_id": 3, "strat_fold": 8, "scp_codes": "{'SR': 100.0}"},
            {"ecg_id": 5, "patient_id": 4, "strat_fold": 9, "scp_codes": "{'IMI': 100.0, 'ST1': 100.0}"},
            {"ecg_id": 6, "patient_id": 5, "strat_fold": 10, "scp_codes": "{'LVH': 100.0}"},
        ]
    )
    summary = build_summary(database, statements)

    assert summary["before"] == {"records": 6, "patients": 5}
    assert summary["after"] == {"records": 5, "patients": 4}
    assert summary["excluded_no_label"] == 1
    assert summary["multi_label_records"] == 2
    assert summary["positive_counts"] == [2, 2, 2, 0, 1]
    assert summary["splits"]["train"] == {"records": 3, "patients": 2}
    assert summary["splits"]["val"] == {"records": 1, "patients": 1}
    assert summary["splits"]["test"] == {"records": 1, "patients": 1}

    # 只多标签时各类占比之和可以超过 100%，分母是保留记录数
    total_rate = sum(summary["positive_rates"])
    assert total_rate > 1.0

    assert summary["before"]["records"] == (
        summary["after"]["records"] + summary["excluded_no_label"]
    )
    assert sum(part["records"] for part in summary["splits"].values()) == summary["after"]["records"]
    assert sum(part["patients"] for part in summary["splits"].values()) == summary["after"]["patients"]
    assert all(value == 0 for value in summary["patient_overlap"].values())

    matrix = np.asarray(summary["cooccurrence"])
    counts = np.asarray(summary["positive_counts"])
    assert matrix.shape == (5, 5)
    assert np.array_equal(matrix, matrix.T)
    assert np.array_equal(np.diag(matrix), counts)


def _single_record(**overrides) -> dict:
    row = {
        "ecg_id": 1,
        "patient_id": 10,
        "strat_fold": 1,
        "scp_codes": "{'NORM': 100.0}",
    }
    row.update(overrides)
    return row


def test_missing_required_column_rejected(statements: pd.DataFrame) -> None:
    database = make_database([{"ecg_id": 1, "patient_id": 1, "strat_fold": 1}])
    with pytest.raises(ValueError, match="scp_codes"):
        build_summary(database, statements)


def test_duplicate_ecg_id_rejected(statements: pd.DataFrame) -> None:
    database = make_database(
        [
            _single_record(),
            _single_record(patient_id=11, strat_fold=2, scp_codes="{'IMI': 100.0}"),
        ]
    )
    with pytest.raises(ValueError, match="ecg_id"):
        build_summary(database, statements)


def test_missing_patient_id_rejected(statements: pd.DataFrame) -> None:
    database = make_database([_single_record(patient_id=np.nan)])
    with pytest.raises(ValueError, match="patient_id"):
        build_summary(database, statements)


def test_non_integer_fold_rejected(statements: pd.DataFrame) -> None:
    database = make_database([_single_record(strat_fold=1.5)])
    with pytest.raises(ValueError, match="strat_fold"):
        build_summary(database, statements)


@pytest.mark.parametrize("fold", [0, 11, -1])
def test_out_of_range_fold_rejected(statements: pd.DataFrame, fold: int) -> None:
    database = make_database([_single_record(strat_fold=fold)])
    with pytest.raises(ValueError, match="strat_fold"):
        build_summary(database, statements)


def test_cross_split_patient_rejected(statements: pd.DataFrame) -> None:
    database = make_database(
        [
            _single_record(ecg_id=1, patient_id=42, strat_fold=2),
            _single_record(ecg_id=2, patient_id=42, strat_fold=9, scp_codes="{'IMI': 100.0}"),
        ]
    )
    with pytest.raises(ValueError, match="train/val"):
        build_summary(database, statements)


def test_zero_valid_records_rejected(statements: pd.DataFrame) -> None:
    database = make_database(
        [
            _single_record(ecg_id=1, scp_codes="{'SR': 100.0}"),
            _single_record(ecg_id=2, patient_id=11, scp_codes="{'LVOLT': 0.0}"),
        ]
    )
    with pytest.raises(ValueError, match="有效记录为零"):
        build_summary(database, statements)


def test_run_summary_needs_only_csv(tmp_path, monkeypatch, statements: pd.DataFrame) -> None:
    """只放两张 CSV、不放波形，summary 也能通过，且不调用 load_sample。"""
    import prepare as prepare_module

    data_root = tmp_path / "data"
    data_root.mkdir()
    database = make_database(
        [
            _single_record(ecg_id=1, patient_id=11, strat_fold=1, scp_codes="{'IMI': 100.0}"),
            _single_record(ecg_id=2, patient_id=12, strat_fold=9, scp_codes="{'NORM': 100.0}"),
            _single_record(ecg_id=3, patient_id=13, strat_fold=10, scp_codes="{'SR': 100.0}"),
        ]
    )
    database.to_csv(data_root / "ptbxl_database.csv", index=False)
    statements.to_csv(data_root / "scp_statements.csv")

    def _boom(*args, **kwargs):
        raise AssertionError("summary 不应调用 load_sample 或读取波形")

    monkeypatch.setattr(prepare_module, "load_sample", _boom)

    out_path = tmp_path / "artifacts" / "data" / "summary.json"
    assert prepare_module.run_summary(data_root=data_root, out_path=out_path) == 0
    assert not (data_root / "records100").exists()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["labels"] == ["NORM", "MI", "STTC", "CD", "HYP"]
    assert payload["before"] == {"records": 3, "patients": 3}
    assert payload["after"] == {"records": 2, "patients": 2}
    assert payload["excluded_no_label"] == 1
    assert payload["multi_label_records"] == 0
    assert payload["positive_counts"] == [1, 1, 0, 0, 0]
    assert isinstance(payload["cooccurrence"][0][0], int)
    assert payload["splits"]["train"] == {"records": 1, "patients": 1}
    assert payload["splits"]["val"] == {"records": 1, "patients": 1}
    assert payload["splits"]["test"] == {"records": 0, "patients": 0}
    assert payload["patient_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }


def test_run_summary_failure_writes_nothing(tmp_path, monkeypatch) -> None:
    """检查失败时返回非零且不写 summary.json，不能把失败当通过。"""
    import prepare as prepare_module

    data_root = tmp_path / "data"
    data_root.mkdir()
    database = make_database(
        [
            _single_record(ecg_id=1, patient_id=1, strat_fold=1, scp_codes="{'NORM': 100.0}"),
            _single_record(ecg_id=1, patient_id=2, strat_fold=2, scp_codes="{'IMI': 100.0}"),
        ]
    )
    database.to_csv(data_root / "ptbxl_database.csv", index=False)
    make_statements(
        [("NORM", 1.0, "NORM"), ("IMI", 1.0, "MI")]
    ).to_csv(data_root / "scp_statements.csv")

    out_path = tmp_path / "artifacts" / "data" / "summary.json"
    assert prepare_module.run_summary(data_root=data_root, out_path=out_path) == 1
    assert not out_path.exists()


def test_run_summary_missing_csv_exits_nonzero(tmp_path) -> None:
    import prepare as prepare_module

    out_path = tmp_path / "summary.json"
    assert prepare_module.run_summary(data_root=tmp_path / "data", out_path=out_path) == 1
    assert not out_path.exists()


def test_split_ids_folds_and_zero_label_exclusion() -> None:
    """split_ids：train=fold 1–8、val=9、test=10，按编号升序，全零记录不计入。"""
    database = make_database(
        [
            _single_record(ecg_id=5, patient_id=5, strat_fold=8, scp_codes="{'NORM': 100.0}"),
            _single_record(ecg_id=2, patient_id=2, strat_fold=1, scp_codes="{'IMI': 0.0}"),
            _single_record(ecg_id=4, patient_id=4, strat_fold=1, scp_codes="{'SR': 100.0}"),
            _single_record(ecg_id=7, patient_id=7, strat_fold=9, scp_codes="{'NORM': 100.0}"),
            _single_record(ecg_id=9, patient_id=9, strat_fold=10, scp_codes="{'LVH': 100.0}"),
        ]
    )
    statements = make_statements(
        [("NORM", 1.0, "NORM"), ("IMI", 1.0, "MI"), ("LVH", 1.0, "HYP"), ("SR", np.nan, np.nan)]
    )
    table, labels = build_labeled_table(database, statements)
    ids = split_ids(table, labels)
    assert ids["train"] == [2, 5]
    assert ids["val"] == [7]
    assert ids["test"] == [9]
    assert set(ids["train"]).isdisjoint(ids["val"])
