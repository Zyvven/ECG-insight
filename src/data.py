"""PTB-XL 数据读取与标签映射（Day01 A 第一、二轮）。

- 第一轮：给定 ecg_id，从官方 100 Hz 记录读出 12 条物理单位波形，
  并把 scp_codes 映射成 NORM / MI / STTC / CD / HYP 五个 0/1 标签。
- 第二轮：只用两张 CSV 做全库统计和患者划分检查，不读波形。

标签规则：只取 scp_statements 中 diagnostic=1 的代码，按 diagnostic_class 取并集，
代码值（likelihood）为 0 也算存在，全零向量不转 NORM；安全解析 scp_codes，不使用 eval。
波形规则：文件头原始导联顺序，形状 [12, 1000]，float32，单位 mV，时间优先布局已转置。
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

CLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
CLASS_INDEX: dict[str, int] = {name: index for index, name in enumerate(CLASSES)}

EXPECTED_FS = 100
EXPECTED_LEADS = 12
EXPECTED_SAMPLES = 1000
EXPECTED_UNIT = "mV"

REQUIRED_DATABASE_COLUMNS: tuple[str, ...] = (
    "ecg_id",
    "patient_id",
    "strat_fold",
    "scp_codes",
)


def parse_scp_codes(raw) -> dict[str, float]:
    """把数据库里的 scp_codes 文本安全解析为 {代码: likelihood}。

    例如 "{'NORM': 100.0, 'SR': 0.0}"。只允许字面量字典，
    不执行任何代码；格式不对时抛出 ValueError。
    """
    if raw is None:
        return {}
    if isinstance(raw, float) and np.isnan(raw):
        return {}
    if isinstance(raw, dict):
        data = raw
    else:
        text = str(raw).strip()
        if not text or text.lower() == "nan":
            return {}
        try:
            data = ast.literal_eval(text)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"无法解析 scp_codes：{text!r}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"scp_codes 应为字典，实际为 {type(data).__name__}")
    codes: dict[str, float] = {}
    for code, value in data.items():
        if not isinstance(code, str) or not code:
            raise ValueError(f"scp_codes 的代码应为非空字符串：{code!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"scp_codes 的 likelihood 应为数值：{value!r}")
        codes[code] = float(value)
    return codes


def labels_from_codes(codes: dict[str, float], statements: pd.DataFrame) -> np.ndarray:
    """把 {代码: likelihood} 映射成五位 0/1 整数标签。

    - 只取 statements 中 diagnostic=1 的代码，按 diagnostic_class 取并集；
    - 代码值 0 也算存在，是否计入只看代码本身；
    - 多个代码归到同一类只置 1，不累加；
    - 没有任何诊断代码时保持全零，不会转成 NORM。
    """
    y = np.zeros(len(CLASSES), dtype=int)
    for code in codes:
        if code not in statements.index:
            continue
        row = statements.loc[code]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        diagnostic = row.get("diagnostic")
        if pd.isna(diagnostic) or float(diagnostic) != 1.0:
            continue
        diagnostic_class = row.get("diagnostic_class")
        if pd.isna(diagnostic_class) or diagnostic_class not in CLASS_INDEX:
            continue
        y[CLASS_INDEX[diagnostic_class]] = 1
    return y


def load_statements(data_root="data") -> pd.DataFrame:
    """读取 scp_statements.csv，以诊断代码为索引。"""
    path = Path(data_root) / "scp_statements.csv"
    if not path.is_file():
        raise FileNotFoundError(f"缺少数据文件：{path}")
    return pd.read_csv(path, index_col=0)


def load_database(data_root="data") -> pd.DataFrame:
    """读取 ptbxl_database.csv。"""
    path = Path(data_root) / "ptbxl_database.csv"
    if not path.is_file():
        raise FileNotFoundError(f"缺少数据文件：{path}")
    return pd.read_csv(path)


def first_eligible_ecg_id(database: pd.DataFrame, statements: pd.DataFrame) -> int:
    """按 ecg_id 升序，取第一条 fold（strat_fold）1–8 且映射后至少有一个标签的记录。"""
    ordered = database.sort_values("ecg_id")
    for _, row in ordered.iterrows():
        fold = row.get("strat_fold")
        if pd.isna(fold):
            continue
        try:
            fold_value = int(fold)
        except (TypeError, ValueError):
            continue
        if not 1 <= fold_value <= 8:
            continue
        y = labels_from_codes(parse_scp_codes(row.get("scp_codes")), statements)
        if y.any():
            return int(row["ecg_id"])
    raise ValueError("数据库中没有找到 fold 1–8 且至少有一个诊断标签的记录")


def _read_record_signal(base: Path) -> tuple[np.ndarray, list[str]]:
    """读一条 PTB-XL 100 Hz 记录的物理波形并校验，返回 ([12, 1000] float32, 12 个导联名)。"""
    hea_path = Path(str(base) + ".hea")
    dat_path = Path(str(base) + ".dat")
    missing = [str(path) for path in (hea_path, dat_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少记录文件：" + "、".join(missing))

    if hasattr(wfdb, "read_record"):
        # wfdb >= 6.3 把 rdrecord 标为弃用，新接口默认返回 RecordData
        record = wfdb.read_record(str(base), layout="uniform").to_legacy_record()
    else:
        record = wfdb.rdrecord(str(base))

    if record.fs != EXPECTED_FS:
        raise ValueError(f"采样率应为 {EXPECTED_FS} Hz，实际为 {record.fs}")
    if record.p_signal is None:
        raise ValueError("记录没有物理信号（p_signal 为空）")
    raw = np.asarray(record.p_signal)
    if raw.ndim != 2 or raw.shape[1] != EXPECTED_LEADS:
        raise ValueError(f"信号应为 [样本, 导联]=[?, {EXPECTED_LEADS}]，实际为 {raw.shape}")
    if raw.shape[0] != EXPECTED_SAMPLES:
        raise ValueError(f"信号长度应为 {EXPECTED_SAMPLES} 点，实际为 {raw.shape[0]}")
    if not np.isfinite(raw).all():
        raise ValueError("信号包含 NaN 或 Inf")

    leads = list(record.sig_name or [])
    if len(leads) != EXPECTED_LEADS:
        raise ValueError(f"导联数应为 {EXPECTED_LEADS}，实际为 {len(leads)}")
    units = list(record.units or [])
    if len(units) != EXPECTED_LEADS or any(str(u).strip() != EXPECTED_UNIT for u in units):
        raise ValueError(f"12 个导联的单位应均为 {EXPECTED_UNIT}，实际为 {units}")

    signal = np.ascontiguousarray(raw.T, dtype=np.float32)
    return signal, leads


def load_sample(ecg_id: int, *, data_root="data"):
    """读一条 PTB-XL 100 Hz 记录，返回 (signal, leads, y)。

    signal: float32，[12, 1000]，文件头导联顺序，物理单位（mV）。
    leads:  12 个原始导联名称。
    y:      五位 0/1 整数数组，顺序固定为 NORM, MI, STTC, CD, HYP。
    """
    root = Path(data_root)
    database = load_database(root)
    statements = load_statements(root)

    matches = database.loc[database["ecg_id"] == int(ecg_id)]
    if matches.empty:
        raise KeyError(f"ecg_id={ecg_id} 不在 ptbxl_database.csv 中")
    row = matches.iloc[0]

    y = labels_from_codes(parse_scp_codes(row["scp_codes"]), statements)
    signal, leads = _read_record_signal(root / str(row["filename_lr"]))
    return signal, leads, y


def load_many_samples(
    ecg_ids: list[int],
    *,
    data_root="data",
    database: pd.DataFrame | None = None,
    statements: pd.DataFrame | None = None,
    progress_every: int = 0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """集中读取数据表后按编号读多条记录（可传入已读入的表，避免每条重读 CSV）。

    返回 (signals, leads, y)：
    - signals: float32 [n, 12, 1000]，物理单位 mV，文件头导联顺序；
    - leads: 第一条记录的 12 个原始导联名，所有记录的导联顺序必须完全一致；
    - y: int64 [n, 5]，顺序固定为 NORM, MI, STTC, CD, HYP。
    任一记录缺文件时列出全部缺失文件并抛出 FileNotFoundError。
    progress_every>0 时每读取这么多条打印一次进度。
    """
    if not ecg_ids:
        raise ValueError("ecg_ids 不能为空")

    root = Path(data_root)
    table = load_database(root) if database is None else database
    statements_table = load_statements(root) if statements is None else statements

    lookup = table.set_index("ecg_id")
    rows = []
    for ecg_id in ecg_ids:
        key = int(ecg_id)
        if key not in lookup.index:
            raise KeyError(f"ecg_id={ecg_id} 不在 ptbxl_database.csv 中")
        row = lookup.loc[key]
        if isinstance(row, pd.DataFrame):
            raise ValueError(f"ecg_id={ecg_id} 在数据库中不唯一")
        rows.append(row)

    bases = [root / str(row["filename_lr"]) for row in rows]
    missing = [
        str(Path(str(base) + suffix))
        for base in bases
        for suffix in (".hea", ".dat")
        if not Path(str(base) + suffix).is_file()
    ]
    if missing:
        raise FileNotFoundError("缺少记录文件：" + "、".join(missing))

    signals: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    expected_leads: list[str] | None = None
    for index, (row, base) in enumerate(zip(rows, bases), start=1):
        signal, leads = _read_record_signal(base)
        if expected_leads is None:
            expected_leads = leads
        elif leads != expected_leads:
            raise ValueError(f"导联顺序不一致：期望 {expected_leads}，实际 {leads}")
        signals.append(signal)
        labels.append(labels_from_codes(parse_scp_codes(row["scp_codes"]), statements_table))
        if progress_every and index % progress_every == 0:
            print(f"读取波形：{index}/{len(rows)}")

    return np.stack(signals).astype(np.float32), list(expected_leads or []), np.vstack(labels).astype(np.int64)


# ---------------------------------------------------------------------------
# Day01 第二轮：全库汇总与患者划分检查（只用两张 CSV）
# ---------------------------------------------------------------------------


def _require_database_columns(database: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_DATABASE_COLUMNS if column not in database.columns]
    if missing:
        raise ValueError("ptbxl_database.csv 缺少必需列：" + ", ".join(missing))


def _as_integral_series(series: pd.Series, name: str) -> pd.Series:
    """先校验再转成整数；空值、小数和非数值都直接报错，不截断。"""
    if series.isna().any():
        raise ValueError(f"{name} 存在空值")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"{name} 应为整数")
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 存在无法解析为整数的值") from exc
    if numeric.isna().any():
        raise ValueError(f"{name} 存在空值")
    if np.issubdtype(numeric.dtype, np.floating):
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} 存在非有限值")
        if not (values == np.floor(values)).all():
            raise ValueError(f"{name} 存在非整数值（不做截断）")
    elif not np.issubdtype(numeric.dtype, np.integer):
        raise ValueError(f"{name} 应为整数")
    return numeric.astype("int64")


def _fold_split(fold: pd.Series) -> pd.Series:
    values = fold.to_numpy()
    return pd.Series(
        np.where(values <= 8, "train", np.where(values == 9, "val", "test")),
        index=fold.index,
    )


def _patients_by_split(table: pd.DataFrame) -> dict[str, set]:
    split = _fold_split(table["strat_fold"])
    return {
        name: set(table.loc[split == name, "patient_id"].tolist())
        for name in ("train", "val", "test")
    }


def _check_patient_split_overlap(table: pd.DataFrame) -> None:
    """按原表检查同一患者是否同时出现在 train/val/test；有则报错，不挪动记录。"""
    patients = _patients_by_split(table)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = patients[left] & patients[right]
        if shared:
            raise ValueError(
                f"同一患者跨越 {left}/{right} 集合：交集 {len(shared)} 人（不自动挪动记录）"
            )


def validate_database(database: pd.DataFrame) -> pd.DataFrame:
    """校验原始数据库表并返回整数化副本；异常时抛出 ValueError，不挪动记录。"""
    _require_database_columns(database)
    table = database.copy()

    table["ecg_id"] = _as_integral_series(table["ecg_id"], "ecg_id")
    duplicated = table.loc[table["ecg_id"].duplicated(), "ecg_id"].tolist()
    if duplicated:
        raise ValueError(f"ecg_id 不唯一：{sorted(set(duplicated))[:5]}")

    patient = table["patient_id"]
    if patient.isna().any():
        raise ValueError("patient_id 存在空值")
    if patient.dtype == object or pd.api.types.is_string_dtype(patient):
        text = patient.astype(str).str.strip()
        if ((text == "") | text.str.lower().eq("nan")).any():
            raise ValueError("patient_id 存在空值")

    table["strat_fold"] = _as_integral_series(table["strat_fold"], "strat_fold")
    bad_fold = sorted(set(table.loc[~table["strat_fold"].isin(range(1, 11)), "strat_fold"].tolist()))
    if bad_fold:
        raise ValueError(f"strat_fold 应为 1–10 的整数，实际出现：{bad_fold[:10]}")

    _check_patient_split_overlap(table)
    return table


def label_matrix(database: pd.DataFrame, statements: pd.DataFrame) -> np.ndarray:
    """逐行复用 parse_scp_codes 与 labels_from_codes 的规则，返回 [n, 5] 标签矩阵。"""
    rows = [
        labels_from_codes(parse_scp_codes(raw), statements)
        for raw in database["scp_codes"]
    ]
    if not rows:
        return np.zeros((0, len(CLASSES)), dtype=np.int64)
    return np.vstack(rows).astype(np.int64)


def build_labeled_table(
    database: pd.DataFrame, statements: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """校验原表并一次性映射全部五类标签，返回 (整数化的表, [n, 5] 标签矩阵)。"""
    table = validate_database(database)
    return table, label_matrix(table, statements)


def select_ids(
    table: pd.DataFrame,
    labels: np.ndarray,
    *,
    fold_min: int,
    fold_max: int,
    count: int,
) -> list[int]:
    """按数值型 ecg_id 升序，取 fold_min–fold_max 内至少一个阳性标签的前 count 条编号。"""
    keep = np.asarray(labels).sum(axis=1) > 0
    in_folds = table["strat_fold"].between(fold_min, fold_max).to_numpy()
    selected = table.loc[in_folds & keep].sort_values("ecg_id")["ecg_id"].head(count).tolist()
    if len(selected) < count:
        raise ValueError(
            f"fold {fold_min}–{fold_max} 中有效记录不足 {count} 条（只有 {len(selected)} 条）"
        )
    return [int(value) for value in selected]


def split_ids(table: pd.DataFrame, labels: np.ndarray) -> dict[str, list[int]]:
    """按官方 fold 返回有标签记录的编号（升序）：train=fold 1–8、val=9、test=10。"""
    keep = np.asarray(labels).sum(axis=1) > 0
    result: dict[str, list[int]] = {}
    for name, (fold_min, fold_max) in (
        ("train", (1, 8)),
        ("val", (9, 9)),
        ("test", (10, 10)),
    ):
        mask = table["strat_fold"].between(fold_min, fold_max).to_numpy() & keep
        result[name] = [
            int(value) for value in table.loc[mask].sort_values("ecg_id")["ecg_id"].tolist()
        ]
    return result


def build_summary(database: pd.DataFrame, statements: pd.DataFrame) -> dict:
    """只用两张 CSV 计算全库汇总；任一自检失败都抛出 ValueError。"""
    table, y_all = build_labeled_table(database, statements)
    keep = y_all.sum(axis=1) > 0
    kept = table.loc[keep]
    y = y_all[keep]

    before_records = int(len(table))
    before_patients = int(table["patient_id"].nunique())
    after_records = int(len(kept))
    after_patients = int(kept["patient_id"].nunique())
    excluded = int((~keep).sum())
    if after_records == 0:
        raise ValueError("有效记录为零，无法汇总")

    counts = y.sum(axis=0).astype(np.int64)
    cooccurrence = y.T @ y
    multi = int((y.sum(axis=1) >= 2).sum())

    splits = {}
    for name, mask in (
        ("train", kept["strat_fold"] <= 8),
        ("val", kept["strat_fold"] == 9),
        ("test", kept["strat_fold"] == 10),
    ):
        part = kept.loc[mask]
        splits[name] = {
            "records": int(len(part)),
            "patients": int(part["patient_id"].nunique()),
        }

    patients = _patients_by_split(kept)
    overlap = {
        f"{left}_{right}": int(len(patients[left] & patients[right]))
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }

    # 自检：计数守恒、集合加总、无患者跨集合、共现矩阵对称且对角线等于阳性数
    if before_records != after_records + excluded:
        raise ValueError("记录数不守恒：处理前 ≠ 处理后 + 排除")
    if sum(part["records"] for part in splits.values()) != after_records:
        raise ValueError("各集合记录数之和 ≠ 保留记录数")
    if sum(part["patients"] for part in splits.values()) != after_patients:
        raise ValueError("各集合患者数之和 ≠ 保留患者数")
    if any(overlap.values()):
        raise ValueError(f"患者集合交集不为零：{overlap}")
    if not np.array_equal(cooccurrence, cooccurrence.T):
        raise ValueError("共现矩阵不对称")
    if not np.array_equal(np.diag(cooccurrence), counts):
        raise ValueError("共现矩阵对角线 ≠ 各类阳性数")

    return {
        "labels": list(CLASSES),
        "before": {"records": before_records, "patients": before_patients},
        "after": {"records": after_records, "patients": after_patients},
        "excluded_no_label": excluded,
        "multi_label_records": multi,
        "positive_counts": [int(value) for value in counts.tolist()],
        "positive_rates": [float(count) / after_records for count in counts.tolist()],
        "cooccurrence": [[int(value) for value in row] for row in cooccurrence.tolist()],
        "splits": splits,
        "patient_overlap": overlap,
    }
