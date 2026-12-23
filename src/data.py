"""PTB-XL 数据读取与标签映射（Day01 A 第一轮）。

只做一件事：给定 ecg_id，从官方 100 Hz 记录读出 12 条物理单位波形，
并把 scp_codes 映射成 NORM / MI / STTC / CD / HYP 五个 0/1 标签。

- 波形：文件头原始导联顺序，形状 [12, 1000]，float32，单位 mV，时间优先布局已转置。
- 标签：scp_codes 中出现在 scp_statements 里、diagnostic=1 的代码，按
  diagnostic_class 取并集；代码值（likelihood）为 0 也算存在；全零向量不转 NORM。
- 安全解析 scp_codes，不使用 eval。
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

    filename = str(row["filename_lr"])
    base = root / filename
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
    return signal, leads, y
