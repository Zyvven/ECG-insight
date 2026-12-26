"""Day03 A：核对并补齐训练/验证所需的 PTB-XL 100 Hz 波形。

默认只检查并列出缺失（不联网）；加 --download 才按官方文件目录按 filename_lr 补取。
- 先用官方目录 https://physionet.org/files/ptb-xl/1.0.3/ 探测一次 302 指向的官方镜像根地址
  （physionet-open S3），逐文件按相对路径下载；探测失败则直接用官方目录。
- 限制并发（默认 16）、连接/读取超时与有限重试（requests 来自 WFDB 依赖，不新增包），
  支持中断后只补缺项；临时文件先写 .part，整对校验 12 导联/100 Hz/1000 点/mV/16 位后改名。
- 每 10 秒打印成功、失败、剩余文件数与最近一次成功时间；连续 60 秒无进展时打印提醒。
- 清单（含缺失列表）写到 artifacts/data/，仅本地保存，不进入仓库。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.data import build_labeled_table, load_database, load_statements, split_ids

OFFICIAL_BASE = "https://physionet.org/files/ptb-xl/1.0.3/"
DATA_VERSION = "PTB-XL v1.0.3（records100 / 100 Hz / mV）"
EXPECTED_FS = 100
EXPECTED_LEADS = 12
EXPECTED_SAMPLES = 1000
EXPECTED_DAT_BYTES = EXPECTED_LEADS * EXPECTED_SAMPLES * 2  # 16 位采样

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_MANIFEST = Path("artifacts") / "data" / "day03_manifest.json"

FULL_TRAIN_COUNT = 17084
FULL_VAL_COUNT = 2146

_SESSION_LOCAL = threading.local()
_USER_AGENT = "ECG-insight fetch_data (course project)"


def _thread_session():
    """每个线程复用一个 Session（连接复用）；已安装的 requests 来自 WFDB 依赖。"""
    session = getattr(_SESSION_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": _USER_AGENT})
        retry = Retry(connect=1, read=1, status=1, backoff_factor=0.2)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        _SESSION_LOCAL.session = session
    return session


def resolve_download_base(timeout: float = 20.0) -> str:
    """用官方目录对一条已知路径做一次重定向探测，返回官方 302 指向的镜像根地址。

    官方 https://physionet.org/files/ptb-xl/1.0.3/ 对每个文件返回 302，
    指向官方开放数据桶；沿用这个地址可省去每文件一次的二次握手。
    探测失败时退回官方地址本身。
    """
    probe = "records100/00000/00001_lr.hea"
    try:
        response = requests.get(
            OFFICIAL_BASE + probe,
            allow_redirects=False,
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT},
        )
        location = response.headers.get("Location", "")
        if location.endswith(probe):
            base = location[: -len(probe)]
            if base.startswith("https://"):
                return base
    except requests.RequestException:
        pass
    return OFFICIAL_BASE


def validate_downloaded_files(hea_path: Path, dat_path: Path) -> None:
    """校验一对 .hea/.dat：12 导联、100 Hz、1000 点、mV、16 位、文件字节数正确。"""
    hea_path = Path(hea_path)
    dat_path = Path(dat_path)
    lines = [
        line.strip()
        for line in hea_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if len(lines) != 1 + EXPECTED_LEADS:
        raise ValueError(f"头文件应有 13 行（1 行首部 + 12 导联），实际 {len(lines)} 行")
    head = lines[0].split()
    try:
        n_sig, fs, n_samples = int(head[1]), int(head[2]), int(head[3])
    except (IndexError, ValueError) as exc:
        raise ValueError("头文件首行缺少 导联数/采样率/点数") from exc
    if (n_sig, fs, n_samples) != (EXPECTED_LEADS, EXPECTED_FS, EXPECTED_SAMPLES):
        raise ValueError(
            f"记录应为 {EXPECTED_LEADS} 导联、{EXPECTED_FS} Hz、{EXPECTED_SAMPLES} 点，"
            f"实际 {n_sig} 导联、{fs} Hz、{n_samples} 点"
        )
    for signal_line in lines[1:]:
        tokens = signal_line.split()
        if len(tokens) < 2 or tokens[1] != "16":
            raise ValueError("导联行采样格式应为 16 位")
        if "/mV" not in signal_line:
            raise ValueError("导联单位应为 mV")
    size = dat_path.stat().st_size
    if size != EXPECTED_DAT_BYTES:
        raise ValueError(f"数据文件应为 {EXPECTED_DAT_BYTES} 字节，实际 {size} 字节")


def _download_file(url: str, dst: Path, *, timeout: float, retries: int) -> None:
    """下载单个文件到临时路径；有限重试，失败清理临时文件并抛出 RuntimeError。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    last_error: Exception | None = None
    session = _thread_session()
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, stream=True, timeout=timeout)
            try:
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}")
                with open(part, "wb") as fh:
                    for chunk in response.iter_content(1024 * 128):
                        if chunk:
                            fh.write(chunk)
            finally:
                response.close()
            if part.stat().st_size <= 0:
                raise ValueError("下载得到空文件")
            os.replace(part, dst)
            return
        except Exception as exc:  # noqa: BLE001 - 记录失败并重试
            last_error = exc
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            if attempt < retries:
                time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"下载失败（重试 {retries} 次）：{url}：{last_error}") from last_error


def _download_record(
    data_root: Path,
    base_rel: str,
    *,
    download_base: str,
    timeout: float,
    retries: int,
) -> dict:
    """补齐一条记录的缺失文件：先写 .part，整对校验通过后再改名。"""
    hea_rel, dat_rel = f"{base_rel}.hea", f"{base_rel}.dat"
    targets: dict[str, Path] = {}
    failed: list[str] = []
    try:
        for rel in (hea_rel, dat_rel):
            dst = data_root / rel
            if dst.is_file():
                continue
            part = dst.with_suffix(dst.suffix + ".part")
            try:
                _download_file(download_base + rel, part, timeout=timeout, retries=retries)
            except Exception as exc:  # noqa: BLE001 - 记入失败清单，其他记录继续
                if part.exists():
                    try:
                        part.unlink()
                    except OSError:
                        pass
                failed.append(rel)
                return {"ok": False, "failed": failed, "error": str(exc)}
            targets[rel] = part
        hea_for_check = targets.get(hea_rel, data_root / hea_rel)
        dat_for_check = targets.get(dat_rel, data_root / dat_rel)
        validate_downloaded_files(hea_for_check, dat_for_check)
        for rel, part in targets.items():
            os.replace(part, data_root / rel)
        return {"ok": True, "failed": [], "error": ""}
    except Exception as exc:  # noqa: BLE001 - 校验失败也记入失败清单
        for part in targets.values():
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
        failed.append(base_rel)
        return {"ok": False, "failed": failed, "error": str(exc)}


def build_plan(data_root: Path, table, ids: dict[str, list[int]]) -> dict:
    """按两张表的映射结果列出每条记录的文件状态（只读本地，不联网）。"""
    lookup = table.set_index("ecg_id")
    splits: dict[str, dict] = {}
    missing: list[dict] = []
    missing_files: list[str] = []
    total_ready = 0
    total_missing = 0
    for name in ("train", "val"):
        split_ids_list = ids[name]
        ready = 0
        split_missing = 0
        for ecg_id in split_ids_list:
            row = lookup.loc[int(ecg_id)]
            base_rel = str(row["filename_lr"]).replace("\\", "/")
            files = [f"{base_rel}.hea", f"{base_rel}.dat"]
            absent = [rel for rel in files if not (data_root / rel).is_file()]
            if absent:
                split_missing += 1
                missing.append({"ecg_id": int(ecg_id), "filename_lr": base_rel, "missing_files": absent})
                missing_files.extend(absent)
            else:
                ready += 1
        splits[name] = {
            "records": len(split_ids_list),
            "ready": ready,
            "missing": split_missing,
        }
        total_ready += ready
        total_missing += split_missing
    return {
        "data_version": DATA_VERSION,
        "source": OFFICIAL_BASE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "splits": splits,
        "total_records": total_ready + total_missing,
        "ready_records": total_ready,
        "missing_records": total_missing,
        "missing_files": len(missing_files),
        "missing": missing,
    }


def write_manifest(path: Path, manifest: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_required_ids(data_root: Path) -> tuple[dict, dict[str, list[int]], dict]:
    """读两张 CSV，校验划分与患者交集，返回 (表, 编号, 原始选中信息)。"""
    database = load_database(data_root)
    statements = load_statements(data_root)
    table, labels = build_labeled_table(database, statements)
    ids = split_ids(table, labels)
    train_ids, val_ids = ids["train"], ids["val"]
    if len(train_ids) != FULL_TRAIN_COUNT or len(val_ids) != FULL_VAL_COUNT:
        raise ValueError(
            f"训练/验证有效记录数应为 {FULL_TRAIN_COUNT}/{FULL_VAL_COUNT}，"
            f"实际 {len(train_ids)}/{len(val_ids)}（请核对数据版本）"
        )
    lookup = table.set_index("ecg_id")
    train_patients = {lookup.loc[int(i), "patient_id"] for i in train_ids}
    val_patients = {lookup.loc[int(i), "patient_id"] for i in val_ids}
    if train_patients & val_patients:
        raise ValueError("训练集与验证集存在同一患者，不能继续")
    return table, ids


def run_check(data_root: Path, manifest_path: Path) -> dict:
    table, ids = load_required_ids(data_root)
    manifest = build_plan(data_root, table, ids)
    write_manifest(manifest_path, manifest)
    print(f"训练：需要 {manifest['splits']['train']['records']} 条，"
          f"就绪 {manifest['splits']['train']['ready']}，缺失 {manifest['splits']['train']['missing']}")
    print(f"验证：需要 {manifest['splits']['val']['records']} 条，"
          f"就绪 {manifest['splits']['val']['ready']}，缺失 {manifest['splits']['val']['missing']}")
    print(f"合计：{manifest['total_records']} 条记录，{manifest['ready_records']} 条就绪，"
          f"{manifest['missing_records']} 条缺失（共 {manifest['missing_files']} 个文件）")
    print(f"缺失清单：{manifest_path}（仅本地，不进入仓库）")
    return manifest


def run_download(
    data_root: Path,
    manifest_path: Path,
    *,
    workers: int = 16,
    timeout: float = 20.0,
    retries: int = 3,
    progress_interval: float = 10.0,
    stall_seconds: float = 60.0,
) -> int:
    if workers < 1:
        raise ValueError("workers 至少为 1")
    if timeout <= 0:
        raise ValueError("timeout 必须为正")
    if retries < 1:
        raise ValueError("retries 至少为 1")

    table, ids = load_required_ids(data_root)
    manifest = build_plan(data_root, table, ids)
    pending = [(item["ecg_id"], item["filename_lr"]) for item in manifest["missing"]]
    if not pending:
        write_manifest(manifest_path, manifest)
        print("没有缺失文件，无需下载")
        return 0

    download_base = resolve_download_base(timeout)
    print(f"开始补取 {len(pending)} 条记录（最多 {workers} 路并发，超时 {timeout:g} 秒，"
          f"重试 {retries} 次）；官方目录 {OFFICIAL_BASE}，实际下载根 {download_base}", flush=True)
    started = time.monotonic()
    last_success = time.monotonic()
    done = 0
    ok = 0
    failed_records: list[dict] = []
    last_report = started
    total = len(pending)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _download_record,
                data_root,
                base,
                download_base=download_base,
                timeout=timeout,
                retries=retries,
            ): (ecg_id, base)
            for ecg_id, base in pending
        }
        remaining = set(futures)
        while remaining:
            finished, remaining = wait(remaining, timeout=progress_interval)
            now = time.monotonic()
            for future in finished:
                ecg_id, base = futures[future]
                result = future.result()
                done += 1
                if result["ok"]:
                    ok += 1
                    last_success = now
                else:
                    failed_records.append(
                        {"ecg_id": ecg_id, "filename_lr": base, "error": result["error"]}
                    )
            if finished or now - last_report >= progress_interval:
                last_report = now
                no_progress = now - last_success
                print(
                    f"[{time.strftime('%H:%M:%S')}] 完成 {done}/{total}，成功 {ok}，"
                    f"失败 {len(failed_records)}，剩余记录 {total - done}，"
                    f"最近成功 {datetime.fromtimestamp(time.time() - no_progress).strftime('%H:%M:%S')}，"
                    f"无进展 {no_progress:.0f}s，已用 {now - started:.0f}s",
                    flush=True,
                )
                if no_progress >= stall_seconds:
                    print(
                        f"!! 已连续 {no_progress:.0f} 秒没有可确认的进展，请检查网络或官方来源；"
                        "已完成文件已保留，可中断后只补缺项。",
                        flush=True,
                    )

    manifest = build_plan(data_root, table, ids)
    manifest["last_download"] = {
        "attempted_records": total,
        "succeeded_records": ok,
        "failed_records": failed_records[:200],
        "failed_record_count": len(failed_records),
        "seconds": round(time.monotonic() - started, 1),
    }
    write_manifest(manifest_path, manifest)
    print(f"结束：成功补齐 {ok}/{total} 条记录，仍缺 {manifest['missing_records']} 条记录"
          f"（{manifest['missing_files']} 个文件），耗时 {time.monotonic() - started:.0f} 秒", flush=True)
    if failed_records:
        print("失败样例：" + json.dumps(failed_records[:5], ensure_ascii=False), flush=True)
    return 0 if manifest["missing_records"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Day03 A：核对并补齐 PTB-XL 100 Hz 训练/验证波形（默认只列缺失，不联网）"
    )
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="数据目录（默认 data）")
    parser.add_argument(
        "--manifest", default=str(DEFAULT_MANIFEST), help="清单路径（默认 artifacts/data/day03_manifest.json）"
    )
    parser.add_argument(
        "--download", action="store_true", help="显式联网补取缺失文件；不加则只检查并列出"
    )
    parser.add_argument("--workers", type=int, default=16, help="并发数（默认 16）")
    parser.add_argument("--timeout", type=float, default=20.0, help="连接/读取超时秒数（默认 20）")
    parser.add_argument("--retries", type=int, default=3, help="单个文件重试次数（默认 3）")
    args = parser.parse_args(argv)

    try:
        if args.download:
            return run_download(
                Path(args.data_root),
                Path(args.manifest),
                workers=args.workers,
                timeout=args.timeout,
                retries=args.retries,
            )
        run_check(Path(args.data_root), Path(args.manifest))
        return 0
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
