"""Day02 B：只读本地接口与静态网页服务。

用法：
    python app.py --data-root data --port 8000

接口只允许读取数据库规则锁定出来的前两条有效训练记录；静态文件只从
web/dist 目录提供。真实数据、逐条预测和患者信息都不离开本机。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import unquote, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    CLASSES,
    EXPECTED_FS,
    EXPECTED_LEADS,
    EXPECTED_SAMPLES,
    EXPECTED_UNIT,
    label_matrix,
    load_database,
    load_sample,
    load_statements,
    validate_database,
)

API_SOURCE = "ptbxl"
SAMPLE_LIMIT = 2
TRAINING_LIMIT = 32

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}


class SampleDataError(RuntimeError):
    """数据缺失、不可读或形状不合法；对外只返回简短错误。"""


class SampleNotFoundError(KeyError):
    """编号格式合法，但不属于允许展示的两条训练记录。"""


def select_locked_sample_ids(
    data_root: str | Path,
    *,
    count: int = SAMPLE_LIMIT,
) -> list[int]:
    """按 Day02 规则锁定 B 的两条真实训练记录。

    先检查原表的患者划分和标签映射，再排除五列全零记录，按数值型
    ecg_id 升序取 fold 1–8 的前 32 条，最后取其中前两条给 B 展示。
    """
    root = Path(data_root)
    database = validate_database(load_database(root))
    statements = load_statements(root)
    y = label_matrix(database, statements)
    eligible = y.sum(axis=1) > 0
    training = (
        database.loc[(database["strat_fold"] <= 8) & eligible]
        .sort_values("ecg_id")
        .head(TRAINING_LIMIT)
    )
    selected = training.head(count)
    ids = sorted({int(value) for value in selected["ecg_id"].tolist()})
    if len(ids) < count:
        raise SampleDataError("可用真实训练记录不足两条")
    return ids


def build_sample_payload(
    ecg_id: int,
    signal: Any,
    leads: Any,
    y: Any,
) -> dict[str, Any]:
    """校验 load_sample 的结果并转换为接口 JSON 对象。"""
    try:
        array = np.asarray(signal, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SampleDataError("样本波形不是数值数组") from exc
    if array.shape != (EXPECTED_LEADS, EXPECTED_SAMPLES):
        raise SampleDataError("样本波形形状不正确")
    if not np.isfinite(array).all():
        raise SampleDataError("样本波形包含非有限值")

    try:
        lead_values = list(leads)
    except TypeError as exc:
        raise SampleDataError("导联列表格式不正确") from exc
    if len(lead_values) != EXPECTED_LEADS or any(
        not isinstance(name, str) or not name.strip() for name in lead_values
    ):
        raise SampleDataError("导联数量或名称不正确")

    try:
        labels = np.asarray(y)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SampleDataError("标签格式不正确") from exc
    if (
        labels.shape != (len(CLASSES),)
        or labels.dtype.kind not in "biuf"
        or not np.isfinite(labels).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise SampleDataError("标签应为五位 0/1")
    y_values = labels.astype(int).tolist()

    return {
        "source": API_SOURCE,
        "ecg_id": int(ecg_id),
        "fs": EXPECTED_FS,
        "unit": EXPECTED_UNIT,
        "leads": lead_values,
        "signal": array.tolist(),
        "labels": list(CLASSES),
        "y": y_values,
    }


class SampleService:
    """把按规则选编号和调用 load_sample 组织成可注入、可缓存的只读服务。"""

    def __init__(
        self,
        data_root: str | Path,
        *,
        sample_loader: Callable[..., tuple[Any, Any, Any]] = load_sample,
        id_selector: Callable[..., list[int]] = select_locked_sample_ids,
    ) -> None:
        self.data_root = Path(data_root)
        self._sample_loader = sample_loader
        self._id_selector = id_selector
        self._ids: list[int] | None = None
        self._samples: dict[int, dict[str, Any]] = {}

    def list_ids(self) -> list[int]:
        if self._ids is None:
            try:
                raw_ids = self._id_selector(self.data_root)
                ids = sorted({int(value) for value in raw_ids})
            except Exception as exc:
                raise SampleDataError("真实样本列表暂不可用") from exc
            if len(ids) < SAMPLE_LIMIT:
                raise SampleDataError("可用真实训练记录不足两条")
            self._ids = ids[:SAMPLE_LIMIT]
        return list(self._ids)

    def get_sample(self, ecg_id: int) -> dict[str, Any]:
        allowed = self.list_ids()
        if ecg_id not in allowed:
            raise SampleNotFoundError(ecg_id)
        if ecg_id in self._samples:
            return self._samples[ecg_id]
        try:
            signal, leads, y = self._sample_loader(ecg_id, data_root=self.data_root)
        except Exception as exc:
            raise SampleDataError("真实样本数据暂不可用") from exc
        payload = build_sample_payload(ecg_id, signal, leads, y)
        self._samples[ecg_id] = payload
        return payload


class AppHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: SampleService,
        web_dist: str | Path,
        handler: type[BaseHTTPRequestHandler],
    ) -> None:
        self.service = service
        self.web_dist = Path(web_dist).resolve()
        super().__init__(server_address, handler)


class AppHandler(BaseHTTPRequestHandler):
    server: AppHTTPServer

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        try:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            status = 503
            body = b'{"error":"response unavailable"}'
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_text(self, status: int, text: str) -> None:
        self._send_bytes(status, text.encode("utf-8"), "text/plain; charset=utf-8")

    def _serve_sample_list(self) -> None:
        try:
            ids = self.server.service.list_ids()
        except SampleDataError:
            self._send_json(503, {"error": "真实样本数据暂不可用"})
            return
        self._send_json(200, {"source": API_SOURCE, "ids": ids})

    def _serve_sample_detail(self, identifier: str) -> None:
        if not re.fullmatch(r"[0-9]+", identifier):
            self._send_json(400, {"error": "无效的样本编号"})
            return
        try:
            ecg_id = int(identifier)
        except ValueError:
            self._send_json(400, {"error": "无效的样本编号"})
            return
        try:
            payload = self.server.service.get_sample(ecg_id)
        except SampleNotFoundError:
            self._send_json(404, {"error": "样本不在允许列表中"})
        except SampleDataError:
            self._send_json(503, {"error": "真实样本数据暂不可用"})
        else:
            self._send_json(200, payload)

    def _serve_static(self, request_path: str) -> None:
        try:
            relative = request_path.lstrip("/") or "index.html"
            if "\x00" in relative:
                raise ValueError
            candidate = (self.server.web_dist / relative).resolve()
            if not candidate.is_relative_to(self.server.web_dist) or not candidate.is_file():
                raise FileNotFoundError
            body = candidate.read_bytes()
        except (OSError, ValueError):
            self._send_text(404, "Not Found")
            return

        suffix = candidate.suffix.lower()
        content_type = (
            CONTENT_TYPES.get(suffix)
            or mimetypes.guess_type(candidate.name)[0]
            or "application/octet-stream"
        )
        if suffix in {".html", ".js", ".mjs", ".css", ".json"} and "charset" not in content_type:
            content_type = f"{content_type}; charset=utf-8"
        self._send_bytes(200, body, content_type)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        request_path = unquote(urlsplit(self.path).path)
        if request_path in {"/api/samples", "/api/samples/"}:
            self._serve_sample_list()
        elif request_path.startswith("/api/samples/"):
            self._serve_sample_detail(request_path[len("/api/samples/") :])
        elif request_path.startswith("/api/"):
            self._send_json(404, {"error": "接口不存在"})
        else:
            self._serve_static(request_path)

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self.do_GET()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep test and local verification output quiet.
        return


def create_server(
    data_root: str | Path = "data",
    port: int = 8000,
    *,
    web_dist: str | Path | None = None,
    service: SampleService | None = None,
) -> AppHTTPServer:
    if service is None:
        service = SampleService(data_root)
    if web_dist is None:
        web_dist = ROOT / "web" / "dist"
    return AppHTTPServer(("127.0.0.1", int(port)), service, web_dist, AppHandler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ECG Insight 本地真实样本服务")
    parser.add_argument("--data-root", default="data", help="PTB-XL CSV 与记录文件目录")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args(argv)

    server = create_server(args.data_root, args.port)
    host, port = server.server_address[:2]
    print(f"ECG Insight 本地服务：http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
