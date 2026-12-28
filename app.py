"""Day02–Day05 B：只读本地接口、可选 CNN 推理、验证/测试汇总与静态网页服务。

用法：
    python app.py --data-root data --port 8000
    python app.py --data-root data --port 8000 --model-run smoke
    python app.py --data-root data --port 8000 --model-run full

默认只浏览数据库规则锁定出来的前两条有效训练记录；显式指定模型运行模式
后改用 fold 9 前两条有效验证记录。实验结果读取 artifacts/day04/ 下 C 的
汇总包，正式测试汇总读取 artifacts/day05/results/。静态文件只从 web/dist
目录提供。真实数据、逐条预测、权重、汇总和患者信息都不离开本机。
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
from urllib.parse import parse_qs, unquote, urlsplit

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
    select_ids,
    validate_database,
)
from src.inference import (  # noqa: E402
    InferenceError,
    InferenceInputError,
    InferenceService,
    MODEL_ID,
    MODEL_RUNS,
    ModelUnavailableError,
)
from src.results import MetricsDataError, MetricsService  # noqa: E402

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
    """编号格式合法，但不属于当前允许展示的两条真实记录。"""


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


def select_validation_sample_ids(
    data_root: str | Path,
    *,
    count: int = SAMPLE_LIMIT,
) -> list[int]:
    """按 Day03 规则锁定 fold 9 中按 ecg_id 升序的前两条有效验证记录。"""
    root = Path(data_root)
    database = validate_database(load_database(root))
    statements = load_statements(root)
    y = label_matrix(database, statements)
    try:
        return [
            int(value)
            for value in select_ids(
                database,
                y,
                fold_min=9,
                fold_max=9,
                count=count,
            )
        ]
    except ValueError as exc:
        raise SampleDataError("可用真实验证记录不足两条") from exc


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
                raise SampleDataError("可用真实样本不足两条")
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
        inference: InferenceService | None = None,
        *,
        metrics_service: MetricsService,
    ) -> None:
        self.service = service
        self.inference = inference
        self.metrics_service = metrics_service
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

    def _serve_model_info(self) -> None:
        inference = self.server.inference
        if inference is None:
            self._send_json(
                200,
                {
                    "mode": "browse",
                    "model": MODEL_ID,
                    "run": None,
                    "available": False,
                },
            )
            return
        self._send_json(200, inference.info())

    def _requested_metrics_split(self) -> str | None:
        query = parse_qs(
            urlsplit(self.path).query,
            keep_blank_values=True,
        )
        if not query:
            return "val"
        if set(query) != {"split"} or len(query["split"]) != 1:
            return None
        split = query["split"][0]
        return split if split in {"val", "test"} else None

    def _serve_metrics(self, split: str) -> None:
        try:
            payload = self.server.metrics_service.load(split)
        except MetricsDataError as exc:
            self._send_json(503, {"error": str(exc)})
        except Exception:
            self._send_json(500, {"error": "服务器内部错误"})
        else:
            self._send_json(200, payload)

    def _read_json_body(self) -> Any:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError from exc
        if length <= 0 or length > 16 * 1024:
            raise ValueError
        body = self.rfile.read(length)
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError from exc

    def _serve_predict(self) -> None:
        try:
            request_payload = self._read_json_body()
        except ValueError:
            self._send_json(400, {"error": "请求参数不正确"})
            return
        if (
            not isinstance(request_payload, dict)
            or set(request_payload) != {"ecg_id"}
            or type(request_payload["ecg_id"]) is not int
        ):
            self._send_json(400, {"error": "请求参数不正确"})
            return
        ecg_id = request_payload["ecg_id"]
        try:
            allowed = self.server.service.list_ids()
        except SampleDataError:
            self._send_json(503, {"error": "真实样本数据暂不可用"})
            return
        if ecg_id not in allowed:
            self._send_json(404, {"error": "样本不在允许列表中"})
            return
        inference = self.server.inference
        if inference is None:
            self._send_json(503, {"error": "未启用模型推理"})
            return
        try:
            response_payload = inference.predict_payload(ecg_id)
        except ModelUnavailableError:
            self._send_json(503, {"error": "模型不可用"})
        except InferenceInputError:
            self._send_json(503, {"error": "真实样本数据暂不可用"})
        except InferenceError:
            self._send_json(503, {"error": "模型推理暂不可用"})
        except Exception:
            self._send_json(500, {"error": "服务器内部错误"})
        else:
            self._send_json(200, response_payload)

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
        elif request_path == "/api/model":
            self._serve_model_info()
        elif request_path in {"/api/metrics", "/api/metrics/"}:
            split = self._requested_metrics_split()
            if split is None:
                self._send_json(400, {"error": "未知的数据集合"})
            else:
                self._serve_metrics(split)
        elif request_path.startswith("/api/"):
            self._send_json(404, {"error": "接口不存在"})
        else:
            self._serve_static(request_path)

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        request_path = unquote(urlsplit(self.path).path)
        if request_path != "/api/predict":
            self._send_json(404, {"error": "接口不存在"})
            return
        self._serve_predict()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep test and local verification output quiet.
        return


def create_server(
    data_root: str | Path = "data",
    port: int = 8000,
    *,
    web_dist: str | Path | None = None,
    service: SampleService | None = None,
    model_run: str | None = None,
    inference: InferenceService | None = None,
    metrics_dir: str | Path | None = None,
    test_metrics_dir: str | Path | None = None,
) -> AppHTTPServer:
    if inference is not None:
        if model_run is None:
            model_run = inference.run
        elif model_run != inference.run:
            raise ValueError("model_run 与推理服务不一致")
    if model_run is not None:
        if model_run not in MODEL_RUNS:
            raise ValueError(f"不支持的模型运行模式：{model_run}")
        if inference is None:
            inference = InferenceService.for_run(data_root, model_run)
    if service is None:
        selector = (
            select_validation_sample_ids
            if model_run is not None
            else select_locked_sample_ids
        )
        service = SampleService(data_root, id_selector=selector)
    if web_dist is None:
        web_dist = ROOT / "web" / "dist"
    if metrics_dir is None:
        metrics_dir = ROOT / "artifacts" / "day04"
    return AppHTTPServer(
        ("127.0.0.1", int(port)),
        service,
        web_dist,
        AppHandler,
        inference,
        metrics_service=MetricsService(
            metrics_dir,
            test_dir=test_metrics_dir,
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ECG Insight 本地真实样本服务")
    parser.add_argument("--data-root", default="data", help="PTB-XL CSV 与记录文件目录")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument(
        "--model-run",
        choices=tuple(MODEL_RUNS),
        default=None,
        help="选择试跑或完整 CNN 模型；省略时只浏览真实波形",
    )
    args = parser.parse_args(argv)

    server = create_server(args.data_root, args.port, model_run=args.model_run)
    host, port = server.server_address[:2]
    model_text = args.model_run if args.model_run else "浏览模式"
    print(
        f"ECG Insight 本地服务：http://{host}:{port}/（{model_text}）",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
