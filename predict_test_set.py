"""Day05 A：用已冻结的两套模型完成正式测试推理，导出两表一清单。

流程：核验冻结清单与 12 项文件哈希 → 严格加载 cnn / cnn_weighted →
只读取官方 fold 10 有效记录（2,158 条）的原始 100 Hz 波形 → 两套模型各自标准化一次并按批推理
（CPU、eval、禁梯度、batch 64，尾批保留，五个一次 sigmoid 分数）→ 推理后再次核验冻结文件 →
成套发布 artifacts/day05/inference/{cnn.csv, cnn_weighted.csv, inference.json}。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

import src.frozen_inference as frozen
from train import VAL_COLUMNS

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")


def run(
    data_root: Path,
    artifacts_root: Path,
    *,
    batch_size: int = frozen.DEFAULT_BATCH_SIZE,
    threads: int = frozen.DEFAULT_THREADS,
    overwrite: bool = False,
) -> int:
    started = time.perf_counter()
    artifacts_root = Path(artifacts_root)
    output_dir = artifacts_root / "day05" / "inference"

    print("步骤 1/5：核验冻结清单（artifacts/day04/manifest.json 与 12 项文件哈希）")
    freeze = frozen.verify_freeze_manifest(artifacts_root)
    manifest = freeze["manifest"]
    print(
        f"冻结清单通过：manifest SHA256={freeze['manifest_sha256']}，"
        f"文件 {freeze['verified_files']}/12"
    )

    print("步骤 2/5：严格加载两套冻结模型（配置/标签/导联/标准化/权重）")
    loaded: dict[str, dict] = {}
    for model_name in frozen.MODEL_NAMES:
        loaded[model_name] = frozen.load_frozen_model(
            artifacts_root, model_name, manifest=manifest
        )
        print(f"  {model_name}: best.pt SHA256={loaded[model_name]['model_sha256']}")

    print("步骤 3/5：读取官方 fold 10 有效记录（2,158 条）的原始波形（不加载训练/验证波形）")
    records = frozen.load_test_records(data_root, progress_every=500)
    ids, x, y, data_leads = records["ids"], records["x"], records["y"], records["leads"]
    print(f"  测试记录：{len(ids)} 条；波形 shape={x.shape}，dtype={x.dtype}")
    print(f"  导联（{len(data_leads)}）：{', '.join(data_leads)}")
    print(f"  标签 shape={y.shape}；各类阳性数={y.sum(axis=0).tolist()}")
    for model_name in frozen.MODEL_NAMES:
        if loaded[model_name]["leads"] != data_leads:
            raise ValueError(f"{model_name} 的导联顺序与测试数据不一致")

    print(
        f"步骤 4/5：两套模型各自标准化一次并按批推理（CPU、eval、禁梯度、batch {batch_size}、threads {threads}）"
    )
    scores: dict[str, object] = {}
    for model_name in frozen.MODEL_NAMES:
        model_started = time.perf_counter()
        scores[model_name] = frozen.predict_scores_for_model(
            loaded[model_name], x, batch_size=batch_size, threads=threads
        )
        print(
            f"  {model_name}: scores shape={scores[model_name].shape}，"
            f"耗时 {time.perf_counter() - model_started:.1f} 秒"
        )
    frozen.validate_inference_inputs(ids, y, scores)

    print("步骤 5/5：推理后再次核验冻结文件，再成套发布两份预测表与来源清单")
    frozen.verify_freeze_manifest(artifacts_root)
    output_manifest = frozen.publish_inference_outputs(
        output_dir,
        ids,
        y,
        scores,
        freeze_sha256=freeze["manifest_sha256"],
        model_sha256={name: loaded[name]["model_sha256"] for name in frozen.MODEL_NAMES},
        overwrite=overwrite,
    )
    elapsed = time.perf_counter() - started

    print(
        f"已写出 {output_dir / 'cnn.csv'}、{output_dir / 'cnn_weighted.csv'}、"
        f"{output_dir / 'inference.json'}"
    )
    print(f"数据行数={len(ids)}，列数={len(VAL_COLUMNS)}；sample_count={output_manifest['sample_count']}")
    print(f"cnn.csv SHA256={output_manifest['sha256']['cnn.csv']}")
    print(f"cnn_weighted.csv SHA256={output_manifest['sha256']['cnn_weighted.csv']}")
    print(
        f"推理总耗时 {elapsed:.1f} 秒；Python {sys.version.split()[0]}，torch {torch.__version__}，"
        f"设备 cpu，threads {threads}，batch {batch_size}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Day05 A：冻结模型正式测试推理（输出 artifacts/day05/inference/ 两表一清单）"
    )
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="数据目录（默认 data）")
    parser.add_argument(
        "--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT), help="产物根目录（默认 artifacts）"
    )
    parser.add_argument("--batch-size", type=int, default=frozen.DEFAULT_BATCH_SIZE, help="批大小（默认 64）")
    parser.add_argument("--threads", type=int, default=frozen.DEFAULT_THREADS, help="CPU 线程数（默认 8）")
    parser.add_argument(
        "--overwrite", action="store_true", help="明确允许覆盖已存在的推理输出（默认拒绝）"
    )
    args = parser.parse_args(argv)

    try:
        return run(
            Path(args.data_root),
            Path(args.artifacts_root),
            batch_size=args.batch_size,
            threads=args.threads,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, KeyError, ValueError, FileExistsError, RuntimeError) as exc:
        print(f"失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
