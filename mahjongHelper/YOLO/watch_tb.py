#!/usr/bin/env python3
"""Stream train.cpp TSV logs to TensorBoard."""

import argparse
import math
import os
import signal
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


TRAIN_TAGS = ("loss_tot", "loss_cls", "loss_box", "loss_ctr", "loss_angle")
EVAL_THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8)


class TsvTail:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.identity: tuple[int, int] | None = None

    def read(self) -> tuple[list[list[str]], bool]:
        """Read complete lines and report whether the file was replaced or truncated."""
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return [], False

        with stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            reset = self.identity is not None and (
                self.identity != identity or stat.st_size < self.offset
            )
            if reset:
                self.offset = 0
            self.identity = identity
            stream.seek(self.offset)
            chunk = stream.read()

        end = chunk.rfind(b"\n") + 1
        self.offset += end
        rows = []
        for line in chunk[:end].decode("utf-8-sig", errors="replace").splitlines():
            fields = line.split("\t")
            if line.strip() and fields[:2] != ["epoch", "step"]:
                rows.append(fields)
        return rows, reset


def log_training(writer: "SummaryWriter", fields: list[str]) -> None:
    if len(fields) < 6:
        raise ValueError("expected at least 6 training columns")
    step = int(fields[1])
    # A resumed run can append 7-column entries below an old 6-column header.
    losses = [float(value) for value in fields[2:7]]
    for tag, loss in zip(TRAIN_TAGS, losses):
        writer.add_scalar(f"train/{tag}", loss, step)


@dataclass(frozen=True)
class EvalRow:
    epoch: int
    step: int
    threshold: float
    box_threshold: float
    class_name: str
    recall: float
    fp_per_gt: float
    avg_iou: float

    @classmethod
    def parse(cls, fields: list[str]) -> "EvalRow":
        if len(fields) < 8:
            raise ValueError("expected 8 evaluation columns")
        threshold, box_threshold = map(float, fields[2:4])
        # The legacy headers say precision and err_rate; train.cpp writes TP/GT and FP/GT.
        recall, fp_per_gt, avg_iou = map(float, fields[5:8])
        if not all(map(math.isfinite, (threshold, box_threshold, recall, fp_per_gt, avg_iou))):
            raise ValueError("non-finite evaluation value")
        return cls(int(fields[0]), int(fields[1]), threshold, box_threshold,
                   fields[4], recall, fp_per_gt, avg_iou)


class EvalRuns:
    def __init__(self, expected_rows: int) -> None:
        self.expected_rows = expected_rows
        self.rows: list[EvalRow] = []
        self.classes_by_threshold: dict[float, set[str]] = defaultdict(set)
        self.run_key: tuple[int, int, float] | None = None

    def push(self, row: EvalRow) -> list[EvalRow]:
        run_key = (row.epoch, row.step, row.box_threshold)
        seen_classes = self.classes_by_threshold.get(row.threshold)
        if run_key != self.run_key or (seen_classes is not None and row.class_name in seen_classes):
            self.rows.clear()
            self.classes_by_threshold.clear()
            self.run_key = run_key
        self.rows.append(row)
        self.classes_by_threshold[row.threshold].add(row.class_name)

        # train.cpp writes every class at one threshold before moving to the next.
        if row.threshold != EVAL_THRESHOLDS[-1]:
            return []
        classes = self.classes_by_threshold.get(EVAL_THRESHOLDS[0])
        if (
            not classes
            or len(self.classes_by_threshold) != len(EVAL_THRESHOLDS)
            or any(self.classes_by_threshold.get(t) != classes for t in EVAL_THRESHOLDS)
        ):
            return []

        rows, self.rows = self.rows, []
        self.classes_by_threshold.clear()
        self.run_key = None
        if self.expected_rows and len(rows) != self.expected_rows:
            print(
                f"[watch_tb] eval step {row.step}: found {len(rows)} rows, "
                f"expected {self.expected_rows} (--eval-rows)",
                file=sys.stderr,
            )
            return []
        return rows


def log_evaluation(writer: "SummaryWriter", rows: list[EvalRow], per_class: bool) -> None:
    if not rows:
        return

    step = rows[0].step
    groups = defaultdict(list)
    for row in rows:
        groups[row.threshold].append(row)

    best: dict[str, float] = {}
    for threshold, group in sorted(groups.items()):
        recall_sum = precision_sum = f1_sum = iou_sum = 0.0
        classes_with_tp = 0
        tag_threshold = f"{threshold:g}"
        for row in group:
            recall, fp = row.recall, row.fp_per_gt
            precision = recall / (recall + fp) if recall + fp > 0 else 0.0
            f1 = 2 * recall / (1 + recall + fp) if recall > 0 else 0.0
            recall_sum += recall
            precision_sum += precision
            f1_sum += f1
            if recall > 0:
                iou_sum += row.avg_iou
                classes_with_tp += 1
            if per_class:
                prefix = f"eval_cls_t{tag_threshold}/{row.class_name}"
                writer.add_scalar(f"{prefix}_f1", f1, step)
                writer.add_scalar(f"{prefix}_iou", row.avg_iou, step)

        macro_f1 = f1_sum / len(group)
        mean_iou = iou_sum / classes_with_tp if classes_with_tp else 0.0
        metrics = {
            "macro_recall": recall_sum / len(group),
            "macro_precision": precision_sum / len(group),
            "macro_f1": macro_f1,
            "mean_tp_iou": mean_iou,
            "fitness": 0.7 * macro_f1 + 0.3 * mean_iou,
        }
        for tag, value in metrics.items():
            writer.add_scalar(f"eval_t{tag_threshold}/{tag}", value, step)
        if not best or metrics["fitness"] > best["fitness"]:
            best = {**metrics, "best_threshold": threshold}

    for tag, value in best.items():
        writer.add_scalar(f"eval_best/{tag}", value, step)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log-dir", type=Path, help="Directory containing the training TSV files")
    source.add_argument("--config", type=Path, help="Read [log].log_dir from the training TOML")
    parser.add_argument("--tb-dir", type=Path, help="Output directory (default: <log-dir>/tb)")
    parser.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")
    parser.add_argument("--eval-rows", type=int, default=0,
                        help="Require an exact row count per evaluation (default: infer from the logged classes)")
    parser.add_argument("--per-class", action="store_true", help="Also log each class's F1 and IoU")
    parser.add_argument("--once", action="store_true", help="Convert existing logs and exit")
    args = parser.parse_args()

    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    if args.eval_rows < 0:
        parser.error("--eval-rows must be nonnegative")

    log_dir = args.log_dir
    if args.config is not None:
        try:
            import tomllib

            with args.config.open("rb") as stream:
                log_dir = Path(tomllib.load(stream)["log"]["log_dir"])
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            parser.error(f"cannot read [log].log_dir from {args.config}: {exc}")

    if args.once and not any((log_dir / name).is_file() for name in ("train_log.tsv", "eval_log.tsv")):
        parser.error(f"no training or evaluation TSV found in {log_dir}")

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        parser.error(f"PyTorch and TensorBoard are required: {exc}")

    tb_dir = args.tb_dir or log_dir / "tb"
    train = TsvTail(log_dir / "train_log.tsv")
    evaluation = TsvTail(log_dir / "eval_log.tsv")
    runs = EvalRuns(args.eval_rows)
    stopped = Event()

    def stop(_signum, _frame):
        stopped.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    print(f"[watch_tb] {log_dir} -> {tb_dir}", flush=True)
    with SummaryWriter(str(tb_dir)) as writer:
        while not stopped.is_set():
            train_rows, _ = train.read()
            for fields in train_rows:
                try:
                    log_training(writer, fields)
                except ValueError as exc:
                    print(f"[watch_tb] {train.path}: {exc}", file=sys.stderr)

            eval_rows, reset = evaluation.read()
            if reset:
                runs = EvalRuns(args.eval_rows)
            for fields in eval_rows:
                try:
                    row = EvalRow.parse(fields)
                except ValueError as exc:
                    print(f"[watch_tb] {evaluation.path}: {exc}", file=sys.stderr)
                    continue
                log_evaluation(writer, runs.push(row), args.per_class)

            if args.once:
                break
            writer.flush()
            stopped.wait(args.interval)

    return 0


if __name__ == "__main__":
    sys.exit(main())
