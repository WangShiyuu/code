"""V5 入口一。只求解并存档逐轮决策，不启动神经网络训练。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile

import numpy as np

if __package__:
    from . import experiment, optimization
    from .baseline import strategies
    from .config import (SPLIT_POINTS, STRATEGIES, json_value, load_config, save_json,
                         uav_parameter, validate_config)
else:
    import experiment
    import optimization
    from baseline import strategies
    from config import (SPLIT_POINTS, STRATEGIES, json_value, load_config, save_json,
                        uav_parameter, validate_config)


def dynamic(epoch, count, current, gain, gain_history, remaining, reference, profile, config):
    """Dynamic 两层决策。窗口排序负责选切点，当前信道下的资源求解决定能否执行。"""
    last = config["training"]["epochs"]
    period = config["training"]["aggregation_period"]
    selection = None
    # 首轮确定本周期切点。中间聚合轮仍按旧切点训练，但必须先知道要下发的前缀。
    if epoch == 1 or (epoch % period == 0 and epoch < last):
        selection, reference = optimization.select_epoch_splits(
            epoch, count, current, gain_history, gain, remaining, reference, profile, config)
        if not selection["ok"]:
            return current, None, None, [], selection
    active, problem, solved, attempts = optimization.solve_epoch_candidates(
        epoch, count, current, gain, remaining, reference, profile, config, selection)
    return active, problem, solved, attempts, selection


def solve_plan(config, data, profile, directory, *, quiet=False):
    """所有策略共用同一物理时钟、样本计划和电量账本。失败时保留成功轮次。"""
    strategy = config["optimization"]["strategy"]
    epochs = config["training"]["epochs"]
    current = np.full(config["num_uavs"], config["optimization"]["fixed_split"], dtype=int)
    remaining = uav_parameter(config, "energy_cap_j").copy()
    reference = optimization.reference_resources(config)
    # 随机基线用单独的随机流。额外尝试不会改变样本划分和训练批次顺序。
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 4]))
    now, gain_history, history = data["start_s"], [], []
    for epoch in range(1, epochs + 1):
        snapshot = experiment.epoch_snapshot(data, epoch, config)
        channel = optimization.channel_at(now, config)
        gain = channel["gain"]
        state = (epoch, snapshot["count_per_uav"], current, gain, gain_history, remaining,
                 reference, profile, config)
        start = perf_counter()
        if strategy == "dynamic":
            decision = dynamic(*state)
        else:
            decision = strategies.choose_epoch(strategy, *state, rng)
        decision_wall = perf_counter() - start
        active, problem, solved, attempts, selection = decision
        if solved is None:
            reason = (selection or {}).get("status") if selection and not selection.get("ok") else None
            return history, {"epoch": epoch, "reason": reason or "no_current_feasible_candidate",
                             "decision_wall_s": decision_wall, "selection": selection, "attempts": attempts}

        # 对真实链路和剩余电量作最终核验。仅将当前实际决策写入状态。
        audit = optimization.audit_resources(problem, solved["resources"], profile, config)
        if not audit["ok"]:
            return history, {"epoch": epoch, "reason": "resource_audit_failed", "audit": audit}
        metrics = solved["metrics"]
        end = now + metrics["duration_s"]
        after = remaining - metrics["uav_energy_j"]
        row = {
            "epoch": epoch, "start_s": now, "end_s": end, **snapshot,
            "split": active, "next_split": problem["next_split"], "aggregate": problem["aggregate"],
            "channel": channel, "resources": solved["resources"], "metrics": metrics,
            "remaining_before_j": remaining, "remaining_after_j": after,
            "solver_status": solved["status"], "solver_wall_s": solved["wall_s"],
            "decision_wall_s": decision_wall, "training_wall_s": 0.0, "validation_wall_s": 0.0,
            "train": None, "validation": None, "audit": audit,
            "selection": selection, "attempts": attempts,
        }
        experiment.append_decision(directory, row)
        history.append(row)
        # 只按模型时延推进，完成轮次的信道才可加入历史窗口。
        now, remaining, reference = end, after, solved["resources"]
        gain_history.append(gain)
        current = problem["next_split"] if problem["next_split"] is not None else active
        if not quiet:
            print(f"{epoch:3}/{epochs}  D={snapshot['count_per_uav']}  split={active.tolist()}  "
                  f"T={metrics['duration_s']:.3f}s  E={metrics['total_energy_j']:.3f}J  "
                  f"decision={decision_wall:.3f}s  {solved['status']}", file=sys.stderr, flush=True)
    return history, None


def run_solve(config, *, title=None, quiet=False):
    """完成一次求解。返回的 output_dir 可直接传给 train.py --solve-dir。"""
    config = validate_config(config)
    start = perf_counter()
    with experiment.experiment_output(config, "solve", title=title) as (directory, metadata):
        if not quiet:
            print(f"求解目录 {directory}", file=sys.stderr, flush=True)
        data = experiment.prepare_data(config)
        profile = experiment.split_profile(config)
        checkpoint = config["training"]["checkpoint"]
        # 求解只需要硬件画像。若本机有权重，保存摘要以供另一台训练机核验。
        initialization = {
            "checkpoint": checkpoint, "seed": config["seed"], "model_loaded": False,
            "checkpoint_sha256": (experiment.file_sha256(Path(checkpoint))
                                  if checkpoint and Path(checkpoint).is_file() else None),
        }
        save_json(directory / "initialization.json", initialization)
        save_json(directory / "data_manifest.json", data)
        save_json(directory / "split_profiles.json", profile)
        history, failure = solve_plan(config, data, profile, directory, quiet=quiet)
        summary = experiment.build_summary(config, data, profile, history, metadata["code_version"], failure)
        if summary["completed"]:
            # 与训练入口共用校验程序。JSON 反序列化后再校验，避免只验证内存中的对象。
            with (directory / "decisions.jsonl").open(encoding="utf-8") as stream:
                experiment.validate_plan_rows(config, data, [json.loads(line) for line in stream], summary)
        summary.update(initialization=initialization, wall_s=perf_counter() - start)
        experiment.save_history_csv(directory, history)
        save_json(directory / "summary.json", summary)
        metadata.update(status=summary["status"], epochs_completed=len(history),
                        epochs_planned=summary["epochs_planned"], failure=failure)
    return {"output_dir": str(directory), "summary": summary}


def parse_args():
    parser = argparse.ArgumentParser(description="独立求解四机分割联邦学习计划，默认 Dynamic")
    parser.add_argument("--config", type=Path, help="可选的 V5 JSON 局部覆盖")
    parser.add_argument("--strategy", choices=STRATEGIES, help="Dynamic 或四类基线")
    parser.add_argument("--split", type=int, choices=SPLIT_POINTS, help="固定切点策略的残差块数")
    parser.add_argument("--split-objective", choices=("optimized_window", "reference_score"),
                        help="Dynamic 窗口目标，默认 optimized_window")
    parser.add_argument("--split-workers", type=int, help="候选评估进程数，1 表示串行")
    parser.add_argument("--epochs", type=int, help="训练轮数，正偶数")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--initial-samples", type=int, help="每机首轮样本量")
    parser.add_argument("--initial-buffer", type=int, help="首轮额外预存量")
    parser.add_argument("--samples-per-epoch", type=int, help="每轮训练集固定增量")
    parser.add_argument("--min-ready-per-epoch", type=int, help="每轮最少新增可训练样本")
    parser.add_argument("--deadline-s", type=float, help="模型单轮时限，秒")
    parser.add_argument("--energy-cap-j", type=float, help="各机训练预算，焦耳")
    parser.add_argument("--data-root", type=Path, help="CBCL 原始 ZIP 目录")
    parser.add_argument("--checkpoint", type=Path, help="训练初始权重的路径，用于记录哈希")
    parser.add_argument("--output-root", type=Path, help="归档父目录，默认 code_v5/output")
    parser.add_argument("--title", help="目录中的仿真大标题")
    parser.add_argument("--quiet", action="store_true", help="仅显示汇总")
    return parser.parse_args()


def cli_config(args):
    """只传入显式命令行选项，未指定的沿用 config.py 或 JSON。"""
    updates = {}
    for group, name, value in (
        (None, "seed", args.seed), (None, "output_root", args.output_root),
        ("optimization", "strategy", args.strategy), ("optimization", "fixed_split", args.split),
        ("optimization", "split_objective", args.split_objective),
        ("optimization", "split_workers", args.split_workers),
        ("training", "epochs", args.epochs), ("training", "checkpoint", args.checkpoint),
        ("data", "root", args.data_root), ("data", "initial_samples_per_uav", args.initial_samples),
        ("data", "initial_buffer", args.initial_buffer), ("data", "samples_per_epoch", args.samples_per_epoch),
        ("data", "min_ready_per_epoch", args.min_ready_per_epoch),
        ("task", "epoch_deadline_s", args.deadline_s), ("uav", "energy_cap_j", args.energy_cap_j),
    ):
        if value is not None:
            target = updates if group is None else updates.setdefault(group, {})
            target[name] = str(value.resolve()) if isinstance(value, Path) else value
    return load_config(args.config, updates)


def main():
    args = parse_args()
    try:
        result = run_solve(cli_config(args), title=args.title, quiet=args.quiet)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, zipfile.BadZipFile) as exc:
        print(f"求解失败：{exc}", file=sys.stderr)
        return 2
    summary = result["summary"]
    fields = ("status", "strategy", "epochs_completed", "training_duration_s", "decision_wall_s",
              "system_energy_j", "processed_samples")
    error = summary["failure"]
    print(json.dumps({"output_dir": result["output_dir"], **{k: summary[k] for k in fields},
                      "failure": {k: error[k] for k in ("epoch", "reason")} if error else None},
                     default=json_value, ensure_ascii=False, indent=2))
    return 0 if summary["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
