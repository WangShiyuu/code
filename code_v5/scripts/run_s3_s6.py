"""用 --s3-33s 单独运行四场景设计的新 S3。省略该选项时复现旧 S3–S6 批次。"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from code_v5 import config, experiment, solve

NEW_S3 = "S3_33s_10x"


def build_jobs(*, s3_33s=False):
    jobs = []
    strategies = experiment.batch_jobs(all_fixed_cuts=True)
    scenarios = ("S3",) if s3_33s else ("S3", "S4", "S5", "S6")
    for scenario in scenarios:
        label = NEW_S3 if s3_33s else scenario
        path = config.ROOT / "configs" / f"{label.lower()}.json"
        for case in (strategies if scenario == "S3" else strategies[:1]):
            options = {"strategy": case["strategy"]}
            if case["split"] is not None:
                options["fixed_split"] = case["split"]
            cfg = config.load_config(path, {"seed": 43, "optimization": options})
            job = dict(case, scenario=scenario, title=f"{label}_{case['title']}",
                       config=path.name, deadline_s=cfg["task"]["epoch_deadline_s"],
                       energy_cap_j=cfg["uav"]["energy_cap_j"], status="pending")
            if s3_33s and (job["deadline_s"] != 33 or job["energy_cap_j"] != [13000, 14500, 14000, 13500]
                           or cfg["training"]["epochs"] != 100):
                raise ValueError(f"{path.name} 应为 33 s、四机 10 倍预算、100 轮，请核对配置")
            jobs.append((job, cfg))
    return jobs


def solve_one(job, cfg):
    result = solve.run_solve(cfg, title=job["title"])
    summary = result["summary"]
    job.update(solve_dir=result["output_dir"], epochs_completed=summary["epochs_completed"],
               training_duration_s=summary["training_duration_s"],
               system_energy_j=summary["system_energy_j"], processed_samples=summary["processed_samples"])
    if not summary["completed"]:
        job.update(status="solve_incomplete", reason=(summary["failure"] or {}).get("reason"))
        print(f"{job['title']} 完成 {job['epochs_completed']} 轮，跳过训练。原因 {job['reason']}", flush=True)
        return
    if summary["strategy"] != job["strategy"] or summary["epochs_completed"] != cfg["training"]["epochs"]:
        raise ValueError("求解结果与本次策略或轮数不一致")
    job["status"] = "solved"


def train_one(job, cfg, device):
    result = experiment.run_stage("train", [
        "--solve-dir", job["solve_dir"], "--device", device,
        "--title", job["title"], "--output-root", cfg["output_root"],
    ])
    job["train_dir"] = result["output_dir"]
    if result["epochs_completed"] != cfg["training"]["epochs"]:
        raise ValueError("训练轮数与求解计划不一致")
    job.update(status="completed", training_wall_s=result["training_wall_s"],
               best_validation_epoch=result["best_validation_epoch"])


def run_batch(jobs, device, *, tag="S3_S6"):
    first = jobs[0][1]
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    manifest = Path(first["output_root"]) / f"batch_{stamp}_{tag}_seed{first['seed']}.json"
    batch = dict(status="running", seed=first["seed"], device=device,
                 epochs=first["training"]["epochs"], jobs=[job for job, _ in jobs])
    print(f"本次批次清单 {manifest}", flush=True)
    config.save_json(manifest, batch)
    for stage in ("solve", "train"):
        queue = [(j, c) for j, c in jobs if stage == "solve" or j["status"] == "solved"]
        for i, (job, cfg) in enumerate(queue, 1):
            print(f"[{stage} {i}/{len(queue)}] {job['title']}", flush=True)
            job["status"] = "solving" if stage == "solve" else "training"
            config.save_json(manifest, batch)
            try:
                if stage == "solve":
                    solve_one(job, cfg)
                else:
                    train_one(job, cfg, device)
                print(job[stage + "_dir"], flush=True)
            except Exception as exc:
                job.update(status=f"{stage}_failed", error=str(exc))
                print(f"{job['title']} 出错，继续其余任务。{exc}", file=sys.stderr, flush=True)
            config.save_json(manifest, batch)

    statuses = [job["status"] for job, _ in jobs]
    done = statuses.count("completed")
    skipped = statuses.count("solve_incomplete")
    errors = len(jobs) - done - skipped
    batch["status"] = "failed" if errors else ("incomplete" if skipped else "completed")
    config.save_json(manifest, batch)
    print(f"训练完成 {done} 组，求解未完成 {skipped} 组，运行异常 {errors} 组。清单 {manifest}")
    return 1 if errors or not done else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-33s", action="store_true", help="只运行新 S3，33 s、10 倍预算，Dynamic 和 12 个基线")
    parser.add_argument("--plan", action="store_true", help="仅核对顺序与参数，不运行求解或训练")
    args = parser.parse_args()
    jobs = build_jobs(s3_33s=args.s3_33s)
    for i, (job, _) in enumerate(jobs, 1):
        print(f"{i:2}  {job['title']:<21} {job['deadline_s']:g} s  {job['energy_cap_j']} J")
    if args.plan:
        return 0
    device = experiment.check_batch_environment(jobs[0][1], "cuda:0")
    return run_batch(jobs, device, tag=NEW_S3 if args.s3_33s else "S3_S6")


if __name__ == "__main__":
    raise SystemExit(main())
