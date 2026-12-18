"""共享数据划分、切点负载、归档与结果核验。直接运行 --batch 时调度两阶段实验。"""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath
import platform
import re
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

if __package__:
    from .config import (CLASSES, DEFAULT_DATA_ROOT, ROOT, SPLIT_POINTS, epoch_count, json_value, ready_count,
                         load_config, resolve_training_device, save_json, training_budget,
                         uav_parameter, validate_config)
else:
    from config import (CLASSES, DEFAULT_DATA_ROOT, ROOT, SPLIT_POINTS, epoch_count, json_value, ready_count,
                        load_config, resolve_training_device, save_json, training_budget,
                        uav_parameter, validate_config)


# 1. 数据划分。区域 ID 由排序后的场景和原标注中的对象序号确定。

def index_cbcl_images(images: Any) -> dict[str, str]:
    """为图片 ZIP 建立不重复的文件名到成员路径映射。"""
    members = {}
    for member in images.namelist():
        name = PurePosixPath(member.replace("\\", "/")).name
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            if name in members:
                raise ValueError(f"重复图片文件名: {name}")
            members[name] = member
    return members


def cbcl_object_record(obj: Any, oid: int, name: str, member: str,
                       width: int, height: int) -> dict | None:
    """解析一个标注对象；删除项或无效多边形返回 None，未知类别仍报错。"""
    label = (obj.findtext("name") or "").strip().lower()
    if (obj.findtext("deleted") or "0").strip() == "1" or not label:
        return None
    if label not in CLASSES:
        raise ValueError(f"未知类别 {label!r}: {name}")
    points = [(float(pt.findtext("x")), float(pt.findtext("y"))) for pt in obj.findall("polygon/pt")]
    if len(points) < 3 or not np.isfinite(points).all():
        return None
    xs, ys = zip(*points)
    box = [max(0, math.floor(min(xs) - 1)), max(0, math.floor(min(ys) - 1)),
           min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))]
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    return {"id": f"{name}:{oid}", "scene": name, "member": member,
            "bbox": box, "label": CLASSES.index(label)}


def read_cbcl_records(root: str) -> tuple[list[dict], dict]:
    """读取两份 ZIP，返回有效区域记录和审计计数；不解压、不复制样本。"""
    from PIL import Image
    root = Path(root)
    records, skipped = [], 0
    with zipfile.ZipFile(root / "Images.zip") as images, zipfile.ZipFile(root / "Annotations.zip") as annotations:
        members = index_cbcl_images(images)
        seen = set()
        for member in sorted(x for x in annotations.namelist() if x.lower().endswith(".xml")):
            tree = ET.fromstring(annotations.read(member))
            name = PurePosixPath((tree.findtext("filename") or "").strip().replace("\\", "/")).name
            if name not in members or name in seen:
                raise ValueError(f"标注图片缺失或重复: {name}")
            seen.add(name)
            with images.open(members[name]) as stream, Image.open(stream) as im:
                width, height = im.size
            for oid, obj in enumerate(tree.findall("object")):
                record = cbcl_object_record(obj, oid, name, members[name], width, height)
                if record is None:
                    skipped += 1
                else:
                    records.append(record)
    if not records:
        raise ValueError("没有有效 CBCL 区域")
    return records, {"images": len(members), "scenes": len(seen), "regions": len(records), "skipped": skipped}


def partition_clients(indices: list[int], records: list[dict], config: dict) -> tuple[list[list[int]], list[int]]:
    """返回等量且不重叠的客户端序列和未使用索引；支持 IID/容量约束 Dirichlet。"""
    rng = np.random.default_rng(config["seed"] + 1)
    n, d = config["num_uavs"], config["data"]
    size = d["samples_per_uav"] or len(indices) // n
    if size < 1 or size * n > len(indices):
        raise ValueError("真实训练区域不足以满足每机样本数，禁止复制补齐")
    order = rng.permutation(indices).tolist()
    selected, unused = order[:size * n], order[size * n:]
    if d["partition"] == "iid":
        return [selected[i * size:(i + 1) * size] for i in range(n)], unused
    # 每类的设备偏好采自 Dirichlet；逐样本在尚未填满的设备中归一化采样。
    # 等容量约束会改变最终经验分布，因此保存各机实际类别计数供报告。
    preferences = rng.dirichlet([d["dirichlet_alpha"]] * n, len(CLASSES))
    clients = [[] for _ in range(n)]
    room = np.full(n, size)
    for index in selected:
        weights = preferences[records[index]["label"]] * (room > 0)
        weights = weights / weights.sum()
        uid = int(rng.choice(n, p=weights))
        clients[uid].append(index)
        room[uid] -= 1
    return [rng.permutation(ids).tolist() for ids in clients], unused


def split_cbcl_scenes(records: list[dict], config: dict) -> tuple[list[int], list[int], list[int]]:
    """先打乱独立场景，再返回训练、验证、测试区域索引，避免场景泄漏。"""
    d = config["data"]
    scenes = sorted({r["scene"] for r in records})
    scenes = np.random.default_rng(config["seed"]).permutation(scenes).tolist()
    nv, nt = max(1, round(len(scenes) * d["val_fraction"])), max(1, round(len(scenes) * d["test_fraction"]))
    if nv + nt >= len(scenes):
        raise ValueError("独立场景不足，无法划分训练/验证/测试")
    val_scenes, test_scenes = set(scenes[:nv]), set(scenes[nv:nv + nt])
    val = [i for i, r in enumerate(records) if r["scene"] in val_scenes]
    test = [i for i, r in enumerate(records) if r["scene"] in test_scenes]
    train = [i for i, r in enumerate(records) if r["scene"] not in val_scenes | test_scenes]
    return train, val, test


def file_sha256(path: Path) -> str:
    """流式读取，避免把整份图像 ZIP 放进内存。"""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                         separators=(",", ":"), default=json_value)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dataset_files(root: Path) -> dict:
    return {name: {"bytes": (root / name).stat().st_size, "sha256": file_sha256(root / name)}
            for name in ("Images.zip", "Annotations.zip")}


def prepare_data(config: dict) -> dict:
    """保留 V2 的场景划分。缓存由同一客户端序列中的待用样本组成。"""
    d = config["data"]
    root = Path(d["root"]).resolve()
    records, audit = read_cbcl_records(root)
    train, val, test = split_cbcl_scenes(records, config)
    clients, unused = partition_clients(train, records, config)
    capacity = len(clients[0])
    required = ready_count(config, config["training"]["epochs"])
    if capacity < required:
        raise ValueError(f"每机只有 {capacity} 个样本，低于计划末轮最少就绪量 {required}")
    if not val or not test:
        raise ValueError("验证集和测试集均须包含有效区域")
    result = {
        "kind": "cbcl", "records": records, "clients": clients, "val": val, "test": test,
        "unused_train": unused, "start_s": 0.0, "capacity": capacity, "classes": CLASSES,
        "audit": audit, "image_size": d["image_size"], "seed": config["seed"],
        "class_counts": [np.bincount([records[i]["label"] for i in ids], minlength=len(CLASSES))
                         for ids in clients],
        "source_files": dataset_files(root),
        "release_plan": {"mode": "epoch", **{key: d[key] for key in (
            "initial_samples_per_uav", "initial_buffer", "samples_per_epoch", "min_ready_per_epoch")}},
    }
    # 不将绝对路径和修改时间纳入指纹，允许把完整计划迁移到另一台训练机。
    return {**result, "fingerprint": fingerprint(result), "root": str(root)}


def epoch_snapshot(data: dict, epoch: int, config: dict) -> dict:
    """供给只作可行性核验，训练数量和编号不受飞行时间、策略、求解耗时影响。"""
    count, ready = epoch_count(config, epoch), ready_count(config, epoch)
    if not count <= ready <= data["capacity"]:
        raise ValueError(f"第 {epoch} 轮样本供给不足或超出数据容量")
    return {"count_per_uav": count, "ready_lower_bound": ready, "buffer_lower_bound": ready - count,
            "indices": [ids[:count] for ids in data["clients"]]}


def split_profile(config: dict) -> dict:
    """复用 V2 的 64×64、9 类 ResNet-18 单样本算子计数，按当前硬件换算周期。

    来源为 V2 seed43 的 split_profiles.json。FLOP 数与设备无关，前缀传输只计
    训练参数。上行包括激活值与 int64 样本编号，标注在服务器。无须在求解机加载模型。
    """
    fc = np.array([38535168, 265027584, 466354176, 667680768, 869007360], float)
    fs = np.array([830499840, 604007424, 402680832, 201354240, 27648], float)
    gradient = np.array([524288, 524288, 262144, 131072, 65536], float)
    rho = uav_parameter(config, "cycles_per_flop")
    return {
        "client_flops": fc, "server_flops": fs, "client_cycles": rho[:, None] * fc,
        "server_cycles": fs * config["server"]["cycles_per_flop"],
        "activation_bits": gradient + 64, "gradient_bits": gradient,
        "prefix_bits": np.array([305152, 5040128, 21858304, 89049088, 357648384], float),
        "metadata": {"split_points": list(SPLIT_POINTS), "image_size": 64, "dtype": "float32",
                     "uav_cycles_per_flop": rho, "method": "v2_resnet18_cbcl_64_supported_operator_flops",
                     "hardware_measured": False, "sample_id_bits": 64, "labels": "server",
                     "prefix_payload": "trainable_parameters_only_frozen_BN_predeployed",
                     "exclusions": "unsupported operators, optimizer updates, memory/I/O/runtime overhead"},
    }


# 2. 两阶段独立归档。每次运行创建唯一目录，永不就地追加到输入计划。

def read_source_files() -> dict:
    files = [*ROOT.glob("*.py"), *(ROOT / "baseline").glob("*.py")]
    return {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(files)}


def code_version(sources: dict[str, bytes] | None = None) -> dict:
    """记录当前提交与实际源码哈希，Git 不可用时仍可追溯源码。"""
    sources = read_source_files() if sources is None else sources
    file_hashes = {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()}
    manifest = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    source_sha = hashlib.sha256(manifest).hexdigest()
    commit, dirty = None, None
    try:
        result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True, timeout=5)
        commit = result.stdout.strip()
        result = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain",
                                 "--untracked-files=normal", "--", ".", ":(exclude)output/**"],
                                capture_output=True, text=True, check=True, timeout=5)
        dirty = bool(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"git_commit": commit, "git_dirty": dirty, "source_sha256": source_sha, "source_files_sha256": file_hashes}


def run_title(config: dict, title: str | None) -> str:
    strategy = config["optimization"]["strategy"]
    default = "Dynamic" if strategy == "dynamic" else strategy
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", title or default)
    return text.strip(" .")[:56] or default


def make_output_directory(config, mode, title, version) -> Path:
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    o = config["optimization"]
    suffix = "" if o["strategy"] == "dynamic" else "_" + o["strategy"]
    if o["strategy"] in ("fixed_split", "fixed_split_resources"):
        suffix += f"_p{o['fixed_split']}"
    tag = version["source_sha256"][:12]
    name = f"output_{stamp}_{title}_{tag}_{mode}{suffix}_seed{config['seed']}"
    directory = Path(config["output_root"]).resolve() / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


# 用哈希绑定求解输出，训练开始前先验证归档完整性。
PLAN_FILES = ("config.json", "data_manifest.json", "split_profiles.json", "initialization.json",
              "decisions.jsonl", "summary.json", "history.csv")


@contextmanager
def experiment_output(config, mode, title=None, source=None):
    """生成归档，遇到异常或中断时保留已完成的记录并标明失败原因。"""
    started = time.perf_counter()
    sources = read_source_files()
    version = code_version(sources)
    title = run_title(config, title or (source or {}).get("title"))
    directory = make_output_directory(config, mode, title, version)
    zone = timezone(timedelta(hours=8))
    metadata = {"mode": mode, "status": "running", "started_at": datetime.now(zone).isoformat(),
                "output_dir": str(directory), "title": title, "code_version": version, "source": source}
    save_json(directory / "run.json", metadata)
    try:
        save_json(directory / "config.json", config)
        with zipfile.ZipFile(directory / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for name, content in sources.items():
                archive.writestr(f"code_v5/{name}", content)
        packages = {}
        for name in ("numpy", "Pillow", "torch", "cvxpy", "clarabel"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        save_json(directory / "runtime.json", {"python": sys.version, "platform": platform.platform(),
                  "packages": packages, "code_version": version, "code_sha256": version["source_sha256"]})
        yield directory, metadata
        if metadata["status"] == "completed":
            metadata["files_sha256"] = {name: file_sha256(directory / name) for name in PLAN_FILES}
        elif metadata["status"] == "running":
            metadata["status"] = "incomplete"
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                        error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        metadata.update(finished_at=datetime.now(zone).isoformat(), wall_s=time.perf_counter() - started)
        save_json(directory / "run.json", metadata)


def append_decision(directory: Path, row: dict) -> None:
    line = json.dumps(row, default=json_value, ensure_ascii=False, allow_nan=False)
    with (directory / "decisions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def save_history_csv(directory: Path, history: list[dict]) -> None:
    """保留 V2 列名，并追加供给量及各阶段实测耗时。"""
    fields = ("epoch", "start_s", "end_s", "count_per_uav", "duration_s", "energy_j", "server_j",
              "uav_j", "split", "next_split", "solver_status", "val_accuracy", "ready_lower_bound",
              "buffer_lower_bound", "decision_wall_s", "solver_wall_s", "training_wall_s", "validation_wall_s")
    with (directory / "history.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in history:
            metrics = row["metrics"]
            record = {k: row[k] for k in fields if k in row}
            record.update(duration_s=metrics["duration_s"], energy_j=metrics["total_energy_j"],
                          server_j=metrics["server_energy_j"], uav_j=metrics["uav_energy_j"],
                          val_accuracy=row["validation"]["accuracy"] if row.get("validation") else "")
            for key in ("uav_j", "split", "next_split"):
                record[key] = json.dumps(record[key], default=json_value)
            writer.writerow(record)


def build_summary(config, data, profile, history, version, failure=None) -> dict:
    """求解、训练共用统计口径。未完成时仅累计已提交轮次。"""
    n, epochs = config["num_uavs"], config["training"]["epochs"]
    complete = failure is None and len(history) == epochs
    aggregates = [r["epoch"] for r in history if r["aggregate"]]
    uav = sum((np.asarray(r["metrics"]["uav_energy_j"]) for r in history), np.zeros(n))
    server = math.fsum(r["metrics"]["server_energy_j"] for r in history)
    variable = math.fsum(r["metrics"]["total_energy_j"] for r in history)
    duration = math.fsum(r["metrics"]["duration_s"] for r in history)
    clocks = {key: math.fsum(r.get(key, 0.0) for r in history) for key in
              ("decision_wall_s", "solver_wall_s", "training_wall_s", "validation_wall_s")}
    return {
        "mode": "cost_simulation", "completed": complete, "status": "completed" if complete else "incomplete",
        "failure": failure, "dataset_kind": data["kind"], "strategy": config["optimization"]["strategy"],
        "epochs_planned": epochs, "epochs_completed": len(history), "aggregations_completed": len(aggregates),
        "last_aggregation_epoch": aggregates[-1] if aggregates else 0,
        "budget": training_budget(config), "reference_recovery": config["optimization"]["reference_recovery"],
        "start_s": data["start_s"], "finish_s": data["start_s"] + duration, "training_duration_s": duration,
        "max_epoch_duration_s": max((r["metrics"]["duration_s"] for r in history), default=0.0),
        "variable_energy_j": variable, "system_energy_j": variable + config["task"]["fixed_energy_j"],
        "uav_energy_j": uav, "server_energy_j": server, "remaining_j": uav_parameter(config, "energy_cap_j") - uav,
        "processed_samples": n * sum(r["count_per_uav"] for r in history),
        "distinct_training_samples": n * history[-1]["count_per_uav"] if history else 0,
        "best_validation_epoch": None, "best_validation": None, "data_fingerprint": data["fingerprint"],
        "hardware_profile_measured": profile["metadata"]["hardware_measured"],
        "code_sha256": version["source_sha256"], "code_version": version, **clocks,
        "comparison_note": "仅比较完成相同计划的运行。模型时延只累计一次，实际求解及训练耗时单列。",
    }


# 3. 训练重放校验。依靠完整的求解归档，无须重新进行资源优化。

def validate_plan_rows(config, data, rows, summary):
    epochs, n = config["training"]["epochs"], config["num_uavs"]
    if len(rows) != epochs or summary["epochs_completed"] != epochs:
        raise ValueError("求解记录轮数不完整")
    last_split, start = None, data["start_s"]
    remaining = uav_parameter(config, "energy_cap_j").copy()
    for k, row in enumerate(rows, 1):
        expected = epoch_snapshot(data, k, config)
        if row["epoch"] != k or any(row[key] != val for key, val in expected.items()):
            raise ValueError(f"第 {k} 轮样本索引、就绪量或顺序不一致")
        aggregate = k % config["training"]["aggregation_period"] == 0
        change = aggregate and k < epochs
        current, following = row["split"], row["next_split"]
        if row["aggregate"] is not aggregate or change != (following is not None):
            raise ValueError(f"第 {k} 轮的聚合或下发标志有误")
        for cuts in ([current, following] if change else [current]):
            if not isinstance(cuts, list) or len(cuts) != n or any(
                    type(s) is not int or s not in SPLIT_POINTS for s in cuts):
                raise ValueError(f"第 {k} 轮含非法切点")
        if last_split is not None and current != last_split:
            raise ValueError(f"第 {k} 轮切点未承接上一轮决策")
        metrics = row["metrics"]
        seconds = metrics["duration_s"]
        tol = config["optimization"]["feasibility_tolerance"]
        if not (0 < seconds <= config["task"]["epoch_deadline_s"] * (1 + tol)
                and math.isclose(row["start_s"], start, abs_tol=1e-8)
                and math.isclose(row["end_s"], start + seconds, abs_tol=1e-8)):
            raise ValueError(f"第 {k} 轮仿真时钟不一致或超时")
        if not np.allclose(row["remaining_before_j"], remaining):
            raise ValueError(f"第 {k} 轮初始电量不一致")
        remaining -= np.asarray(metrics["uav_energy_j"])
        if not np.allclose(row["remaining_after_j"], remaining) or np.any(remaining < -tol):
            raise ValueError(f"第 {k} 轮剩余电量异常")
        start, last_split = row["end_s"], following if change else current
    if not math.isclose(start - data["start_s"], summary["training_duration_s"], abs_tol=1e-8):
        raise ValueError("求解记录和汇总的模型时延不一致")


def load_solution(directory: Path, data_root=None):
    """跨主机可覆盖数据路径，但必须使用内容相同的 ZIP、画像和求解记录。"""
    directory = Path(directory).resolve()

    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8-sig"))

    run = read("run.json")
    if run.get("mode") != "solve" or run.get("status") != "completed":
        raise ValueError("训练必须指定一个已完整求解的 V5 目录")
    hashes = run.get("files_sha256", {})
    for filename in PLAN_FILES:
        if hashes.get(filename) != file_sha256(directory / filename):
            raise ValueError(f"求解文件缺失校验值或内容已改变: {filename}")
    config = validate_config(read("config.json"))
    data, profile, summary = read("data_manifest.json"), read("split_profiles.json"), read("summary.json")
    if not summary["completed"] or summary["strategy"] != config["optimization"]["strategy"]:
        raise ValueError("求解结果不完整或策略不一致")
    if fingerprint(profile) != fingerprint(split_profile(config)):
        raise ValueError("求解使用的模型负载与当前版本不一致")
    if data["seed"] != config["seed"] or data["fingerprint"] != summary["data_fingerprint"]:
        raise ValueError("数据划分与求解配置不一致")
    with (directory / "decisions.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    validate_plan_rows(config, data, rows, summary)
    # 跨主机重放优先采用显式路径。归档路径已失效时，尝试当前工作区的同名数据集。
    root = Path(data_root or data["root"]).resolve()
    if data_root is None and not (root / "Images.zip").is_file() and DEFAULT_DATA_ROOT.is_dir():
        root = DEFAULT_DATA_ROOT
    if dataset_files(root) != data["source_files"]:
        raise ValueError("CBCL 数据与求解阶段不一致，请检查 --data-root")
    data["root"] = config["data"]["root"] = str(root)
    source = {"solve_dir": str(directory), "title": run["title"], "decisions_sha256": hashes["decisions.jsonl"],
              "code_sha256": summary["code_sha256"], "checkpoint_sha256": read("initialization.json").get("checkpoint_sha256")}
    return config, data, profile, rows, summary, source


# 4. 可选的批处理入口。每个任务独立启动，避免多组训练同时占用一张显卡。

def batch_jobs(all_fixed_cuts: bool) -> list[dict]:
    """默认对应 V4 seed43 的八组对照，另可遍历双固定策略的其余切点。"""
    cases = [("Dynamic", "dynamic", None)]
    cases += [(f"FixedSplitP{s}", "fixed_split", s) for s in SPLIT_POINTS]
    cases.append(("FixedResources", "fixed_resources", None))
    cases += [(f"FixedAllP{s}", "fixed_split_resources", s)
              for s in (SPLIT_POINTS if all_fixed_cuts else (0,))]
    cases.append(("Random", "random_split_resources", None))
    return [{"title": title, "strategy": strategy, "split": cut} for title, strategy, cut in cases]


def check_batch_environment(config, device):
    """长时间求解前先检查训练环境，显式要求 CUDA 时不能回退到 CPU。"""
    import torch
    import cvxpy as cp
    from PIL import Image  # noqa: F401
    if config["optimization"]["solver"] not in cp.installed_solvers():
        raise RuntimeError("未找到 CLARABEL 求解器")
    paths = [Path(config["data"]["root"]) / name for name in ("Images.zip", "Annotations.zip")]
    checkpoint = config["training"]["checkpoint"]
    if checkpoint:
        paths.append(Path(checkpoint))
    elif not config["training"]["allow_random_init"]:
        raise ValueError("未指定预训练权重")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    actual = resolve_training_device(device)
    name = torch.cuda.get_device_name(actual) if actual.startswith("cuda") else actual
    print(f"Python {sys.executable} | PyTorch {torch.__version__} | {name}", flush=True)
    return actual


def run_stage(stage: str, arguments: list[str]) -> dict:
    """标准错误流实时显示进度。标准输出只读当前子进程返回的 JSON，绝不猜测最近目录。"""
    command = [sys.executable, "-X", "utf8", "-B", str(ROOT / f"{stage}.py"), *arguments]
    result = subprocess.run(command, stdout=subprocess.PIPE, encoding="utf-8")
    if not result.stdout.strip():
        raise RuntimeError(f"{stage} 未返回结果，退出码 {result.returncode}")
    report = json.loads(result.stdout)
    if result.returncode != 0 or report.get("status") != "completed":
        raise RuntimeError(f"{stage} 未完成，退出码 {result.returncode}，结果 {report}")
    return report


def run_batch(args) -> int:
    config = load_config(args.config, {"seed": args.seed} if args.seed is not None else {})
    device = check_batch_environment(config, args.device)
    root = Path(config["output_root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    manifest = root / f"batch_{stamp}_seed{config['seed']}.json"
    jobs = batch_jobs(args.all_fixed_cuts)
    batch = {"status": "running", "seed": config["seed"], "device": device,
             "epochs": config["training"]["epochs"], "jobs": jobs}
    print(f"批次清单 {manifest}", flush=True)
    save_json(manifest, batch)
    for stage in ("solve", "train"):
        for i, job in enumerate(jobs, 1):
            if stage == "train" and job.get("status") != "solved":
                continue
            print(f"[{stage} {i}/{len(jobs)}] {job['title']}", flush=True)
            params = ["--output-root", str(root), "--title", job["title"]]
            if stage == "solve":
                params += ["--strategy", job["strategy"], "--seed", str(config["seed"])]
                if args.config:
                    params += ["--config", str(args.config.resolve())]
                if job["split"] is not None:
                    params += ["--split", str(job["split"])]
            else:
                params += ["--solve-dir", job["solve_dir"], "--device", device]
            job["status"] = "solving" if stage == "solve" else "training"
            save_json(manifest, batch)
            try:
                report = run_stage(stage, params)
                job[f"{stage}_dir"] = report["output_dir"]
                if report["epochs_completed"] != batch["epochs"]:
                    raise ValueError("完成轮数与批次配置不匹配")
                if stage == "solve":
                    if report["strategy"] != job["strategy"]:
                        raise ValueError("实际策略与计划不匹配")
                    job.update(status="solved", training_duration_s=report["training_duration_s"],
                               system_energy_j=report["system_energy_j"], processed_samples=report["processed_samples"])
                else:
                    job.update(status="completed", training_wall_s=report["training_wall_s"],
                               best_validation_epoch=report["best_validation_epoch"])
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                job.update(status=f"{stage}_failed", error=str(exc))
                print(f"{job['title']} {stage} 失败，继续其余任务。{exc}", file=sys.stderr, flush=True)
            save_json(manifest, batch)
    failed = [job["title"] for job in jobs if job["status"] != "completed"]
    batch["status"] = "incomplete" if failed else "completed"
    save_json(manifest, batch)
    print(f"训练完成 {len(jobs) - len(failed)}/{len(jobs)}，批次清单 {manifest}")
    if failed:
        print("未完成的任务：" + ", ".join(failed), file=sys.stderr)
    return 2 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V5 批处理。先逐组求解，再按各自的求解记录依次训练。")
    parser.add_argument("--batch", action="store_true", required=True, help="运行 Dynamic 和所有 V4 对照")
    parser.add_argument("--device", default="cuda:0", help="训练设备，默认 cuda:0")
    parser.add_argument("--config", type=Path, help="所有方法共用的 V5 JSON 参数")
    parser.add_argument("--seed", type=int, help="统一随机种子，默认沿用配置")
    parser.add_argument("--all-fixed-cuts", action="store_true", help="双固定对照也运行所有 5 个切点")
    try:
        raise SystemExit(run_batch(parser.parse_args()))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"批处理无法启动：{exc}", file=sys.stderr)
        raise SystemExit(2)
