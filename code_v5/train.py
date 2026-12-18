"""训练入口。读取一次完整的求解归档，逐轮执行分割训练，不调用求解器。

从 code_v5 目录运行 python train.py --solve-dir <求解目录> --device auto。
分支参数、验证集选模和测试均沿用原实验协议。模型时延来自求解记录，
本机实测训练、验证、测试和保存模型的秒数单独记录。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any
import zipfile

import numpy as np

if __package__:
    from . import experiment
    from .config import (BLOCKS, CLASSES, DEFAULT_CHECKPOINT, MEAN, ROOT, SPLIT_POINTS, STD, json_value,
                         resolve_training_device, save_json, uav_parameter, validate_split_point)
else:
    import experiment
    from config import (BLOCKS, CLASSES, DEFAULT_CHECKPOINT, MEAN, ROOT, SPLIT_POINTS, STD, json_value,
                        resolve_training_device, save_json, uav_parameter, validate_split_point)


# 1. 数据读取。归档内的全局区域索引同时充当样本 ID，标签表只在服务器侧使用。

@contextmanager
def open_dataset(data: dict, device: str):
    """复用一个 ZIP 句柄。仅在内存中缓存缩放后的 RGB 裁剪，避免反复解码。"""
    import torch
    from PIL import Image

    records = data["records"]
    size = data["image_size"]
    mean, std = np.asarray(MEAN, np.float32), np.asarray(STD, np.float32)
    server_labels = torch.tensor([r["label"] for r in records], dtype=torch.int64, device=device)
    cache_size = (160 * 1024 ** 2) // (size * size * 3)  # 原始 RGB 字节上限约 160 MiB
    with zipfile.ZipFile(Path(data["root"]) / "Images.zip") as images:

        @lru_cache(maxsize=cache_size)
        def crop(index: int) -> np.ndarray:
            record = records[index]
            with Image.open(io.BytesIO(images.read(record["member"]))) as image:
                region = image.convert("RGB").crop(record["bbox"])
                return np.asarray(region.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)

        def read_images(indices: list[int]) -> Any:
            rgb = np.stack([crop(i) for i in indices]).astype(np.float32) / 255.0
            array = ((rgb - mean) / std).transpose(0, 3, 1, 2)
            return torch.tensor(array, device=device)

        try:
            yield read_images, server_labels
        finally:
            crop.cache_clear()


# 2. 函数式 ResNet-18。完整参数字典支持 0、2、4、6、8 五个残差块边界。

def block_name(index: int) -> str:
    """0..7 残差块索引 -> torchvision 兼容参数前缀。"""
    return f"layer{index // 2 + 1}.{index % 2}"


def initialize_resnet_tensors(seed: int) -> tuple[dict, dict]:
    """按标准 ResNet18 键名和固定随机调用顺序构造 CPU 参数及 BN buffers。"""
    import torch
    params, buffers = {}, {}
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def conv(name, cin, cout, kernel):
        scale = math.sqrt(2 / (cout * kernel * kernel))
        params[name + ".weight"] = torch.randn(cout, cin, kernel, kernel, generator=generator) * scale

    def bn(name, width):
        params[name + ".weight"], params[name + ".bias"] = torch.ones(width), torch.zeros(width)
        buffers[name + ".running_mean"], buffers[name + ".running_var"] = torch.zeros(width), torch.ones(width)
        buffers[name + ".num_batches_tracked"] = torch.tensor(0, dtype=torch.long)

    conv("conv1", 3, 64, 7)
    bn("bn1", 64)
    for i, (cin, cout, stride) in enumerate(BLOCKS):
        prefix = block_name(i)
        conv(prefix + ".conv1", cin, cout, 3)
        bn(prefix + ".bn1", cout)
        conv(prefix + ".conv2", cout, cout, 3)
        bn(prefix + ".bn2", cout)
        if stride == 2:
            conv(prefix + ".downsample.0", cin, cout, 1)
            bn(prefix + ".downsample.1", cout)
    width = len(CLASSES)
    params["fc.weight"] = (torch.rand(width, 512, generator=generator) * 2 - 1) / math.sqrt(512)
    params["fc.bias"] = (torch.rand(width, generator=generator) * 2 - 1) / math.sqrt(512)
    return params, buffers


def restore_model_checkpoint(params: dict, buffers: dict, path: str) -> dict:
    """恢复新建张量，核验键/形状/有限值，并返回权重来源；只修改新建字典。"""
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("权重文件须为 ResNet-18 参数字典")
    if "params" in checkpoint and "buffers" in checkpoint:
        state = {**checkpoint["params"], **checkpoint["buffers"]}
    else:
        state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict) or any(not torch.is_tensor(v) for v in state.values()):
        raise ValueError("权重文件未包含有效的 ResNet-18 参数")
    state = {key.removeprefix("module."): val for key, val in state.items()}
    expected = {**params, **buffers}
    # 官方早期 ResNet18 权重没有 BN num_batches_tracked。遵循 PyTorch
    # BatchNorm 的旧权重兼容规则，仅为这些计数项补零；固定 BN 不使用计数。
    # 权重、running_mean/running_var 等其他缺失项仍按错误处理。
    initialized_counters = [name for name in buffers
                            if name.endswith(".num_batches_tracked") and name not in state]
    state = {**state, **{name: buffers[name].clone() for name in initialized_counters}}
    missing = [name for name in expected if name not in state]
    unexpected = set(state) - set(expected)
    if missing or unexpected:
        raise ValueError(f"checkpoint 键不匹配: missing={missing[:5]}, unexpected={sorted(unexpected)[:5]}")
    # 官方权重为 1000 类。类别数与 CBCL 不同则重建整个分类头，保留同种子的初始化。
    head_reset = any(state[k].shape != params[k].shape for k in ("fc.weight", "fc.bias"))
    if head_reset:
        width = state["fc.bias"].numel()
        if width < 1 or state["fc.bias"].shape != (width,) or state["fc.weight"].shape != (width, 512):
            raise ValueError("权重文件的分类头形状不匹配")
    for name, original in expected.items():
        incoming = state[name]
        if head_reset and name.startswith("fc."):
            continue
        if incoming.shape != original.shape:
            raise ValueError(f"checkpoint 形状不匹配: {name}")
        if not torch.isfinite(incoming).all():
            raise ValueError(f"checkpoint 非有限参数: {name}")
        (params if name in params else buffers)[name] = incoming.to(original.dtype).clone()
    provenance = {"kind": "local_checkpoint", "path": str(Path(path).resolve()),
                  "sha256": experiment.file_sha256(Path(path)), "head_reinitialized": head_reset,
                  "legacy_bn_counters_initialized": initialized_counters}
    return provenance


def initialize_model(config: dict, require_pretrained: bool = False) -> tuple[dict, dict]:
    """返回 (Model, provenance)，构造可按残差块边界执行的函数式 ResNet18。

    params 保存可训练叶子 Tensor，buffers 保存固定 BN 统计量；标准键名
    兼容官方 state_dict。先构造局部随机初值，再按需恢复 checkpoint，最后
    移至设备。正式训练缺少 checkpoint 且未允许随机初始化时仍报错。
    """
    device = resolve_training_device(config["training"].get("device", "cpu"))
    params, buffers = initialize_resnet_tensors(config["seed"])
    provenance = {"kind": "random_diagnostic", "seed": config["seed"], "head_reinitialized": True}
    path = config["training"]["checkpoint"]
    if path:
        provenance = restore_model_checkpoint(params, buffers, path)
    elif require_pretrained and not config["training"].get("allow_random_init", False):
        raise ValueError("训练需要本地 ResNet-18 权重，请指定 --checkpoint")
    return {"params": {k: v.to(device).detach().requires_grad_(True) for k, v in params.items()},
            "buffers": {k: v.to(device) for k, v in buffers.items()}}, provenance


def model_device(model: dict) -> str:
    """返回模型所在设备，供后续输入张量使用。"""
    return str(next(iter(model["params"].values())).device)


def frozen_bn(x: Any, model: dict, name: str) -> Any:
    """固定统计量的 BatchNorm；仿射参数仍求梯度，不改变 buffers。"""
    from torch.nn import functional as F
    p, b = model["params"], model["buffers"]
    return F.batch_norm(x, b[name + ".running_mean"], b[name + ".running_var"],
                        p[name + ".weight"], p[name + ".bias"], training=False, eps=1e-5)


def residual_block(x: Any, model: dict, index: int) -> Any:
    """一个完整残差块；输入/输出 Tensor，不修改 Model。"""
    from torch.nn import functional as F
    name, p = block_name(index), model["params"]
    stride = BLOCKS[index][2]
    identity = x
    if stride == 2:
        identity = frozen_bn(F.conv2d(x, p[name + ".downsample.0.weight"], stride=2), model, name + ".downsample.1")
    y = F.relu(frozen_bn(F.conv2d(x, p[name + ".conv1.weight"], stride=stride, padding=1), model, name + ".bn1"))
    y = frozen_bn(F.conv2d(y, p[name + ".conv2.weight"], padding=1), model, name + ".bn2")
    return F.relu(y + identity)


def forward_prefix(model: dict, images: Any, split: int) -> Any:
    """执行 stem + 前 split 个完整残差块，返回有计算图的激活 Tensor。"""
    from torch.nn import functional as F
    validate_split_point(split)
    x = F.conv2d(images, model["params"]["conv1.weight"], stride=2, padding=3)
    x = F.max_pool2d(F.relu(frozen_bn(x, model, "bn1")), 3, 2, 1)
    for i in range(split):
        x = residual_block(x, model, i)
    return x


def forward_suffix(model: dict, activation: Any, split: int) -> Any:
    """执行剩余残差块 + 池化/分类头，返回 logits [B,9]。"""
    from torch.nn import functional as F
    validate_split_point(split)
    x = activation
    for i in range(split, len(BLOCKS)):
        x = residual_block(x, model, i)
    x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    return F.linear(x, model["params"]["fc.weight"], model["params"]["fc.bias"])


def prefix_keys(model: dict, split: int) -> list[str]:
    """返回客户端可训练参数键；BN 固定 buffers 已预部署，不计重复通信。"""
    validate_split_point(split)
    prefixes = ["conv1.", "bn1."] + [block_name(i) + "." for i in range(split)]
    return [name for name in model["params"] if any(name.startswith(p) for p in prefixes)]


# 3. 分割训练。无人机上传激活和 int64 编号，服务器按编号查标签并计算损失。

def split_gradients(model: dict, images: Any, sample_ids: Any, server_labels: Any,
                    split: int) -> tuple[dict, dict]:
    """显式传回激活梯度，不穿过通信边界自动求导。返回参数梯度和批次统计。"""
    import torch
    from torch.nn import functional as F

    params = model["params"]
    left = prefix_keys(model, split)
    left_set = set(left)
    right = [name for name in params if name not in left_set]
    boundary = forward_prefix(model, images, split)
    received = boundary.detach().clone().requires_grad_(True)
    labels = server_labels.index_select(0, sample_ids)
    logits = forward_suffix(model, received, split)
    loss = F.cross_entropy(logits, labels)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("批次损失非有限，停止本轮训练")

    # 两端分别求导后才进行 SGD，保持前后缀使用同一参数版本。
    server_grad = torch.autograd.grad(loss, [params[k] for k in right] + [received])
    activation_grad = server_grad[-1].detach()
    client_grad = torch.autograd.grad(boundary, [params[k] for k in left], grad_outputs=activation_grad)
    gradients = dict(zip(left, client_grad)) | dict(zip(right, server_grad[:-1]))
    upload_bytes = boundary.numel() * boundary.element_size() + sample_ids.numel() * sample_ids.element_size()
    return gradients, {
        "loss": float(loss.detach()), "correct": int((logits.argmax(1) == labels).sum()),
        "samples": len(labels), "activation_bits": upload_bytes * 8,
        "gradient_bits": activation_grad.numel() * activation_grad.element_size() * 8,
    }


def sgd_step(model: dict, gradients: dict, step: float) -> dict:
    """按式 (19) 构造新参数。各分支可以安全地从同一个聚合模型出发。"""
    import torch
    with torch.no_grad():
        params = {k: (v - step * gradients[k]).requires_grad_(True) for k, v in model["params"].items()}
        finite = torch.stack([torch.isfinite(v).all() for v in params.values()]).all()
    if not bool(finite):
        raise FloatingPointError("SGD 产生非有限参数，停止本轮训练")
    return {"params": params, "buffers": model["buffers"]}


def train_client_epoch(model: dict, indices: list[int], split: int, epoch: int, uid: int,
                       config: dict, read_images, server_labels) -> tuple[dict, dict]:
    """每机对本轮固定样本恰好训练一次。仅在副本上打乱批次，尾批按实际大小计权。"""
    import torch
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], epoch, uid]))
    order = rng.permutation(indices).tolist()
    loss_sum, correct, step_sum, up, down = 0.0, 0, 0.0, 0, 0
    batch_size = config["training"]["batch_size"]
    for offset in range(0, len(order), batch_size):
        batch = order[offset:offset + batch_size]
        sample_ids = torch.tensor(batch, dtype=torch.int64, device=server_labels.device)
        gradients, metrics = split_gradients(model, read_images(batch), sample_ids, server_labels, split)
        # 整轮步长固定，样本量增长只会改变批次数。
        step = config["training"]["epoch_step_size"] * len(batch) / len(order)
        model = sgd_step(model, gradients, step)
        del gradients
        loss_sum += metrics["loss"] * len(batch)
        correct += metrics["correct"]
        step_sum += step
        up += metrics["activation_bits"]
        down += metrics["gradient_bits"]
    return model, {"loss": loss_sum / len(order), "accuracy": correct / len(order),
                   "samples": len(order), "step_sum": step_sum, "activation_bits": up, "gradient_bits": down}


def train_epoch_branches(branches, row: dict, config: dict, read_images, server_labels):
    """逐机训练，校验含样本编号和尾批的实际通信量。"""
    next_branches, metrics = [], []
    expected = row["metrics"]["loads"]
    for uid, model in enumerate(branches):
        state, stats = train_client_epoch(
            model, row["indices"][uid], row["split"][uid], row["epoch"], uid,
            config, read_images, server_labels,
        )
        for key in ("activation_bits", "gradient_bits"):
            if stats[key] != expected[key][uid]:
                raise ValueError(f"第 {row['epoch']} 轮无人机 {uid + 1} 的 {key} 与求解记录不一致")
        next_branches.append(state)
        metrics.append(stats)
    return next_branches, metrics


def aggregate_models(models: list[dict], counts: list[int]) -> dict:
    """式(5)：按 counts 加权平均完整模型，返回新 Model，不修改各分支。

    不同切点只是同一完整参数字典的执行分界，所以可以按同名参数直接平均。
    本研究各机样本数相同，权重退化为 1/N；保留 counts 接口便于核验通用情况。
    BN 统计量冻结且应完全一致，检查通过后共享 buffers，不对计数做浮点平均。
    """
    import torch
    if len(models) != len(counts) or not models or min(counts) <= 0:
        raise ValueError("聚合模型数/权重不合法")
    weights = np.asarray(counts, dtype=float) / sum(counts)
    for m in models[1:]:
        if m["params"].keys() != models[0]["params"].keys():
            raise ValueError("聚合模型结构不一致")
        if m["buffers"] is not models[0]["buffers"] and any(
            not torch.equal(v, m["buffers"][k]) for k, v in models[0]["buffers"].items()
        ):
            raise ValueError("BN 固定统计量不一致")
    with torch.no_grad():
        params = {key: sum(float(w) * m["params"][key] for w, m in zip(weights, models)).detach().requires_grad_(True)
                  for key in models[0]["params"]}
    return {"params": params, "buffers": models[0]["buffers"]}


def evaluate_model(model: dict, indices: list[int], config: dict, read_images, server_labels) -> dict:
    """I/O + 推理：返回 loss/accuracy/macro_f1/confusion；测试集只在任务末调用。"""
    import torch
    from torch.nn import functional as F
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    loss_sum = 0.0
    device = model_device(model)
    with torch.no_grad():
        for offset in range(0, len(indices), config["training"]["batch_size"]):
            ids = indices[offset:offset + config["training"]["batch_size"]]
            x = read_images(ids)
            y = server_labels.index_select(0, torch.tensor(ids, dtype=torch.int64, device=device))
            logits = forward_suffix(model, forward_prefix(model, x, 0), 0)
            batch_loss = F.cross_entropy(logits, y, reduction="sum")
            if not bool(torch.isfinite(batch_loss)):
                raise FloatingPointError("评价损失非有限，模型不可用于评价")
            loss_sum += float(batch_loss)
            for truth, pred in zip(y.cpu().tolist(), logits.argmax(1).cpu().tolist()):
                confusion[truth, pred] += 1
    denominator = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * np.diag(confusion), denominator, out=np.zeros(len(CLASSES)), where=denominator > 0)
    return {"loss": loss_sum / len(indices), "accuracy": float(np.trace(confusion) / len(indices)),
            "macro_f1": float(f1.mean()), "confusion": confusion, "samples": len(indices)}


# 4. 可选的五切点画像复核。正常训练直接读取求解记录。

def profile_split_point(model: dict, config: dict, x: Any, y: Any, split: int) -> dict:
    """计量一个切点的客户端/服务器前后向 FLOPs 以及激活、梯度、前缀位数。"""
    import torch
    from torch.nn import functional as F
    from torch.utils.flop_counter import FlopCounterMode
    left = prefix_keys(model, split)
    left_set = set(left)
    right = [key for key in model["params"] if key not in left_set]
    with FlopCounterMode(display=False) as counter:
        boundary = forward_prefix(model, x, split)
    client_flops = counter.get_total_flops()
    received = boundary.detach().clone().requires_grad_(True)
    with FlopCounterMode(display=False) as counter:
        logits = forward_suffix(model, received, split)
        loss = F.cross_entropy(logits, y)
        gs = torch.autograd.grad(loss, [model["params"][key] for key in right] + [received])
    server_flops = counter.get_total_flops()
    with FlopCounterMode(display=False) as counter:
        torch.autograd.grad(boundary, [model["params"][key] for key in left], grad_outputs=gs[-1])
    client_flops += counter.get_total_flops()
    activation_bits = boundary.numel() * boundary.element_size() * 8
    prefix = [model["params"][key] for key in left]
    return {
        "client_flops": client_flops, "server_flops": server_flops,
        "server_cycles": server_flops * config["server"]["cycles_per_flop"],
        "activation_bits": activation_bits + 64,  # 每个样本附带一个 int64 编号
        "gradient_bits": activation_bits,
        "prefix_bits": sum(t.numel() * t.element_size() * 8 for t in prefix),
    }


def assemble_split_profile(rows: list[dict], config: dict) -> dict:
    """将各切点计量行转为数组，应用硬件周期换算并标记计量边界。"""
    profile = {key: np.array([row[key] for row in rows], dtype=float) for key in rows[0]}
    conversion = np.asarray(config["uav"]["cycles_per_flop"], dtype=float)
    profile["client_cycles"] = (profile["client_flops"] * conversion if conversion.ndim == 0
                                else conversion[:, None] * profile["client_flops"])
    profile["metadata"] = {
        "split_points": list(SPLIT_POINTS),
        "uav_cycles_per_flop": uav_parameter(config, "cycles_per_flop"),
        "method": "supported_operator_FLOPs_times_configured_cycles_per_FLOP",
        "hardware_measured": False, "image_size": config["data"]["image_size"],
        "dtype": "float32", "sample_id_bits": 64, "labels": "server",
        "prefix_payload": "trainable_parameters_only_frozen_BN_predeployed",
        "exclusions": "unsupported operators, optimizer updates, memory/I/O/runtime overhead",
    }
    return profile


def profile_splits(model: dict, config: dict) -> dict:
    """统计五切点前后向 FLOPs 与真实 bit，乘显式硬件系数得到等效周期。

    仅覆盖 FlopCounterMode 支持算子，不含优化器、数据读取、内存搬运及
    未支持算子；结果并非硬件实测，metadata 始终记录此限制。
    """
    import torch
    size, device = config["data"]["image_size"], model_device(model)
    x = torch.linspace(-1, 1, 3 * size * size, device=device).reshape(1, 3, size, size)
    y = torch.zeros(1, dtype=torch.long, device=device)
    rows = [profile_split_point(model, config, x, y, split) for split in SPLIT_POINTS]
    return assemble_split_profile(rows, config)


# 5. 重放、分类评估与实验归档

def checkpoint_payload(model: dict) -> dict:
    """返回 detached CPU 张量字典，供 torch.save；不改变训练状态。"""
    return {group: {k: v.detach().cpu().clone() for k, v in values.items()} for group, values in model.items()}


def clock(device: str) -> float:
    """在计时区间边界等待异步 CUDA 工作，CPU 上只读单调时钟。"""
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)
    return perf_counter()


def check_prefix_sizes(model: dict, profile: dict) -> None:
    """在第一次更新参数前核对五个切点的可训练参数位数。"""
    for col, split in enumerate(SPLIT_POINTS):
        tensors = [model["params"][k] for k in prefix_keys(model, split)]
        bits = sum(t.numel() * t.element_size() * 8 for t in tensors)
        if bits != profile["prefix_bits"][col]:
            raise ValueError(f"P{split} 前缀参数位数与求解画像不符")


def replay_epoch(row, branches, config, read_images, server_labels):
    """只执行记录中的切点和聚合操作。模型时延与能耗原样继承，实测计时另列。"""
    device = config["training"]["device"]
    start = clock(device)
    next_branches, stats = train_epoch_branches(branches, row, config, read_images, server_labels)
    if row["aggregate"]:
        average = aggregate_models(next_branches, [s["samples"] for s in stats])
        next_branches = [average] * len(branches)
    return next_branches, {**row, "train": stats, "training_wall_s": clock(device) - start,
                           "validation": None, "validation_wall_s": 0.0}


def save_models(directory, summary, global_model, best_model, branches) -> None:
    """只保存本次训练产生的权重，求解目录保持只读。"""
    import torch
    if summary["last_aggregation_epoch"]:
        torch.save(checkpoint_payload(global_model), directory / "last_aggregated_model.pt")
        torch.save(checkpoint_payload(best_model), directory / "best_validation_model.pt")
    if not summary["completed"] and summary["epochs_completed"]:
        torch.save({"branches": [checkpoint_payload(m) for m in branches],
                    "epoch": summary["epochs_completed"]}, directory / "partial_branches.pt")


def replay_plan(config, data, profile, rows, base, directory, version):
    """逐轮重放。模拟时间来自输入决策，候选模型只按验证集选取。"""
    device = config["training"]["device"]
    branches = [base] * config["num_uavs"]
    history = []
    global_model = best_model = best_val = best_epoch = failure = None
    with open_dataset(data, device) as (read_images, server_labels):
        for row in rows:
            try:
                updated, record = replay_epoch(row, branches, config, read_images, server_labels)
                if row["aggregate"]:
                    start = clock(device)
                    validation = evaluate_model(updated[0], data["val"], config, read_images, server_labels)
                    record.update(validation=validation, validation_wall_s=clock(device) - start)
                experiment.append_decision(directory, record)
            except (RuntimeError, ValueError, FloatingPointError, OSError, zipfile.BadZipFile) as exc:
                failure = {"epoch": row["epoch"], "reason": "training_error",
                           "type": type(exc).__name__, "message": str(exc)}
                break

            # 只有本轮训练与验证均完成才提交更新。相同准确率保留较早的模型。
            history.append(record)
            branches = updated
            if row["aggregate"]:
                global_model = branches[0]
                if best_val is None or validation["accuracy"] > best_val["accuracy"]:
                    best_model, best_val, best_epoch = global_model, validation, row["epoch"]
            print(f"epoch {row['epoch']}/{len(rows)} D={row['count_per_uav']} "
                  f"split={row['split']} T={row['metrics']['duration_s']:.3f}s "
                  f"train_wall={record['training_wall_s']:.3f}s", file=sys.stderr, flush=True)

        summary = experiment.build_summary(config, data, profile, history, version, failure=failure)
        summary.update(mode="training", best_validation=best_val, best_validation_epoch=best_epoch,
                       test_wall_s=0.0, checkpoint_wall_s=0.0)
        if summary["completed"]:
            # 最后一轮和验证集最优轮若是同一模型，测试只做一次。
            start = clock(device)
            last = evaluate_model(global_model, data["test"], config, read_images, server_labels)
            best = last if best_model is global_model else evaluate_model(
                best_model, data["test"], config, read_images, server_labels
            )
            summary.update(last_aggregated_test=last, best_validation_model_test=best,
                           test_wall_s=clock(device) - start)
    if config["training"]["save_checkpoint"]:
        start = clock(device)
        save_models(directory, summary, global_model, best_model, branches)
        summary["checkpoint_wall_s"] = clock(device) - start
    experiment.save_history_csv(directory, history)
    return summary


def run_training(solve_dir, *, data_root=None, checkpoint=None, device=None,
                 output_root=None, title=None, no_save_checkpoint=False):
    """校验完整求解记录后，向独立目录重放。可覆盖本地路径和设备，保留原始超参数。"""
    started = perf_counter()
    config, data, profile, rows, _, source = experiment.load_solution(Path(solve_dir), data_root=data_root)
    training = config["training"]
    config["output_root"] = str(Path(output_root or ROOT / "output").resolve())
    if no_save_checkpoint:
        training["save_checkpoint"] = False
    if checkpoint is not None:
        training["checkpoint"] = str(Path(checkpoint).resolve())
    elif training["checkpoint"] and not Path(training["checkpoint"]).is_file() and DEFAULT_CHECKPOINT.is_file():
        training["checkpoint"] = str(DEFAULT_CHECKPOINT)

    path = training["checkpoint"]
    if path and not Path(path).is_file():
        raise FileNotFoundError(f"找不到预训练权重 {path}，请用 --checkpoint 指定本机路径")
    expected_hash = source.get("checkpoint_sha256")
    if expected_hash and (not path or experiment.file_sha256(Path(path)) != expected_hash):
        raise ValueError("预训练权重的 SHA-256 与求解时不同，请检查 --checkpoint")

    requested = device or training.get("device", "auto")
    training["device"] = resolve_training_device(requested)
    import torch
    torch.set_num_threads(training["torch_threads"])
    base, provenance = initialize_model(config, require_pretrained=True)
    check_prefix_sizes(base, profile)
    with experiment.experiment_output(config, "train", title=title, source=source) as (directory, metadata):
        metadata.update(training_device_requested=requested, training_device=training["device"])
        if training["device"].startswith("cuda"):
            metadata["gpu"] = torch.cuda.get_device_name(training["device"])
            metadata["cuda_version"] = torch.version.cuda
        print(f"训练设备 {metadata.get('gpu', training['device'])}，输出目录 {directory}",
              file=sys.stderr, flush=True)
        save_json(directory / "data_manifest.json", data)
        save_json(directory / "split_profiles.json", profile)
        save_json(directory / "initialization.json", provenance)
        summary = replay_plan(config, data, profile, rows, base, directory, metadata["code_version"])
        summary.update(initialization=provenance, source=source, wall_s=perf_counter() - started)
        save_json(directory / "summary.json", summary)
        metadata.update(status=summary["status"], epochs_completed=summary["epochs_completed"],
                        epochs_planned=summary["epochs_planned"], failure=summary["failure"])
    return {"output_dir": str(directory.resolve()), "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="读取已完成的 V5 求解目录，重放模型训练与评估")
    parser.add_argument("--solve-dir", required=True, type=Path, help="完整的求解归档目录")
    parser.add_argument("--data-root", help="本机 CBCL 目录，需与求解数据一致")
    parser.add_argument("--checkpoint", help="本机 ResNet-18 初始权重路径")
    parser.add_argument("--device", help="auto、cpu、cuda 或 cuda:N，默认沿用求解配置")
    parser.add_argument("--output-root", type=Path, help="输出父目录，默认 code_v5/output")
    parser.add_argument("--title", help="本次训练的仿真大标题")
    parser.add_argument("--no-save-checkpoint", action="store_true", help="保留评价结果，跳过保存模型权重")
    args = parser.parse_args()
    try:
        result = run_training(**vars(args))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, zipfile.BadZipFile) as exc:
        print(f"训练失败：{exc}", file=sys.stderr)
        return 2
    summary = result["summary"]
    fields = ("status", "epochs_completed", "training_duration_s", "training_wall_s",
              "validation_wall_s", "test_wall_s", "best_validation_epoch", "failure")
    print(json.dumps({"output_dir": result["output_dir"], **{k: summary[k] for k in fields}},
                     default=json_value, ensure_ascii=False, indent=2))
    return 0 if summary["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
