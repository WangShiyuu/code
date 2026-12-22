"""V5 参数入口。直接修改 default_config，或用 --config 指定局部 JSON 覆盖。"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = ROOT.parents[1] / "DataSet" / "CBCL StreetScenes"
DEFAULT_CHECKPOINT = ROOT.parent / "code_v2" / "resnet18-f37072fd.pth"
CLASSES = ["bicycle", "building", "car", "pedestrian", "road", "sidewalk", "sky", "store", "tree"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BLOCKS = [(64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1),
          (128, 256, 2), (256, 256, 1), (256, 512, 2), (512, 512, 1)]

BLOCKS_PER_GROUP = 2
SPLIT_POINTS = tuple(range(0, len(BLOCKS) + 1, BLOCKS_PER_GROUP))


def validate_split_point(split: int) -> None:
    """切点沿用客户端残差块数编号，只允许整组边界。"""
    if isinstance(split, bool) or not isinstance(split, (int, np.integer)) or split not in SPLIT_POINTS:
        raise ValueError(f"split 必须是组边界 {SPLIT_POINTS} 之一，收到 {split}")


def uav_parameter(config: dict, key: str) -> np.ndarray:
    """将共享标量或逐机列表统一为长度 N 的只读数值视图。"""
    return np.broadcast_to(np.asarray(config["uav"][key], dtype=float), (config["num_uavs"],))


STRATEGIES = ("dynamic", "fixed_split", "fixed_resources", "fixed_split_resources", "random_split_resources")


def default_config() -> dict:
    """四机主实验。所有计数均按单机定义，能源用 J，时间用 s，功率用 W。"""
    config = {
        "seed": 43,
        "num_uavs": 4,
        "output_root": str(ROOT / "output"),
        # 先按场景分开训练、验证和测试，再按统一顺序给每架无人机分配样本。
        # min_ready_per_epoch 是完成服务器标注后的保守新增量，不是训练集增量。
        "data": {
            "kind": "cbcl", "root": str(DEFAULT_DATA_ROOT),
            "image_size": 64, "val_fraction": 0.1, "test_fraction": 0.1,
            "partition": "iid", "dirichlet_alpha": 0.5, "samples_per_uav": None,
            "initial_samples_per_uav": 500, "initial_buffer": 20,
            "min_ready_per_epoch": 15, "samples_per_epoch": 10,
        },
        "training": {
            "epochs": 100, "aggregation_period": 2, "batch_size": 32, "epoch_step_size": 0.01,
            "device": "auto", "torch_threads": 4, "save_checkpoint": True,
            "checkpoint": str(DEFAULT_CHECKPOINT),
            "allow_random_init": False,
        },
        # 经验轮数为默认值。仅当有效界已验证时才允许理论预算自动决定轮数。
        "budget": {"mode": "empirical", "A_bar": 3.85, "C_bar": 0.0115,
                   "epsilon": 0.05, "effective_bound_verified": False},
        "task": {"epoch_deadline_s": 40.0, "fixed_energy_j": 0.0},
        "trajectory": {
            "kind": "serpentine_equal", "region_size_m": 1000.0, "center_xy_m": [0.0, 0.0],
            "scan_rows": 6, "edge_margin_m": 10.0, "cross_margin_m": 40.0,
            "turn_radius_m": 10.0, "turn_speed_m_s": 1.0, "speed_m_s": 2.0,
            "tangential_acceleration_m_s2": 2.0, "phase_offsets_fraction": [0.0, 0.25, 0.5, 0.75],
            "server_xyz_m": [0.0, 0.0, 0.0], "altitude_m": 100.0,
            "radius_min_m": 250.0, "radius_max_m": 450.0, "center_offset_m": 150.0,
        },
        "channel": {"los_a": 9.61, "los_b": 0.16, "beta_l": 1e-4, "beta_n": 1e-6,
                    "alpha_l": 2.0, "alpha_n": 2.5, "noise_psd_w_hz": 3.981e-21},
        "radio": {"total_up_hz": 20e6, "total_down_hz": 20e6},
        # 仅需配置有效吞吐量和最大功率。归一化满频 1 GHz，周期系数由二者推导。
        "uav": {
            "effective_gflops": [150, 200, 300, 400],
            "compute_power_max_w": [15.0, 20.0, 25.0, 30.0],
            "power_max_w": [0.45, 0.48, 0.52, 0.55],
            "energy_cap_j": [350.0, 240.0, 110.0, 115.0],
        },
        # 四条并行分支均分服务器有效吞吐量，单分支等效 3 GHz、100 W。
        "server": {"effective_tflops": 10.4, "frequency_hz": 3e9, "kappa": 100 / (3e9)**3,
                   "downlink_power_w": 2.0, "aggregation_time_s": 0.01, "aggregation_energy_j": 0.1},
        "reference": {"frequency_fraction": 1.0, "power_fraction": 1.0},
        "optimization": {
            "strategy": "dynamic", "fixed_split": 4, "split_objective": "optimized_window",
            "split_workers": 6, "reference_recovery": "rebuild", "window_epochs": 5,
            "max_iterations": 50, "relative_tolerance": 1e-5, "feasibility_tolerance": 2e-6,
            "positive_floor": 1e-5, "solver": "CLARABEL",
        },
    }
    return validate_config(config)


def epoch_count(config: dict, epoch: int) -> int:
    """每机在第 k 轮使用同一序列的前 D_k 个样本，k 从 1 开始。"""
    if not 1 <= epoch <= config["training"]["epochs"]:
        raise ValueError(f"轮次越界: {epoch}")
    d = config["data"]
    return d["initial_samples_per_uav"] + (epoch - 1) * d["samples_per_epoch"]


def ready_count(config: dict, epoch: int) -> int:
    """本轮开始时，保证已完成标注的累计样本数下界。"""
    d = config["data"]
    return d["initial_samples_per_uav"] + d["initial_buffer"] + (epoch - 1) * d["min_ready_per_epoch"]


def merge_config(base: dict, updates: dict) -> dict:
    """仅允许覆盖已知参数，防止拼写错误被忽略。"""
    if not isinstance(updates, dict):
        raise ValueError("参数分组必须是 JSON 对象")
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if key not in base:
            raise ValueError(f"未知配置字段: {key}")
        result[key] = merge_config(base[key], value) if isinstance(base[key], dict) else copy.deepcopy(value)
    return result


def training_budget(config: dict) -> dict:
    """按式(23)返回条件性轮数与实际轮数；经验预算不宣称理论保证。"""
    b, k = config["budget"], config["training"]["aggregation_period"]
    gap = b["epsilon"] - b["C_bar"]
    if gap <= 0 or b["A_bar"] < 0 or b["C_bar"] < 0:
        raise ValueError("预算要求 A_bar>=0、0<=C_bar<epsilon")
    ratio = b["A_bar"] / (k * gap)
    conditional = k * max(1, math.ceil(ratio - 1e-12 * max(1, abs(ratio))))
    if b["mode"] == "theoretical" and not b["effective_bound_verified"]:
        raise ValueError("尚未验证 epoch 级有效界，只能使用 empirical 预算")
    actual = conditional if b["mode"] == "theoretical" else config["training"]["epochs"]
    return {"epochs": actual, "aggregations": actual // k, "conditional_epochs": conditional,
            "mode": b["mode"], "effective_bound_verified": b["effective_bound_verified"]}


def require_positive(x, name, integer=False):
    """校验单个有限正数；integer=True 时同时要求整数。"""
    try:
        finite = math.isfinite(x)
    except (TypeError, OverflowError):
        finite = False
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not finite or x <= 0:
        raise ValueError(f"{name} 必须为有限正数")
    if integer and not isinstance(x, int):
        raise ValueError(f"{name} 必须为整数")


def validate_training_device(device: str) -> None:
    """校验设备字符串格式，具体设备由运行环境检查。"""
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError(f"无效的 training.device {device!r}；请使用 auto、cpu、cuda 或 cuda:N")


def validate_training_config(c: dict):
    """校验机器数量、种子和训练预算，并更新副本中的实际轮数。"""
    require_positive(c["num_uavs"], "num_uavs", True)
    if isinstance(c["seed"], bool) or not isinstance(c["seed"], int) or c["seed"] < 0:
        raise ValueError("seed 必须为非负整数")
    for key in ("epochs", "batch_size", "torch_threads"):
        require_positive(c["training"][key], key, True)
    validate_training_device(c["training"].setdefault("device", "cpu"))
    if type(c["training"]["aggregation_period"]) is not int or c["training"]["aggregation_period"] != 2 or c["training"]["epochs"] % 2:
        raise ValueError("本研究 K=2，epochs 必须是正偶数")
    require_positive(c["training"]["epoch_step_size"], "epoch_step_size")
    if c["budget"]["mode"] not in ("empirical", "theoretical"):
        raise ValueError("budget.mode 必须是 empirical/theoretical")
    for name in ("save_checkpoint", "allow_random_init"):
        if not isinstance(c["training"][name], bool):
            raise ValueError(f"{name} 必须为布尔值")
    if not isinstance(c["budget"]["effective_bound_verified"], bool):
        raise ValueError("effective_bound_verified 必须为布尔值")
    c["training"]["epochs"] = training_budget(c)["epochs"]


def resolve_training_device(device: str) -> str:
    """在执行计算前解析本机设备，固定 CUDA 设备编号。"""
    validate_training_device(device)
    if device == "cpu":
        return device

    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise RuntimeError("当前 Python 环境未安装 PyTorch，请使用安装了 PyTorch 的环境运行。") from exc

    if not torch.cuda.is_available():
        if device == "auto":
            return "cpu"
        raise RuntimeError(f"请求了 {device}，但当前 PyTorch ({torch.__version__}) 无法使用 CUDA。"
                           "请检查 GPU 驱动和 PyTorch 构建，或使用 --device cpu / --device auto。")
    count = torch.cuda.device_count()
    index = int(device.removeprefix("cuda:")) if device.startswith("cuda:") else torch.cuda.current_device()
    if not 0 <= index < count:
        raise ValueError(f"请求了 {device}，但当前 PyTorch 只检测到 {count} 个 CUDA 设备。"
                         "请使用有效编号，或使用 --device auto。")
    return f"cuda:{index}"


def validate_data_config(c: dict):
    """保证供给约束与数据集划分可行，真实容量在读取数据后复核。"""
    d = c["data"]
    if d["kind"] != "cbcl" or d["partition"] not in ("iid", "dirichlet"):
        raise ValueError("仅支持 CBCL，划分方式为 iid 或 dirichlet")
    if d["image_size"] != 64 or not isinstance(d["image_size"], int):
        raise ValueError("当前 ResNet-18 切点负载对应 64×64 输入。更改尺寸需要重新测量负载。")
    for key in ("initial_samples_per_uav", "min_ready_per_epoch", "samples_per_epoch"):
        require_positive(d[key], key, True)
    if type(d["initial_buffer"]) is not int or d["initial_buffer"] < 0:
        raise ValueError("initial_buffer 必须为非负整数")
    if d["samples_per_epoch"] >= d["min_ready_per_epoch"]:
        raise ValueError("每轮训练增量 samples_per_epoch 必须严格小于 min_ready_per_epoch")
    if d["samples_per_uav"] is not None:
        require_positive(d["samples_per_uav"], "samples_per_uav", True)
        if d["samples_per_uav"] < ready_count(c, c["training"]["epochs"]):
            raise ValueError("每机数据容量不足以满足预存量和各轮最低就绪量")
    for key in ("dirichlet_alpha", "val_fraction", "test_fraction"):
        require_positive(d[key], key)
    if d["val_fraction"] + d["test_fraction"] >= 1:
        raise ValueError("验证与测试比例之和必须小于 1")


def validate_hardware_config(c: dict):
    """校验硬件、通信和任务的物理边界。"""
    for group in ("uav", "radio", "channel"):
        for key, val in c[group].items():
            if group == "uav" and isinstance(val, list):
                if len(val) != c["num_uavs"]:
                    raise ValueError(f"uav.{key} 数组长度必须为 N")
                for v in val:
                    require_positive(v, f"uav.{key}")
            else:
                require_positive(val, key)
    for key, val in c["server"].items():
        if key in ("aggregation_time_s", "aggregation_energy_j"):
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{key} 必须非负")
        else:
            require_positive(val, key)
    task = c["task"]
    require_positive(task["epoch_deadline_s"], "epoch_deadline_s")
    if not math.isfinite(task["fixed_energy_j"]) or task["fixed_energy_j"] < 0:
        raise ValueError("fixed_energy_j 必须非负")


def require_finite_vector(values, length: int, name: str):
    """校验有限坐标/相位向量；拒绝 bool、字符串及嵌套形状。"""
    if not isinstance(values, (list, tuple, np.ndarray)) or np.shape(values) != (length,):
        raise ValueError(f"{name} 必须为长度 {length} 的有限数值向量")
    for value in values:
        try:
            finite = math.isfinite(value)
        except (TypeError, OverflowError):
            finite = False
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not finite:
            raise ValueError(f"{name} 必须为长度 {length} 的有限数值向量")


def validate_serpentine_trajectory(t: dict, num_uavs: int):
    """校验四机等长蛇形的圆角空间和每条直段达到巡航速度所需的加减速距离。"""
    if num_uavs != 4:
        raise ValueError("serpentine_equal 轨迹要求 num_uavs=4")
    require_finite_vector(t["center_xy_m"], 2, "center_xy_m")
    require_finite_vector(t["phase_offsets_fraction"], 4, "phase_offsets_fraction")
    if any(value < 0 or value >= 1 for value in t["phase_offsets_fraction"]):
        raise ValueError("phase_offsets_fraction 必须属于 [0,1)")
    for key in ("region_size_m", "scan_rows", "turn_radius_m", "turn_speed_m_s",
                "tangential_acceleration_m_s2"):
        require_positive(t[key], key, key == "scan_rows")
    if t["scan_rows"] < 2 or t["scan_rows"] % 2:
        raise ValueError("scan_rows 必须为不小于 2 的正偶数，才能闭合蛇形回路")
    for key in ("edge_margin_m", "cross_margin_m"):
        value = t[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} 必须为有限非负数")
    if t["turn_speed_m_s"] > t["speed_m_s"]:
        raise ValueError("turn_speed_m_s 不能大于 speed_m_s")
    half = t["region_size_m"] / 2
    spacing = (half - 2 * t["cross_margin_m"]) / (t["scan_rows"] - 1)
    radius = t["turn_radius_m"]
    straight_lengths = (half - 2 * t["edge_margin_m"] - 2 * radius,
                        spacing - 2 * radius,
                        half - 2 * t["cross_margin_m"] - 2 * radius)
    if min(straight_lengths) <= 0:
        raise ValueError("蛇形轨迹的圆角裁剪后直段必须为正；请调整区域、边距、行数或转弯半径")
    speed, turn_speed = t["speed_m_s"], t["turn_speed_m_s"]
    acceleration_distance = (0.0 if speed == turn_speed else
                             (speed - turn_speed) * (speed + turn_speed) / t["tangential_acceleration_m_s2"])
    if not math.isfinite(acceleration_distance) or min(straight_lengths) < acceleration_distance:
        raise ValueError("蛇形直段不足以按 tangential_acceleration_m_s2 加速至巡航速度再减速至转弯速度")


def validate_trajectory_config(c: dict):
    """校验轨迹种类、有限空间坐标、高度，以及对应路径的物理可行性。"""
    t = c["trajectory"]
    kind = t.setdefault("kind", "circle")
    if kind not in ("circle", "serpentine_equal"):
        raise ValueError("trajectory.kind 必须为 circle/serpentine_equal")
    require_finite_vector(t["server_xyz_m"], 3, "server_xyz_m")
    altitude = t["altitude_m"]
    if isinstance(altitude, bool) or not isinstance(altitude, (int, float)) or not math.isfinite(altitude):
        raise ValueError("altitude_m 必须为有限数值")
    if altitude <= t["server_xyz_m"][2]:
        raise ValueError("UAV 必须高于地面服务器")
    require_positive(t["speed_m_s"], "speed_m_s")
    if kind == "serpentine_equal":
        validate_serpentine_trajectory(t, c["num_uavs"])
    else:
        for key in ("radius_min_m", "radius_max_m"):
            require_positive(t[key], key)
        offset = t["center_offset_m"]
        if (t["radius_max_m"] < t["radius_min_m"] or isinstance(offset, bool)
                or not isinstance(offset, (int, float)) or not math.isfinite(offset)):
            raise ValueError("轨迹半径/中心偏移不合法")


def validate_optimization_config(c: dict):
    """校验优化策略、切点、容差和参考资源比例。"""
    o = c["optimization"]
    o.setdefault("split_objective", "reference_score")
    o.setdefault("split_workers", 1)
    require_positive(o["split_workers"], "split_workers", True)
    if o["split_objective"] not in ("reference_score", "optimized_window"):
        raise ValueError("split_objective 必须为 reference_score/optimized_window")
    if o["strategy"] not in STRATEGIES:
        raise ValueError("未知 strategy")
    if o["reference_recovery"] not in ("none", "rebuild"):
        raise ValueError("reference_recovery 必须为 none/rebuild")
    if o["solver"] != "CLARABEL":
        raise ValueError("V5 使用 CLARABEL 求解")
    validate_split_point(o["fixed_split"])
    for key in ("window_epochs", "max_iterations"):
        require_positive(o[key], key, True)
    for key in ("relative_tolerance", "feasibility_tolerance", "positive_floor"):
        require_positive(o[key], key)
    if o["positive_floor"] * c["num_uavs"] >= 1:
        raise ValueError("数值正下界过大，无法分配带宽")
    for v in c["reference"].values():
        if not 0 < v <= 1:
            raise ValueError("参考资源比例必须属于 (0,1]")


def validate_config(config: dict) -> dict:
    """统一计算硬件系数，加载已归档参数时也复核各项约束。"""
    c = copy.deepcopy(config)
    validate_training_config(c)
    validate_data_config(c)
    validate_hardware_config(c)
    validate_trajectory_config(c)
    validate_optimization_config(c)
    # P_c = κ f³，ρ 的单位是 cycle/FLOP，满频有效算力为 f_max / ρ。
    f_max = 1e9
    c["uav"]["kappa"] = (uav_parameter(c, "compute_power_max_w") / f_max**3).tolist()
    c["uav"]["cycles_per_flop"] = (f_max / (1e9 * uav_parameter(c, "effective_gflops"))).tolist()
    server = c["server"]
    server["cycles_per_flop"] = server["frequency_hz"] * c["num_uavs"] / (1e12 * server["effective_tflops"])
    return c


def load_config(path: str | Path | None = None, updates: dict | None = None) -> dict:
    """优先级为命令行、JSON、默认值。JSON 内的相对路径以 JSON 所在目录为准。"""
    c = default_config()
    if path:
        source = Path(path).resolve()
        value = json.loads(source.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError("配置文件须包含 JSON 对象")
        # 允许重新加载 V5 输出的 config.json，派生系数始终按输入重新计算。
        for group, key in (("uav", "kappa"), ("uav", "cycles_per_flop"), ("server", "cycles_per_flop")):
            if isinstance(value.get(group), dict):
                value[group].pop(key, None)
        c = merge_config(c, value)
        for group, key in ((c["data"], "root"), (c["training"], "checkpoint"), (c, "output_root")):
            if group[key]:
                group[key] = str((source.parent / Path(group[key]).expanduser()).resolve())
    return validate_config(merge_config(c, updates or {}))


def json_value(value: Any) -> Any:
    """将数值容器转为严格 JSON 数据；Tensor 由 checkpoint 接口单独保存。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"不能写入 JSON: {type(value)}")


def save_json(path: str | Path, value: Any) -> None:
    """I/O：原子替换单个 JSON 文件，拒绝 NaN/Infinity。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_value,
                               allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(p)
