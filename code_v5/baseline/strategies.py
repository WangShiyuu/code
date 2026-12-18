"""V5 四种对照策略，由 solve.py 调用。

策略只给出本轮决策。训练集、时钟推进、实际扣电和归档都由共享流程负责。
首轮选择当前切点，非末次聚合轮预选下一周期切点，其他轮沿用已有切点。
"""
from __future__ import annotations

from itertools import product

import numpy as np

if __package__ and "." in __package__:  # python -m code_v5.solve
    from .. import optimization as opt
    from ..config import SPLIT_POINTS, STRATEGIES, uav_parameter
else:  # python solve.py
    import optimization as opt
    from config import SPLIT_POINTS, STRATEGIES, uav_parameter


BASELINES = tuple(name for name in STRATEGIES if name != "dynamic")
MAX_ATTEMPTS = 2048


def _select_next(epoch: int, config: dict) -> bool:
    """仅中间聚合轮需要下发下一周期的模型前缀。"""
    return epoch % config["training"]["aggregation_period"] == 0 and epoch < config["training"]["epochs"]


def _evaluate(problem, resources, profile, config, status):
    """非优化策略也必须通过原约束审计，返回与连续优化器一致的结果格式。"""
    audit = opt.audit_resources(problem, resources, profile, config)
    ok = audit["ok"]
    return {
        "ok": ok,
        "status": status if ok else f"{status}_infeasible",
        "resources": resources,
        "metrics": opt.evaluate_resources(problem, resources, profile, config) if ok else None,
        "audit": audit,
        "trace": [],
        "wall_s": 0.0,
    }


def _fixed_problem(epoch, count, gain, remaining, config):
    cuts = np.full(config["num_uavs"], config["optimization"]["fixed_split"], dtype=int)
    following = cuts if _select_next(epoch, config) else None
    return opt.make_problem(epoch, count, gain, cuts, following, remaining, config)


def fixed_split(epoch, count, gain, remaining, reference, profile, config):
    """固定所有无人机的切点，每轮优化计算频率、发射功率和双向带宽。"""
    problem = _fixed_problem(epoch, count, gain, remaining, config)
    result = opt.solve_resources(problem, profile, config, reference, retain_feasible=True)
    return problem, result, None


def fixed_split_resources(epoch, count, gain, remaining, profile, config):
    """固定切点和参考资源，作为联合优化的对照。"""
    problem = _fixed_problem(epoch, count, gain, remaining, config)
    result = _evaluate(problem, opt.reference_resources(config), profile, config, "fixed_split_resources")
    return problem, result, None


def _forecast_energy(epoch, count, current, cuts, gain, remaining, resources, profile, config):
    """用已知的各轮样本量和同一预测信道核验一个周期，不改动实际剩余电量。

    首轮预测第 1、2 轮。中间聚合轮还需计入旧切点训练及向新切点的下发。
    固定资源策略按预测总能量排序，随机策略只检查方案是否可行。
    """
    battery = np.array(remaining, dtype=float, copy=True)
    energy = 0.0
    for k, size, active, following in opt.forecast_horizon(epoch, count, current, cuts, config):
        problem = opt.make_problem(k, size, gain, active, following, battery, config)
        if not opt.audit_resources(problem, resources, profile, config)["ok"]:
            return None
        metrics = opt.evaluate_resources(problem, resources, profile, config)
        battery -= metrics["uav_energy_j"]
        energy += metrics["total_energy_j"]
    return energy


def fixed_resources(epoch, count, current, gain, gain_history, remaining, profile, config):
    """固定各机参考资源，按历史信道预测能耗排序，再用当前信道逐个复核。"""
    resources = opt.reference_resources(config)
    if epoch != 1 and not _select_next(epoch, config):
        problem = opt.make_problem(epoch, count, gain, current, None, remaining, config)
        return problem, _evaluate(problem, resources, profile, config, "fixed_resources"), None

    window = config["optimization"]["window_epochs"]
    history = gain_history[-window:]
    window_gain = np.mean(history, axis=0) if len(history) else gain
    ranked = []
    for cuts in product(SPLIT_POINTS, repeat=config["num_uavs"]):
        energy = _forecast_energy(epoch, count, current, cuts, window_gain, remaining,
                                  resources, profile, config)
        if energy is not None:
            # 能耗相同时先沿用上一周期切点，再按字典序选择。
            ranked.append((energy, cuts != tuple(current), cuts))

    ranked.sort()
    selection = {
        "combinations_evaluated": len(SPLIT_POINTS) ** config["num_uavs"],
        "feasible_combinations": len(ranked),
        "window_gain": window_gain,
        "candidates": [cuts for _, _, cuts in ranked],
        "forecast_energy_j": [energy for energy, _, _ in ranked],
        "current_candidates_checked": 0,
    }
    for attempt, (_, _, cuts) in enumerate(ranked, start=1):
        active, following = (cuts, None) if epoch == 1 else (current, cuts)
        problem = opt.make_problem(epoch, count, gain, active, following, remaining, config)
        solution = _evaluate(problem, resources, profile, config, "fixed_resources")
        selection["current_candidates_checked"] = attempt
        if solution["ok"]:
            selection.update(ok=True, status="fixed_resources")
            return problem, solution, selection

    reason = "fixed_resources_current_infeasible" if ranked else "fixed_resources_window_infeasible"
    selection.update(ok=False, status=reason)
    return None, None, selection


def _draw_resources(rng, frequency_cap, power_cap, radio):
    """频率取上限的 50%–100%，功率取 10%–100%，上下行各独立分配全部带宽。"""
    n = len(frequency_cap)
    concentration = np.ones(n)
    return {
        "frequency_hz": frequency_cap * rng.uniform(0.5, 1.0, n),
        "power_w": power_cap * rng.uniform(0.1, 1.0, n),
        "up_hz": radio["total_up_hz"] * rng.dirichlet(concentration),
        "down_hz": radio["total_down_hz"] * rng.dirichlet(concentration),
    }


def random_split_resources(epoch, count, current, gain, remaining, profile, config, rng):
    """每轮重新抽资源，只在周期边界抽切点，采用首个可行方案，不按能耗择优。"""
    frequency_cap = opt.maximum_frequency(config)
    power_cap = uav_parameter(config, "power_max_w")
    choosing = epoch == 1 or _select_next(epoch, config)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        cuts = rng.choice(SPLIT_POINTS, size=len(current)) if choosing else None
        resources = _draw_resources(rng, frequency_cap, power_cap, config["radio"])
        if choosing:
            # 预测只使用当前信道。预测中的资源不锁定未来轮次。
            predicted = _forecast_energy(epoch, count, current, cuts, gain, remaining,
                                         resources, profile, config)
            if predicted is None:
                continue
        active, following = (cuts, None) if epoch == 1 else (current, cuts)
        problem = opt.make_problem(epoch, count, gain, active, following, remaining, config)
        result = _evaluate(problem, resources, profile, config, "random_feasible")
        if result["ok"]:
            return problem, result, {"ok": True, "status": "random_feasible", "proposals": attempt}

    return None, None, {"ok": False, "status": "random_feasible_sample_not_found", "proposals": MAX_ATTEMPTS}


def choose_epoch(strategy: str, epoch: int, count: int, current: np.ndarray, gain: np.ndarray,
                 gain_history: list[np.ndarray], remaining: np.ndarray, reference: dict,
                 profile: dict, config: dict, rng: np.random.Generator):
    """返回本轮切点、问题、可行解、求解记录、选择记录。失败时解为 None。

    rng 由调用方在同一轮次序列中持续持有，与数据划分及训练的随机数流隔离。
    """
    if strategy == "fixed_split":
        decision = fixed_split(epoch, count, gain, remaining, reference, profile, config)
    elif strategy == "fixed_split_resources":
        decision = fixed_split_resources(epoch, count, gain, remaining, profile, config)
    elif strategy == "fixed_resources":
        decision = fixed_resources(epoch, count, current, gain, gain_history, remaining, profile, config)
    elif strategy == "random_split_resources":
        decision = random_split_resources(epoch, count, current, gain, remaining, profile, config, rng)
    else:
        raise ValueError(f"未知基线 {strategy!r}，可选 {BASELINES}")

    problem, result, selection = decision
    if result is None:
        return current, None, None, [], selection
    attempts = [{"split": problem["split"], "next_split": problem["next_split"], "solve": result}]
    if not result["ok"]:
        return current, problem, None, attempts, {"ok": False, "status": result["status"]}
    return problem["split"], problem, result, attempts, selection
