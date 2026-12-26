
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from algorithm.DDQN import DoubleQLAgent
from algorithm.service_plan import EMPTY_BITS, FORCE_UPLOAD_BUFFER_RATIO, ParallelServicePlan
from .gnn_matching import GNNMatcher
from algorithm.trigger_ddqn import TriggerDDQN

from env.config import (
    GD_TX_POWER_W,
    MAX_DATA_RATE,
    MAX_SUBCHANNELS,
    MIN_DATA_RATE,
    NOISE_POWER_DENSITY,
    R_MIN_BPS,
    TOTAL_BANDWIDTH_HZ,
    slot_duration,
    SEED,
    M,
    T,
    lambda_weight,
    BS_POSITION,
    N,
)

from env.entities.BS import BaseStation
from env.utils.mission import delivery_metrics, effective_gd_data_rate_bps, set_delivery_capacity
from env.entities.ground_user import GroundUser
from env.entities.uav import Drone
from env.utils.comm_utils import (
    is_within_range,
    calculate_distance,
    calculate_jain_index,
    calculate_a2g_path_loss,
    calculate_a2g_rate,
    calculate_a2a_path_loss,
    calculate_a2a_rate,
)
from env.utils.sca_main import sca_optimize_uav

random.seed(SEED)
np.random.seed(SEED)
ENABLE_PLOTS = True
fairness_metric = "range"
B_SCA = TOTAL_BANDWIDTH_HZ
P_TX_SCA = GD_TX_POWER_W
SIGMA_SQ_SCA = NOISE_POWER_DENSITY
M_SCA = MAX_SUBCHANNELS
A_SCA = 4.8
B_ENV_SCA = 0.1
FC_SCA = 2e9
XI_LOS_SCA = 1.26
XI_NLOS_SCA = 20.0
SCA_PARAMS = (B_SCA, P_TX_SCA, SIGMA_SQ_SCA, M_SCA,
              A_SCA, B_ENV_SCA, FC_SCA, XI_LOS_SCA, XI_NLOS_SCA)

SCA_BOUNDS = [(0.0, 2000.0), (0.0, 2000.0)]

LOCAL_CLUSTER_RADIUS = 216.0
LAMBDA_MAT = 0.6
LAMBDA_CTRL = 0.6
TRIGGER_DDQN_MIN_REMATCH_INTERVAL = 5
DEFAULT_TRAIN_EPOCHS = 300


def find_instance_paths(instance_root):
    paths = []
    for root, _, files in os.walk(instance_root):
        if "parameters.json" in files:
            paths.append(os.path.join(root, "parameters.json"))
    paths.sort()
    return paths


def load_instance(instance_json_path: str) -> dict:
    with open(instance_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_instance_globals(inst: dict) -> None:
    global slot_duration, T, M, N, BS_POSITION, lambda_weight, theta_tr, use_trigger_ddqn, trigger_interval
    global fairness_metric
    metric = inst.get("fairness_metric", "range")
    if metric not in {"jain", "range"}:
        raise ValueError(f"Unknown fairness metric: {metric}")
    fairness_metric = metric
    slot_duration = int(inst["slot_duration"])
    T = int(inst["T"])
    M = int(inst["M"])
    N = int(inst["N"])
    BS_POSITION = tuple(inst["BS_POSITION"])
    lambda_weight = float(inst["lambda_weight"])
    theta_tr = 15
    use_trigger_ddqn = int(inst.get("use_trigger_ddqn", 1))
    trigger_interval = int(inst.get("trigger_interval", 0))


def init_environment(inst=None):
    bs = BaseStation(bs_id=1, position=BS_POSITION)

    initial_positions = [
        (500, 500, 50),
        (1500, 500, 50),
        (500, 1500, 50),
        (1500, 1500, 50),
        (1000, 1000, 50),
        (0, 0, 0)
    ]

    assert N <= len(initial_positions), "UAV_NUM 超过可用初始位置数量"

    drones = []
    for i, pos in enumerate(initial_positions[:N]):
        drones.append(Drone(drone_id=i + 1, position=pos))

    ground_users = []

    if inst is not None and "gd_data" in inst:
        for item in inst["gd_data"]:
            x, y, _ = item["location"]
            gu = GroundUser(user_id=int(item["id"]), position=(x, y, 0), bs=bs)
            gu.data_rate = effective_gd_data_rate_bps(item, slot_duration)
            ground_users.append(gu)
    else:
        grid_points = [(x, y) for x in range(1, 2001, 1) for y in range(1, 2001, 1)]
        selected_points = random.sample(grid_points, M)
        for i, (x, y) in enumerate(selected_points):
            position = (x, y, 0)
            data_rate_bps = random.uniform(MIN_DATA_RATE, MAX_DATA_RATE)
            ground_users.append(
                GroundUser(user_id=i + 1, position=position, data_rate=data_rate_bps, bs=bs)
            )

    set_delivery_capacity(bs, len(drones), T * slot_duration)
    gen_per_gu_total = {gu.user_id: gu.data_rate * slot_duration * T for gu in ground_users}
    denom_total_per_gu = gen_per_gu_total
    total_denom = sum(denom_total_per_gu.values())
    bs.denom_total_per_gu = denom_total_per_gu
    bs.total_denom = total_denom

    bs.served_threshold = 0.10

    return bs, drones, ground_users, denom_total_per_gu, total_denom


def compute_objective(bs, ground_users, denom_total_per_gu, total_denom):
    total_collected = sum(bs.collected_data.values())
    C_S = total_collected / total_denom if total_denom > 0 else 0.0

    fracs = []
    for gu in ground_users:
        denom_i = denom_total_per_gu[gu.user_id]
        ci = bs.collected_data.get(gu.user_id, 0.0) / max(denom_i, 1e-12) if denom_i > 0 else 0.0
        ci = min(1.0, max(0.0, ci))
        fracs.append(ci)

    gap = (max(fracs) - min(fracs)) if fracs else 0.0
    if fairness_metric == "range":
        F_S = 1.0 - gap
    elif fracs:
        s = sum(fracs)
        s2 = sum(i*i for i in fracs)
        F_S = s * s / (M * s2) if s2 > 0 else 1.0
    else:
        F_S = 1.0
    obj = lambda_weight * C_S + (1.0 - lambda_weight) * F_S
    return obj, C_S, F_S, gap


def _training_value(bs, users, denominators, total):
    if not bs.collected_data:
        return 0.
    return compute_objective(bs, users, denominators, total)[0]


def compute_matching_reward(delta_obj, action, lambda_mat=LAMBDA_MAT):
    return float(delta_obj) - float(lambda_mat) * float(action)


def compute_priority_reward(delta_obj):
    return float(delta_obj)


def compute_control_reward(delta_obj, throughput, max_throughput, lambda_ctrl=LAMBDA_CTRL):
    throughput_ratio = float(throughput) / float(max_throughput) if max_throughput > 0 else 0.0
    return float(lambda_ctrl) * float(delta_obj) + (1.0 - float(lambda_ctrl)) * throughput_ratio


def compute_control_rewards(delta_obj, throughput_by_drone, lambda_ctrl=LAMBDA_CTRL):
    max_throughput = max(throughput_by_drone.values(), default=0.0)
    return {
        drone_id: compute_control_reward(delta_obj, throughput, max_throughput, lambda_ctrl)
        for drone_id, throughput in throughput_by_drone.items()
    }


CTRL_ACTIONS = {
    0: ("BS", "flying"),
    1: ("BS", "uploading"),
    2: ("GD", "flying"),
    3: ("GD", "collecting"),
}

def describe_control_action(action_idx):
    target_type, motion = CTRL_ACTIONS.get(int(action_idx), ("BS", "uploading"))
    return f"<{target_type},{motion}>"

def valid_control_actions(macro_target, bs):
    if macro_target == bs:
        return [0, 1]
    if isinstance(macro_target, GroundUser):
        return [0, 1, 2, 3]
    return [0, 1]

def select_dumcm_action(agent, state, macro_target, bs, buffer_ratio, epsilon=None, has_payload=False,
                        *, decision_counts=None):
    if getattr(bs, "service_plan", None) is not None:
        valid_actions = np.flatnonzero(state[20:24]).tolist()
    else:
        valid_actions = valid_control_actions(macro_target, bs)
        if has_payload and buffer_ratio >= FORCE_UPLOAD_BUFFER_RATIO:
            valid_actions = [1]
    if len(valid_actions) == 1:
        if decision_counts is not None:
            decision_counts["forced_upload" if valid_actions[0] < 2 else "assigned_collection"] += 1
        return valid_actions[0]
    if decision_counts is not None:
        decision_counts["ddqn"] += 1
    return agent.select_action(state, epsilon=epsilon, valid_actions=valid_actions)


def estimate_flight_time(start_pos, end_pos, drone):
    x, y, z = start_pos
    x2, y2, z2 = end_pos
    cruise_z = float(getattr(drone, "flight_altitude", z))
    horizontal_speed = max(float(getattr(drone, "max_speed", 1.0)), 1e-9)
    vertical_speed = max(float(getattr(drone, "vertical_speed", 1.0)), 1e-9)
    ascent = (max(cruise_z - z, 0.0) + max(z2 - cruise_z, 0.0)) / vertical_speed
    descent = (max(z - cruise_z, 0.0) + max(cruise_z - z2, 0.0)) / vertical_speed
    horizontal = math.sqrt((x - x2) ** 2 + (y - y2) ** 2) / horizontal_speed
    return ascent + descent + horizontal

def bs_upload_entry_point(drone, bs, margin=0.95):
    distance = calculate_distance(drone.position, bs.position)
    if distance <= bs.comm_range:
        return drone.position
    if distance <= 1e-9:
        return bs.position
    bx, by, bz = bs.position
    dx, dy, dz = drone.position
    target_distance = max(1.0, float(bs.comm_range) * float(margin))
    ratio = min(1.0, target_distance / distance)
    return (
        bx + (dx - bx) * ratio,
        by + (dy - by) * ratio,
        bz + (dz - bz) * ratio,
    )

def _pos_tuple(pos):
    return tuple(float(v) for v in pos)

def _append_subplan(subplans, phase, start_pos, end_pos, working_object, duration, data_amount=0.0):
    if subplans is None:
        return
    duration = float(max(duration, 0.0))
    if duration <= 1e-9:
        return
    subplans.append({
        "phase": phase,
        "from": _pos_tuple(start_pos),
        "to": _pos_tuple(end_pos),
        "object": working_object,
        "duration": duration,
        "data_amount": float(abs(data_amount)),
    })

def _estimate_upload_time(drone, bs):
    if drone.current_buffer <= 0 or not is_within_range(drone.position, bs.position, bs.comm_range):
        return 0.0
    path_loss = calculate_a2a_path_loss(drone.position, bs.position)
    rate = calculate_a2a_rate(path_loss)
    if rate < R_MIN_BPS:
        return 0.0
    return float(drone.current_buffer) / max(rate, 1e-12)

def _estimate_collect_time(drone, gu):
    if drone.current_buffer >= drone.buffer_capacity:
        return 0.0
    if gu.current_buffer <= 0:
        return 0.0
    if not is_within_range(drone.position, gu.position, min(drone.comm_range, gu.comm_range)):
        return 0.0
    path_loss = calculate_a2g_path_loss(drone.position, gu.position)
    rate = calculate_a2g_rate(path_loss)
    if rate < R_MIN_BPS:
        return 0.0
    data_amount = min(gu.current_buffer, drone.buffer_capacity - drone.current_buffer)
    return float(data_amount) / max(rate, 1e-12)

def _run_upload_subplan(drone, bs, time_left, subplans):
    if time_left <= 1e-9:
        return 0.0, 0.0
    needed = _estimate_upload_time(drone, bs)
    if needed <= 1e-9:
        return 0.0, 0.0
    duration = min(time_left, needed)
    start = drone.position
    uploaded = drone.offload_data(bs, duration) or 0.0
    _append_subplan(subplans, "uploading", start, drone.position, "BS", duration, uploaded)
    return float(uploaded), duration

def _run_collecting_subplan(drone, cluster_gus, bs, time_left, subplans):
    if time_left <= 1e-9:
        return 0.0, 0.0
    start = drone.position
    collected_total = 0.0
    used_time = 0.0
    plan = getattr(bs, "service_plan", None)
    served_ids = [] if subplans is not None else None
    for gu in cluster_gus:
        if time_left <= 1e-9:
            break
        if plan is not None and (gu.user_id in plan.busy_users or
                                 plan.level[gu.user_id] > plan.level[cluster_gus[0].user_id]):
            continue
        needed = _estimate_collect_time(drone, gu)
        if needed <= 1e-9:
            continue
        duration = min(time_left, needed)
        if plan is not None:
            remaining = plan.remaining[gu.user_id]
            if remaining <= EMPTY_BITS:
                continue
            available = min(gu.current_buffer, drone.buffer_capacity - drone.current_buffer)
            duration = min(duration, needed * remaining / available)
        collected = drone.collect_data(gu, duration) or 0.0
        if collected > 0:
            collected_total += collected
            used_time += duration
            if served_ids is not None:
                served_ids.append(gu.user_id)
            bs.update_global_info([drone])
            if plan is not None:
                plan.reserve(gu, collected)
                gu.wait_time = 0
        time_left -= duration
    if used_time > 0:
        _append_subplan(subplans, "collecting", start, drone.position, served_ids, used_time, collected_total)
    return collected_total, used_time


def _run_collecting_subplan_parallel(drone, cluster_gus, bs, time_left, subplans):
    if time_left <= 1e-9 or not drone.is_active or drone.current_buffer >= drone.buffer_capacity:
        return 0.0, 0.0
    start = drone.position
    plan = getattr(bs, "service_plan", None)
    served_ids = [] if subplans is not None else None
    level_ref = None
    if plan is not None and cluster_gus and cluster_gus[0].user_id in plan.level:
        level_ref = plan.level[cluster_gus[0].user_id]

    targets = []
    quotas = {}
    for gu in cluster_gus:
        if len(targets) >= MAX_SUBCHANNELS:
            break
        if gu.current_buffer <= EMPTY_BITS:
            continue
        if plan is not None:
            if gu.user_id in plan.busy_users:
                continue
            if level_ref is not None and plan.level[gu.user_id] > level_ref:
                continue
            remaining = plan.remaining[gu.user_id]
            if remaining <= EMPTY_BITS:
                continue
        available = min(gu.current_buffer, drone.buffer_capacity - drone.current_buffer)
        if plan is not None:
            available = min(available, plan.remaining[gu.user_id])
        if available <= EMPTY_BITS:
            continue
        targets.append(gu)
        quotas[gu.user_id] = available
    if not targets:
        return 0.0, 0.0

    rates = drone.collect_rates(targets)
    if not rates:
        return 0.0, 0.0
    quotas = {gu.user_id: quotas[gu.user_id] for gu, _ in rates}
    remaining_buffer = drone.buffer_capacity - drone.current_buffer
    max_useful_time = max(quotas[gu.user_id] / rate for gu, rate in rates)
    duration = min(time_left, max_useful_time)

    def total_at(t):
        return sum(min(quotas[gu.user_id], rate * t) for gu, rate in rates)

    if total_at(duration) > remaining_buffer:
        lo, hi = 0.0, duration
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if total_at(mid) <= remaining_buffer:
                lo = mid
            else:
                hi = mid
        duration = lo
    if duration <= 1e-9:
        return 0.0, 0.0

    collected_map = drone.collect_data_parallel([gu for gu, _ in rates], duration, quotas)
    collected_total = sum(collected_map.values())
    if collected_total <= EMPTY_BITS:
        return 0.0, 0.0
    for gu, _ in rates:
        bits = collected_map.get(gu.user_id, 0.0)
        if bits <= EMPTY_BITS:
            continue
        if served_ids is not None:
            served_ids.append(gu.user_id)
        if plan is not None:
            plan.reserve(gu, bits)
            gu.wait_time = 0
    bs.update_global_info([drone])
    _append_subplan(subplans, "collecting", start, drone.position, served_ids, duration, collected_total)
    return collected_total, duration

def execute_spm_plan(drone, macro_target, action_idx, ground_users, bs, denom_total_per_gu, slot_duration, drones,
                     *, record_details=True, parallel_collection=False):
    plan = getattr(bs, "service_plan", None)
    i = drone.drone_id
    action_target, action_motion = CTRL_ACTIONS.get(int(action_idx), ("BS", "uploading"))
    time_left = float(slot_duration)
    total_data_amount = 0.0
    subplans = [] if record_details else None
    sca_used = False
    sca_rate = 0.0
    hover_point = None
    cluster_gus = ()
    effective_target = "BS" if action_target == "BS" else None
    def fly_to(target_pos):
        nonlocal time_left
        if time_left <= 1e-9:
            return 0.0
        start = drone.position
        target_pos = (round(target_pos[0]), round(target_pos[1]), target_pos[2])
        fly_time = min(time_left, estimate_flight_time(start, target_pos, drone))
        if fly_time <= 1e-9:
            return 0.0
        drone.move_to(target_pos, fly_time, drones)
        actual = (abs(start[2] - drone.position[2]) / drone.vertical_speed
                  + math.dist(start[:2], drone.position[:2]) / drone.max_speed)
        if plan is not None and actual + 1e-6 < fly_time:
            if action_target == "GD":
                plan.blocked[i] = macro_target.user_id
                plan.focus.pop(i, None)
                plan.rematch = True
            fly_time = actual
        _append_subplan(subplans, "flying", start, drone.position, effective_target, fly_time, 0.0)
        time_left -= fly_time
        return fly_time
    def idle_remaining():
        nonlocal time_left
        if time_left > 1e-9:
            start = drone.position
            duration = time_left
            drone.hover(duration)
            _append_subplan(subplans, "idle", start, drone.position, None, duration, 0.0)
            time_left = 0.0

    if action_target == "BS":
        effective_target = "BS"
        if plan is not None:
            plan.focus.pop(i, None)
            if drone.current_buffer > EMPTY_BITS:
                plan.returning.add(i)
            site = plan.sites[i]
            fly_to(site)
        elif not is_within_range(drone.position, bs.position, bs.comm_range):
            fly_to(bs_upload_entry_point(drone, bs))
        uploaded, used = _run_upload_subplan(drone, bs, time_left, subplans)
        if plan is not None and drone.current_buffer <= EMPTY_BITS and i in plan.returning:
            plan.returning.remove(i)
            plan.rematch = True
        total_data_amount += uploaded
        time_left -= used
        idle_remaining()
    elif isinstance(macro_target, GroundUser):
        effective_target = f"GD:{macro_target.user_id}"
        uid = macro_target.user_id
        if plan is not None:
            plan.focus[i] = uid
        if plan is not None and uid in plan.hover_cache:
            cluster_gus, hover_point, sca_rate = plan.hover_cache[uid]
        else:
            cluster_gus = build_local_cluster(macro_target, ground_users, LOCAL_CLUSTER_RADIUS)
            cluster_gus.sort(key=lambda g: (g is not macro_target, calculate_distance(g.position, macro_target.position)))
            if parallel_collection:
                cluster_gus = cluster_gus[:MAX_SUBCHANNELS]
            channels = len(cluster_gus) if parallel_collection else MAX_SUBCHANNELS
            hover_point, sca_rate = plan_hover_point_for_cluster(
                cluster_gus, bs, denom_total_per_gu, channels=channels)
            hover_point = _pos_tuple(hover_point)
            if plan is not None:
                x, y, _ = macro_target.position
                offset = math.dist((x, y), hover_point[:2])
                fraction = min(1., 20. / max(offset, 1e-9))
                hover_point = (round(x + fraction*(hover_point[0]-x)),
                               round(y + fraction*(hover_point[1]-y)), drone.flight_altitude)
                sca_rate = calculate_a2g_rate(
                    calculate_a2g_path_loss(hover_point, macro_target.position),
                    M=max(1, min(channels, MAX_SUBCHANNELS)),
                )
                plan.hover_cache[uid] = (cluster_gus, hover_point, sca_rate)
            sca_used = True
        if action_motion == "flying" or not is_within_range(
                drone.position, macro_target.position, min(drone.comm_range, macro_target.comm_range)):
            fly_to(hover_point)
        if parallel_collection:
            collected, used = _run_collecting_subplan_parallel(
                drone, cluster_gus, bs, time_left, subplans)
        else:
            collected, used = _run_collecting_subplan(
                drone, cluster_gus, bs, time_left, subplans)
        total_data_amount += collected
        time_left -= used
        idle_remaining()
    else:
        effective_target = "NULL"
        idle_remaining()

    if not record_details:
        return total_data_amount, None
    return total_data_amount, {
        "action_name": describe_control_action(action_idx),
        "action_target": action_target,
        "action_motion": action_motion,
        "effective_target": effective_target,
        "subplans": subplans,
        "spm_sca_used": sca_used,
        "spm_sca_rate": float(sca_rate),
        "spm_hover_point": hover_point,
        "spm_cluster_ids": [gu.user_id for gu in cluster_gus],
    }

def summarize_spm_logs(drone_actions):
    action_names = sorted({info.get("action_name", str(info.get("action"))) for info in drone_actions.values()})
    phases = sorted({
        subplan.get("phase")
        for info in drone_actions.values()
        for subplan in info.get("subplans", [])
        if subplan.get("phase")
    })
    return action_names, phases

def build_order_actions(num_drones):
    base_order = list(range(num_drones))
    order_actions = [base_order, base_order[::-1]]
    for _ in range(3):
        perm = base_order[:]
        random.shuffle(perm)
        order_actions.append(perm)
    return order_actions


def compute_deficit_for_gu(gu, bs, denom_total_per_gu):
    denom_i = denom_total_per_gu.get(gu.user_id, 0.0)
    if denom_i <= 0:
        return 1.0
    ci = bs.collected_data.get(gu.user_id, 0.0) / max(denom_i, 1e-6)
    ci = min(1.0, max(0.0, ci))
    return 1.0 - ci


def build_local_cluster(seed_gu, ground_users, max_radius):
    cluster_gus = []
    sx, sy, sz = seed_gu.position
    for gu in ground_users:
        gx, gy, gz = gu.position
        d = math.sqrt((gx - sx) ** 2 + (gy - sy) ** 2 + (gz - sz) ** 2)
        if d <= max_radius:
            cluster_gus.append(gu)
    if not cluster_gus:
        cluster_gus = [seed_gu]
    return cluster_gus


def plan_hover_point_for_cluster(cluster_gus, bs, denom_total_per_gu, channels=MAX_SUBCHANNELS):

    sensors = []
    weights = []

    for gu in cluster_gus:
        x, y, z = gu.position
        sensors.append((x, y, z))

        backlog = gu.current_buffer
        deficit = compute_deficit_for_gu(gu, bs, denom_total_per_gu)
        wait_norm = min(1.0, gu.wait_time / 100.0)

        w = (backlog / 1e6) * (1.0 + 2.0 * deficit + 0.5 * wait_norm)
        weights.append(w)

    if all(w <= 0 for w in weights):
        weights = [1.0 for _ in weights]

    channels = max(1, min(int(channels), MAX_SUBCHANNELS))
    params = (B_SCA, P_TX_SCA, SIGMA_SQ_SCA, channels,
              A_SCA, B_ENV_SCA, FC_SCA, XI_LOS_SCA, XI_NLOS_SCA)
    best_pos, best_rate = sca_optimize_uav(
        sensors,
        weights,
        params,
        SCA_BOUNDS,
        max_iter=5,
        tol=1.0,
        rho=1e-2,
        alpha=0.3
    )
    return best_pos, best_rate


def build_trigger_state(delta_obj_prev, drones, ground_users, total_denom, recent_rematch_flag,noise):
    dO = float(np.clip(delta_obj_prev, -1.0, 1.0))

    utils = []
    for d in drones:
        cap = max(getattr(d, "buffer_capacity", 1.0), 1e-6)
        buf_val = float(np.clip(d.current_buffer / cap, 0.0, 1.0))
        if noise and np.random.random() > 0.8:
            buf_val += np.random.normal(0, 0.05)
            buf_val = float(np.clip(buf_val, 0.0, 1.0))
        utils.append(buf_val)
    avg_buf = float(np.mean(utils)) if utils else 0.0

    rem = float(sum(gu.current_buffer for gu in ground_users))
    r_uncol = float(np.clip(rem / max(total_denom, 1e-12), 0.0, 1.0))

    waits = np.array([gu.wait_time for gu in ground_users], dtype=float) if ground_users else np.zeros(1)
    if noise:
        mask = np.random.random(len(waits)) > 0.2
        waits = waits * mask
        waits += np.random.normal(0, 0.05 * waits.std() if waits.std() > 0 else 0.05, size=waits.shape)
    var_w = float(np.var(waits))
    var_w = float(np.clip(var_w / (100.0 * 100.0), 0.0, 1.0))

    rr = 1.0 if recent_rematch_flag else 0.0

    return np.array([dO, avg_buf, r_uncol, var_w, rr], dtype=np.float32)

def train_offline(noise, num_epochs=DEFAULT_TRAIN_EPOCHS, inst=None, *, target_sync_slots=None, training_seed=None,
                  gnn_lr=3e-4, exploration_std=0.008, epoch_callback=None, checkpoint_callback=None,
                  resume_state=None):
    if target_sync_slots is not None and (not isinstance(target_sync_slots, int) or target_sync_slots <= 0):
        raise ValueError("target_sync_slots must be a positive integer")
    if training_seed is not None:
        random.seed(training_seed)
        np.random.seed(training_seed)
        torch.manual_seed(training_seed)
    sync_by_slot = target_sync_slots is not None
    _, dummy_drones, _, _, _ = init_environment(inst)
    num_drones = len(dummy_drones)
    order_actions = build_order_actions(num_drones)
    agent = DoubleQLAgent(
        num_gus=M,
        num_drones=num_drones,
        order_actions=order_actions,
        state_dim=24,
        global_state_dim=16,
        learn_start=256,
        range_fairness=(fairness_metric == "range"),
    )
    if sync_by_slot:
        agent.target_update_interval = None
    gnn_matcher = GNNMatcher(edge_feat_dim=7, lr=gnn_lr, exploration_std=exploration_std)

    trigger = TriggerDDQN(
        state_dim=5,
        action_dim=2,
        gamma=0.95,
        lr=1e-3,
        batch_size=128,
        target_update=None if sync_by_slot else 500,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.9995,
        seed=SEED if training_seed is None else training_seed
    )
    lambda_mat = LAMBDA_MAT

    start_epoch = 0
    if resume_state is not None:
        start_epoch = resume_state["epoch"]
        agent, gnn_matcher, trigger = resume_state["models"]
        if not isinstance(gnn_matcher, GNNMatcher):
            raise ValueError("Expected a policy-gradient GNN checkpoint")
        random.setstate(resume_state["python_rng"])
        np.random.set_state(resume_state["numpy_rng"])
        torch.set_rng_state(resume_state["torch_rng"])

    record_rewards = epoch_callback is not None or checkpoint_callback is not None
    for epoch in range(start_epoch, num_epochs):
        print(f"==训练{epoch + 1}/{num_epochs}个epoch==")
        bs, drones, ground_users, denom_total_per_gu, total_denom = init_environment(inst)
        plan = ParallelServicePlan(bs, drones, ground_users, T * slot_duration, slot_duration, lambda_weight)

        last_delta_obj = 0.0
        recent_timer = 0
        last_assignments = None
        pending_controls = {}
        previous_order = None
        previous_trigger = None
        objective = 0.
        matching_rewards = np.empty(T, dtype=np.float64)

        if record_rewards:
            epoch_order_buf = []
            epoch_micro_buf = []
            epoch_trigger_buf = []

        for slot in range(T):
            for gu in ground_users:
                gu.generate_data(slot_duration)
                gu.update_wait_time(slot)
            plan.before_slot((T-slot) * slot_duration)

            global_state = agent.get_global_state(drones, ground_users, bs,M)
            if previous_order is not None:
                agent.store_order_transition(*previous_order, global_state, done=False)
            order_action = agent.get_order_action(global_state, epsilon=None)
            drone_order_indices = agent.order_actions[order_action]
            drones_sorted = [drones[i] for i in drone_order_indices]

            a_mat = 0
            s_mat = None

            if last_assignments is None:
                a_mat = 1
            else:
                if use_trigger_ddqn == 1:
                    recent_flag = (recent_timer > 0)
                    s_mat = build_trigger_state(last_delta_obj, drones, ground_users, total_denom, recent_flag,noise)
                    if previous_trigger is not None:
                        trigger.store(*previous_trigger, s_mat, False)
                    a_mat = trigger.select_action(s_mat)
                    if TRIGGER_DDQN_MIN_REMATCH_INTERVAL > 0 and (slot % TRIGGER_DDQN_MIN_REMATCH_INTERVAL == 0):
                        a_mat = 1
                else:
                    if trigger_interval > 0 and (slot % trigger_interval == 0):
                        a_mat = 1
                    else:
                        a_mat = 0

            if plan.rematch and use_trigger_ddqn == 1:
                a_mat = 1
            if a_mat == 1:
                plan.rematch = False
                recent_timer = theta_tr

                edges = gnn_matcher.build_bipartite_graph(drones, ground_users, bs, use_data_rate=True)
                if edges:
                    gnn_assignments = gnn_matcher.sample_assignments(
                        drones, ground_users, bs, edges, noise, slot=slot)
                else:
                    gnn_assignments = [None] * len(drones)

                plan.blocked.clear()
                last_assignments = gnn_assignments
            else:
                assert last_assignments is not None
                gnn_assignments = last_assignments

            obj_start = objective
            ctrl_pending = []

            for d_idx, drone in zip(drone_order_indices, drones_sorted):
                if not drone.is_active:
                    continue

                macro_target = gnn_assignments[d_idx]
                state = agent.get_state(drone, ground_users, bs, macro_target,M)
                if d_idx in pending_controls:
                    agent.store_transition(*pending_controls.pop(d_idx), state, done=False)

                buf_ratio = drone.current_buffer / max(drone.buffer_capacity, 1e-6)
                action_idx = select_dumcm_action(
                    agent,
                    state,
                    macro_target,
                    bs,
                    buf_ratio,
                    epsilon=None,
                    has_payload=(drone.current_buffer > 0),
                )

                data_amount, _ = execute_spm_plan(
                    drone,
                    macro_target,
                    action_idx,
                    ground_users,
                    bs,
                    denom_total_per_gu,
                    slot_duration,
                    drones,
                    record_details=False,
                    parallel_collection=True,
                )

                ctrl_pending.append({
                    'drone': drone,
                    'state': state,
                    'action': action_idx,
                    'index': d_idx,
                    'data_amount': data_amount,
                })

            objective = _training_value(bs, ground_users, denom_total_per_gu, total_denom)

            delta_obj_k = float(objective - obj_start)
            matching_rewards[slot] = delta_obj_k

            throughput_by_drone = {
                item['drone'].drone_id: item['data_amount'] for item in ctrl_pending
            }
            ctrl_rewards = compute_control_rewards(delta_obj_k, throughput_by_drone)
            for item in ctrl_pending:
                reward = ctrl_rewards[item['drone'].drone_id]
                if record_rewards:
                    epoch_micro_buf.append(float(reward))
                transition = (item['state'], item['action'], reward)
                if slot == T - 1:
                    agent.store_transition(*transition, item['state'], done=True)
                else:
                    pending_controls[item['index']] = transition

            global_reward = compute_priority_reward(delta_obj_k)
            previous_order = (global_state, order_action, global_reward)
            if slot == T - 1:
                agent.store_order_transition(*previous_order, global_state, done=True)
            if slot % 2 == 1 or slot == T - 1:
                agent.update_Q()
                agent.update_order_Q()
            agent.decay_epsilon()

            if record_rewards:
                epoch_order_buf.append(float(global_reward))

            if use_trigger_ddqn == 1 and s_mat is not None:
                r_mat = compute_matching_reward(delta_obj_k, a_mat, lambda_mat)
                if record_rewards:
                    epoch_trigger_buf.append(float(r_mat))

                previous_trigger = (s_mat, a_mat, r_mat)
                if slot == T - 1:
                    trigger.store(*previous_trigger, s_mat, True)
                if slot % 2 == 1 or slot == T - 1:
                    trigger.update()

            elapsed_slots = epoch * T + slot + 1
            if target_sync_slots is not None and elapsed_slots % target_sync_slots == 0:
                agent.target_q_net.load_state_dict(agent.q_net.state_dict())
                agent.order_target_q_net.load_state_dict(agent.order_q_net.state_dict())
                trigger.q_tgt.load_state_dict(trigger.q.state_dict())
                agent.slot_target_sync_count += 1

            recent_timer = max(0, recent_timer - 1)

            last_delta_obj = delta_obj_k

            for gu in ground_users:
                gu.disconnect()
            for drone in drones:
                drone.reset_connections()

        gnn_matcher.finish_episode(matching_rewards)
        if record_rewards:
            rewards = {
                "GNN": gnn_matcher.last_return,
                "DMT": float(np.mean(epoch_trigger_buf)) if epoch_trigger_buf else 0.0,
                "DUPM": float(np.mean(epoch_order_buf)) if epoch_order_buf else 0.0,
                "DUMCM": float(np.mean(epoch_micro_buf)) if epoch_micro_buf else 0.0,
            }
            if checkpoint_callback is not None:
                checkpoint_callback(epoch + 1, rewards, (agent, gnn_matcher, trigger))
            if epoch_callback is not None and epoch_callback(epoch + 1, rewards):
                break

    return agent, gnn_matcher, trigger

def test_online(agent, gnn_matcher, trigger, inst=None, noise=False, *,
                failure_probability=0.0, failure_seed=None, control_action_selector=None,
                record_logs=True, plot_trajectories=None):
    if plot_trajectories is None:
        plot_trajectories = ENABLE_PLOTS
    if not 0.0 <= failure_probability <= 1.0:
        raise ValueError("failure_probability must be between 0 and 1")

    bs, drones, ground_users, denom_total_per_gu, total_denom = init_environment(inst)
    plan = ParallelServicePlan(bs, drones, ground_users, T * slot_duration, slot_duration, lambda_weight)
    failure_draws = None
    if failure_probability:
        failure_draws = np.random.default_rng(failure_seed).random((T, len(drones)))
    operating_drones = drones
    action_selector = select_dumcm_action if control_action_selector is None else control_action_selector

    logs = {}

    last_delta_obj = 0.0
    recent_timer = 0
    last_assignments = None
    last_matching_matrix = None
    trigger_count = 0
    objective = 0.

    for slot in range(T):
        fault_events = []
        if failure_draws is not None:
            for drone, draw in zip(drones, failure_draws[slot]):
                if drone.is_active and draw < failure_probability:
                    fault_events.append({
                        "drone_id": drone.drone_id,
                        "lost_buffer_bits": float(drone.current_buffer),
                    })
                    drone.is_active = False
                    drone.current_battery = 0.0
                    drone.current_buffer = 0.0
                    drone.buffer_gu_ids.clear()
            if fault_events:
                operating_drones = [drone for drone in operating_drones if drone.is_active]

        for gu in ground_users:
            gu.generate_data(slot_duration)
            gu.update_wait_time(slot)
        plan.before_slot((T-slot) * slot_duration)

        global_state = agent.get_global_state(operating_drones, ground_users, bs, M)
        order_action = agent.get_order_action(global_state, epsilon=0.0)
        drone_order_indices = agent.order_actions[order_action]
        drones_sorted = [drones[i] for i in drone_order_indices]

        a_mat = 0

        if last_assignments is None or fault_events:
            a_mat = 1
        else:
            if use_trigger_ddqn == 1:
                recent_flag = (recent_timer > 0)
                s_mat = build_trigger_state(last_delta_obj, operating_drones, ground_users, total_denom, recent_flag, noise)
                a_mat = trigger.select_action(s_mat, eps=0.0)
                if TRIGGER_DDQN_MIN_REMATCH_INTERVAL > 0 and (slot % TRIGGER_DDQN_MIN_REMATCH_INTERVAL == 0):
                    a_mat = 1
            else:
                if trigger_interval > 0 and (slot % trigger_interval == 0):
                    a_mat = 1
                else:
                    a_mat = 0

        if plan.rematch and use_trigger_ddqn == 1:
            a_mat = 1
        if a_mat == 1:
            plan.rematch = False
            trigger_count += 1
            recent_timer = theta_tr

            edges = gnn_matcher.build_bipartite_graph(drones, ground_users, bs, use_data_rate=True)
            if edges:
                gnn_assignments = gnn_matcher.infer_assignments(drones, ground_users, bs, edges,False)
                gnn_matching_matrix = gnn_matcher.last_matching_matrix
            else:
                gnn_assignments = [None] * len(drones)
                gnn_matching_matrix = gnn_matcher.empty_matching_matrix(drones, ground_users)
            last_assignments = gnn_assignments
            last_matching_matrix = gnn_matching_matrix
            plan.blocked.clear()
        else:
            assert last_assignments is not None
            gnn_assignments = last_assignments
            gnn_matching_matrix = last_matching_matrix

        if record_logs:
            drone_actions = {}

        obj_start = objective
        for d_idx, drone in zip(drone_order_indices, drones_sorted):
            if not drone.is_active:
                continue

            macro_target = gnn_assignments[d_idx]
            state = agent.get_state(drone, ground_users, bs, macro_target, M)

            buf_ratio = drone.current_buffer / max(drone.buffer_capacity, 1e-6)
            action_idx = action_selector(
                agent,
                state,
                macro_target,
                bs,
                buf_ratio,
                epsilon=0.0,
                has_payload=(drone.current_buffer > 0),
            )

            data_amount, spm_info = execute_spm_plan(
                drone,
                macro_target,
                action_idx,
                ground_users,
                bs,
                denom_total_per_gu,
                slot_duration,
                operating_drones,
                record_details=record_logs,
                parallel_collection=True,
            )

            if record_logs:
                drone_actions[drone.drone_id] = {
                    'action': action_idx,
                    'data_amount': data_amount,
                    'reward': 0.0,
                    **spm_info,
                }

        curr_objective, _, _, _ = compute_objective(bs, ground_users, denom_total_per_gu, total_denom)

        objective = curr_objective if bs.collected_data else 0.
        delta_obj_k = float(objective - obj_start)
        last_delta_obj = delta_obj_k

        recent_timer = max(0, recent_timer - 1)

        for gu in ground_users:
            gu.disconnect()
        for drone in drones:
            drone.reset_connections()

        if not record_logs:
            continue

        throughput = {key: info["data_amount"] for key, info in drone_actions.items()}
        for drone_id, reward in compute_control_rewards(delta_obj_k, throughput).items():
            drone_actions[drone_id]["reward"] = reward
        action_names, subplan_phases = summarize_spm_logs(drone_actions)
        matching_matrix_log = (
            gnn_matching_matrix if gnn_matching_matrix is not None
            else gnn_matcher.empty_matching_matrix(drones, ground_users)
        )
        matching_targets_log = [f"GD:{gu.user_id}" for gu in ground_users] + ["BS"]

        logs[slot] = {
            'uav_positions': {drone.drone_id: drone.position for drone in drones},
            'gu_buffers': {gu.user_id: gu.current_buffer for gu in ground_users},
            'uav_buffers': {drone.drone_id: drone.current_buffer for drone in drones},
            'bs_data': dict(bs.collected_data),
            'drone_order': [drone.drone_id for drone in drones_sorted],
            'drone_actions': drone_actions,
            'matching_matrix': matching_matrix_log.astype(int).tolist(),
            'matching_targets': matching_targets_log,
            'ctrl_action_names': action_names,
            'spm_subplan_phases': subplan_phases,
            'global_reward': curr_objective,
            'trigger_action': int(a_mat),
        }
        if fault_events:
            logs[slot]['fault_events'] = fault_events

        if plot_trajectories and slot % 100 == 0:
            from pictures.plot import plot_static_trajectories
            path="pictures/generated/gnn_rl/trajectories/"
            os.makedirs(path, exist_ok=True)
            output_file = f'{path}online_slot_{slot}.png'
            plot_static_trajectories(ground_users, bs, logs, slot, output_file)
    total_collected_bits = float(sum(bs.collected_data.values()))
    per_gu_collected_bits = [float(bs.collected_data.get(gu.user_id, 0.0)) for gu in ground_users]

    objective, C_S, F_S, gap = compute_objective(bs, ground_users, denom_total_per_gu, total_denom)
    jain_index = calculate_jain_index(bs.collected_data,M)

    raw_min_collected_bits = float(min(per_gu_collected_bits)) if per_gu_collected_bits else 0.0
    raw_max_collected_bits = float(max(per_gu_collected_bits)) if per_gu_collected_bits else 0.0
    raw_gap_bits = raw_max_collected_bits - raw_min_collected_bits

    avg_trigger_slots = trigger_count / max(T, 1)

    print(
        f"[ONLINE] NORM: C(S)={C_S:.4f}, F(S)={F_S:.4f} (gap={gap:.4f}), "
        f"O(S)={objective:.4f}, Jain={jain_index:.4f}"
    )

    metrics = {
        "instance_id": (inst.get("instance_id") if isinstance(inst, dict) else None),

        "slot_duration": int(slot_duration),
        "T": int(T),
        "M": int(M),
        "N": int(N),
        "BS_x": float(BS_POSITION[0]),
        "BS_y": float(BS_POSITION[1]),
        "lambda_weight": float(lambda_weight),
        "theta_tr": float(theta_tr),
        "use_trigger_ddqn": int(use_trigger_ddqn),
        "trigger_interval": int(trigger_interval),

        "raw_total_collected_bits": total_collected_bits,
        "raw_min_collected_bits": raw_min_collected_bits,
        "raw_max_collected_bits": raw_max_collected_bits,
        "raw_gap_bits": raw_gap_bits,
        **delivery_metrics(bs, total_collected_bits),

        "C_S": float(C_S),
        "F_S": float(F_S),
        "gap_norm": float(gap),
        "O_S": float(objective),
        "jain": float(jain_index),

        "trigger_slots": int(trigger_count),
        "avg_trigger_slots": float(avg_trigger_slots),
    }

    return logs, metrics


def build_slot_debug_rows(logs, instance_id):
    rows = []
    for slot, log in sorted(logs.items()):
        matching_matrix = log.get("matching_matrix", [])
        matching_targets = log.get("matching_targets", [])
        bs_col = [int(row[-1]) for row in matching_matrix if row]
        action_names = list(log.get("ctrl_action_names", []))
        subplan_phases = list(log.get("spm_subplan_phases", []))
        drone_actions = log.get("drone_actions", {})

        data_amounts = {
            str(drone_id): float(info.get("data_amount", 0.0) or 0.0)
            for drone_id, info in drone_actions.items()
        }
        phase_data = {}
        for info in drone_actions.values():
            for subplan in info.get("subplans", []):
                phase = subplan.get("phase")
                if not phase:
                    continue
                phase_data[phase] = phase_data.get(phase, 0.0) + float(subplan.get("data_amount", 0.0) or 0.0)

        rows.append({
            "instance_id": instance_id,
            "slot": int(slot),
            "trigger_action": int(log.get("trigger_action", 0)),
            "ctrl_action_names": "|".join(action_names),
            "spm_subplan_phases": "|".join(subplan_phases),
            "drone_data_amounts": json.dumps(data_amounts, ensure_ascii=False, sort_keys=True),
            "collecting_data_amount": float(phase_data.get("collecting", 0.0)),
            "uploading_data_amount": float(phase_data.get("uploading", 0.0)),
            "bs_match_col": json.dumps(bs_col, ensure_ascii=False),
            "bs_match_count": int(sum(bs_col)),
            "bs_matched_any": int(any(bs_col)),
            "upload_action_any": int("<BS,uploading>" in action_names),
            "upload_phase_any": int("uploading" in subplan_phases),
            "matching_shape": f"{len(matching_matrix)}x{len(matching_matrix[0]) if matching_matrix else 0}",
            "matching_target_last": matching_targets[-1] if matching_targets else "",
            "global_reward": float(log.get("global_reward", 0.0)),
        })
    return rows


def write_slot_debug_rows(out_xlsx, rows, *, append):
    if not rows:
        return
    path = f"{os.path.splitext(out_xlsx)[0]}_slot_logs.csv"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(
        path, mode="a" if append else "w", header=not append,
        index=False, encoding="utf-8" if append else "utf-8-sig",
    )


def run_batch(
    instance_root="data/test_instances_270",
    num_epochs=DEFAULT_TRAIN_EPOCHS,
    out_xlsx="results/gnn_270_035/gnn_rl_300e.xlsx",
    max_instances=None,
    instance_filter=None,
    noise=False,
    *, save_slot_logs=False, save_plots=False,
):
    rows = []
    have_slot_rows = False
    count = 0

    json_paths = find_instance_paths(instance_root)
    print(f"找到实例： {len(json_paths)} 个，实例路径： '{instance_root}'")

    print(f"[BATCH] 选择实例 {len(json_paths)} 个")
    T_start=time.time()
    for json_path in json_paths:
        t_start=time.time()
        if instance_filter is not None and not instance_filter(json_path):
            continue

        inst = load_instance(json_path)
        apply_instance_globals(inst)

        agent, gnn_matcher, trigger = train_offline(noise,num_epochs=num_epochs, inst=inst)
        logs, metrics = test_online(
            agent, gnn_matcher, trigger, inst=inst,
            record_logs=save_slot_logs or save_plots, plot_trajectories=save_plots,
        )

        if not metrics.get("instance_id"):
            metrics["instance_id"] = inst.get(
                "instance_id",
                os.path.basename(os.path.dirname(json_path))
            )

        rows.append(metrics.copy())
        if save_slot_logs and logs:
            write_slot_debug_rows(out_xlsx, build_slot_debug_rows(logs, metrics["instance_id"]),
                                  append=have_slot_rows)
            have_slot_rows = True
        del logs, agent, gnn_matcher, trigger
        count += 1
        t_end=time.time()
        print(f"[本实例训练结束] :{metrics['instance_id']} 总进度:({count}/{len(json_paths)}),耗时:{t_end-t_start}s")

        if max_instances is not None and count >= max_instances:
            break
    T_end=time.time()
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_xlsx) or ".", exist_ok=True)
    df.to_excel(out_xlsx, index=False)
    print(f"测试结果保存到: {out_xlsx} (rows={len(df)})")

    print(f"总耗时:{T_end-T_start}s")
