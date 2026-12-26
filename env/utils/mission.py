import math
import random

from env import config as cfg
from env.utils.comm_utils import (
    calculate_a2g_path_loss, calculate_a2g_rate, calculate_a2a_path_loss, calculate_a2a_rate,
)


def effective_gd_data_rate_bps(item, current_slot_duration=None):
    rate = float(item["data_production_rate"])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid fixed ground-device rate: {rate} bit/s")
    return rate


def target_total_bits_for_fleet(fleet_size):
    return float(fleet_size) * cfg.TOTAL_DATA_MB_PER_UAV * cfg.BITS_PER_MB


def assign_target_data_rates(gd_data, N, M, T, slot_duration, seed):
    if len(gd_data) != int(M):
        raise ValueError(f"Expected {M} ground devices, got {len(gd_data)}")
    duration = float(T) * float(slot_duration)
    if duration <= 0:
        raise ValueError("Mission duration must be positive")
    rng = random.Random(seed)
    weights = [rng.uniform(cfg.GD_RATE_WEIGHT_MIN, cfg.GD_RATE_WEIGHT_MAX) for _ in gd_data]
    weight_sum = sum(weights)
    total_bits = target_total_bits_for_fleet(N)
    rates = [total_bits * w / weight_sum / duration for w in weights]
    for item, rate in zip(gd_data, rates):
        item["data_production_rate"] = float(rate)
    return gd_data


_UAV = (0., 0., cfg.UAV_FLIGHT_ALTITUDE)
_GROUND = (0., 0., 0.)
_COLLECT_PATH_LOSS = calculate_a2g_path_loss(_UAV, _GROUND)
RX_SINGLE_BPS = calculate_a2g_rate(_COLLECT_PATH_LOSS, M=cfg.MAX_SUBCHANNELS)
RX_BPS = cfg.MAX_SUBCHANNELS * RX_SINGLE_BPS
TX_BPS = calculate_a2a_rate(calculate_a2a_path_loss(_UAV, _GROUND))
IDEAL_DELIVERY_BPS = 1. / (1. / RX_BPS + 1. / TX_BPS)


def set_delivery_capacity(bs, fleet_size, seconds):
    if fleet_size < 1 or seconds <= 0:
        raise ValueError("Expected a positive fleet size and mission duration")
    bs.initial_fleet_size = fleet_size
    bs.single_capacity_bits = seconds * IDEAL_DELIVERY_BPS
    bs.fleet_capacity_bits = fleet_size * bs.single_capacity_bits


def delivery_metrics(bs, delivered):
    return {
        "raw_total_denom_bits": bs.fleet_capacity_bits,
        "raw_total_generated_bits": bs.total_denom,
        "single_uav_capacity_MB": bs.single_capacity_bits / cfg.BITS_PER_MB,
        "avg_delivered_per_uav_MB": delivered / bs.initial_fleet_size / cfg.BITS_PER_MB,
        "delivery_fraction": delivered / bs.total_denom if bs.total_denom else 0.,
    }
