import math

from env.config import (
    A2G_ENV_A,
    A2G_ENV_B,
    CARRIER_FREQUENCY_HZ,
    GD_TX_POWER_W,
    MAX_SUBCHANNELS,
    NOISE_POWER_DENSITY,
    SPEED_OF_LIGHT,
    TOTAL_BANDWIDTH_HZ,
    UAV_TX_POWER_W,
    XI_LOS,
    XI_NLOS,
)

VERBOSE = False


def calculate_distance(pos1, pos2):
    x1, y1, z1 = pos1
    x2, y2, z2 = pos2
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2) ** 0.5


def is_within_range(pos1, pos2, comm_range):
    return calculate_distance(pos1, pos2) <= comm_range


def calculate_a2g_path_loss(
    pos_uav,
    pos_gu,
    f_c=CARRIER_FREQUENCY_HZ,
    c=SPEED_OF_LIGHT,
    xi_los=XI_LOS,
    xi_nlos=XI_NLOS,
    a=A2G_ENV_A,
    b=A2G_ENV_B,
):
    distance = max(calculate_distance(pos_uav, pos_gu), 1e-3)
    z_u = pos_uav[2]
    z_g = pos_gu[2]
    theta = math.asin(min(1.0, abs(z_u - z_g) / distance))
    theta_deg = (180.0 / math.pi) * theta
    p_los = 1.0 / (1.0 + a * math.exp(-b * (theta_deg - a)))
    p_nlos = 1.0 - p_los

    fspl_linear = (4.0 * math.pi * f_c * distance / c) ** 2
    loss_linear = fspl_linear * (p_los * xi_los + p_nlos * xi_nlos)
    path_loss_db = 10.0 * math.log10(max(loss_linear, 1e-30))

    if VERBOSE:
        print(
            f"Distance: {distance:.2f} m, p_los: {p_los:.2f}, "
            f"path_loss: {path_loss_db:.2f} dB"
        )
    return path_loss_db


def calculate_a2g_rate(
    path_loss,
    B=TOTAL_BANDWIDTH_HZ,
    P_utr=GD_TX_POWER_W,
    NF_db=None,
    M=MAX_SUBCHANNELS,
    sigma_sq=NOISE_POWER_DENSITY,
):
    sub_bandwidth = B / max(float(M), 1.0)
    loss_linear = 10.0 ** (path_loss / 10.0)
    noise = sigma_sq * sub_bandwidth
    snr = P_utr / max(loss_linear * noise, 1e-30)
    return sub_bandwidth * math.log2(1.0 + snr)


def calculate_a2a_path_loss(
    pos_uav,
    pos_bs,
    f_c=CARRIER_FREQUENCY_HZ,
    c=SPEED_OF_LIGHT,
    xi_los=XI_LOS,
):
    distance = max(calculate_distance(pos_uav, pos_bs), 1e-3)
    loss_linear = (4.0 * math.pi * f_c * distance / c) ** 2 * xi_los
    return 10.0 * math.log10(max(loss_linear, 1e-30))


def calculate_a2a_rate(
    path_loss,
    B=TOTAL_BANDWIDTH_HZ,
    P_utx=UAV_TX_POWER_W,
    NF_db=None,
    sigma_sq=NOISE_POWER_DENSITY,
):
    loss_linear = 10.0 ** (path_loss / 10.0)
    noise = sigma_sq * B
    snr = P_utx / max(loss_linear * noise, 1e-30)
    return B * math.log2(1.0 + snr)


def calculate_jain_index(collected_data,M):
    total = sum(collected_data.values())
    squared_sum = sum(x ** 2 for x in collected_data.values())
    if squared_sum == 0:
        return 0
    return (total ** 2) / (M * squared_sum)
