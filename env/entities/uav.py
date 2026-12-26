from env.config import (
    MAX_SUBCHANNELS,
    PL_TH_A2G,
    R_MIN_BPS,
    TOTAL_BANDWIDTH_HZ,
    U2B_COMM_RANGE,
    UAV_ASCENT_POWER,
    UAV_BUFFER_CAPACITY_BITS,
    UAV_COMM_POWER,
    UAV_DESCENT_POWER,
    UAV_ENERGY_CAPACITY_J,
    UAV_FLIGHT_ALTITUDE,
    UAV_HORIZONTAL_POWER,
    UAV_HORIZONTAL_SPEED,
    UAV_HOVER_POWER,
    UAV_VERTICAL_SPEED,
    d_min,
    h_max,
    h_min,
    x_max,
    x_min,
    y_max,
    y_min,
)
from env.utils.comm_utils import calculate_distance, calculate_a2g_path_loss, calculate_a2g_rate, calculate_a2a_path_loss, \
    calculate_a2a_rate, is_within_range

class Drone:
    def __init__(
        self,
        drone_id,
        position,
        battery_capacity=UAV_ENERGY_CAPACITY_J,
        max_speed=UAV_HORIZONTAL_SPEED,
        comm_range=U2B_COMM_RANGE,
        buffer_capacity=UAV_BUFFER_CAPACITY_BITS,
        hover_power=UAV_HOVER_POWER,
        flight_power=UAV_HORIZONTAL_POWER,
        comm_power=UAV_COMM_POWER,
    ):
        self.drone_id = drone_id
        self.position = position
        self.battery_capacity = battery_capacity
        self.current_battery = battery_capacity
        self.max_speed = max_speed
        self.comm_range = comm_range
        self.buffer_capacity = buffer_capacity
        self.current_buffer = 0.0
        self.is_active = True
        self.hover_power = hover_power
        self.flight_power = flight_power
        self.comm_power = comm_power
        self.vertical_speed = UAV_VERTICAL_SPEED
        self.flight_altitude = UAV_FLIGHT_ALTITUDE
        self.ascent_power = UAV_ASCENT_POWER
        self.descent_power = UAV_DESCENT_POWER
        self.connected_gu = None
        self.connected_gus = []
        self.buffer_gu_ids = {}

    def move_to(self, new_position, slot_duration, drones):
        if not self.is_active:
            return False

        x1, y1, z1 = self.position
        tx, ty, tz = new_position
        tx = min(max(round(tx), x_min), x_max)
        ty = min(max(round(ty), y_min), y_max)
        tz = min(max(tz, h_min), h_max)
        cruise_z = min(max(self.flight_altitude, h_min), h_max)

        horizontal_speed = max(float(self.max_speed), 1e-9)
        vertical_speed = max(float(self.vertical_speed), 1e-9)
        time_left = max(float(slot_duration), 0.0)
        energy_left = max(float(self.current_battery), 0.0)
        step_len = max(d_min / 3.0, 3.0)

        current = (float(x1), float(y1), float(z1))
        total_energy = 0.0
        moved_any = False

        def traverse_segment(start, end, speed, power, available_time, available_energy):
            length = calculate_distance(start, end)
            if length < 1e-9:
                return start, 0.0, 0.0, False
            max_time_by_energy = available_energy / max(power, 1e-9)
            use_time = min(length / speed, available_time, max_time_by_energy)
            if use_time <= 1e-12:
                return start, 0.0, 0.0, True

            attempted_distance = use_time * speed
            attempted_fraction = min(1.0, attempted_distance / length)
            candidate = tuple(start[i] + (end[i] - start[i]) * attempted_fraction for i in range(3))

            safe_point = start
            safe_fraction = 0.0
            hit_constraint = False
            steps = max(1, int(attempted_distance / step_len) + 1)
            for s in range(1, steps + 1):
                frac = s / float(steps)
                point = tuple(start[i] + (candidate[i] - start[i]) * frac for i in range(3))
                if not self.check_boundary(point) or not self.check_safety_distance(point, drones):
                    hit_constraint = True
                    break
                safe_point = point
                safe_fraction = frac

            actual_distance = attempted_distance * safe_fraction
            actual_time = actual_distance / speed if actual_distance > 0 else 0.0
            actual_energy = power * actual_time
            incomplete = hit_constraint or attempted_fraction < 1.0 - 1e-9
            return safe_point, actual_time, actual_energy, incomplete

        segments = [
            ((x1, y1, z1), (x1, y1, cruise_z), vertical_speed, self.ascent_power if cruise_z > z1 else self.descent_power),
            ((x1, y1, cruise_z), (tx, ty, cruise_z), horizontal_speed, self.flight_power),
            ((tx, ty, cruise_z), (tx, ty, tz), vertical_speed, self.ascent_power if tz > cruise_z else self.descent_power),
        ]

        for _, planned_end, speed, power in segments:
            if time_left <= 1e-12 or energy_left <= 1e-12:
                break
            new_point, used_time, used_energy, incomplete = traverse_segment(
                current, planned_end, speed, float(power), time_left, energy_left
            )
            if used_time > 0:
                current = new_point
                time_left -= used_time
                energy_left -= used_energy
                total_energy += used_energy
                moved_any = True
            if incomplete:
                break

        if not moved_any:
            return False

        self.position = current
        self.current_battery = max(0.0, self.current_battery - total_energy)
        self.is_active = self.current_battery > 0
        return True

    def hover(self, slot_duration):
        if not self.is_active:
            return False
        energy_cost = self.hover_power * slot_duration
        if self.current_battery >= energy_cost:
            self.current_battery -= energy_cost
            self.is_active = self.current_battery > 0
            return True
        return False

    def reset_connections(self):
        self.connected_gu = None
        self.connected_gus = []

    def collect_rate(self, gu, num_users=1):
        if not self.is_active:
            return 0.0
        if not is_within_range(self.position, gu.position, min(self.comm_range, gu.comm_range)):
            return 0.0
        path_loss = calculate_a2g_path_loss(self.position, gu.position)
        if path_loss > PL_TH_A2G:
            return 0.0
        k = max(1, min(int(num_users), MAX_SUBCHANNELS))
        rate = calculate_a2g_rate(path_loss, B=TOTAL_BANDWIDTH_HZ, M=k)
        return rate if rate >= R_MIN_BPS else 0.0

    def collect_rates(self, users):
        if (not self.is_active) or self.current_buffer >= self.buffer_capacity:
            return []
        users = [gu for gu in list(users)[:MAX_SUBCHANNELS] if gu.current_buffer > 0]
        if not users:
            return []
        rates = [(gu, self.collect_rate(gu, len(users))) for gu in users]
        valid = [(gu, rate) for gu, rate in rates if rate > 0]
        if valid and len(valid) != len(users):
            rates = [(gu, self.collect_rate(gu, len(valid))) for gu, _ in valid]
            valid = [(gu, rate) for gu, rate in rates if rate > 0]
        return valid

    def collect_data(self, gu, slot_duration):
        if (not self.is_active) or self.current_buffer >= self.buffer_capacity:
            return False
        if not is_within_range(self.position, gu.position, min(self.comm_range, gu.comm_range)):
            return False
        path_loss = calculate_a2g_path_loss(self.position, gu.position)
        if path_loss > PL_TH_A2G:
            return False
        rate = calculate_a2g_rate(path_loss)
        if rate < R_MIN_BPS:
            return False
        data_amount = min(gu.current_buffer, rate * slot_duration, self.buffer_capacity - self.current_buffer)
        energy_cost = (self.hover_power + self.comm_power) * slot_duration
        if self.current_battery >= energy_cost and data_amount > 0:
            self.current_buffer += data_amount
            gu.current_buffer -= data_amount
            self.current_battery -= energy_cost
            self.connected_gu = gu
            gu.connected = self
            if gu.user_id not in self.buffer_gu_ids:
                self.buffer_gu_ids[gu.user_id] = 0.0
            self.buffer_gu_ids[gu.user_id] += data_amount
            return data_amount
        return False

    def collect_data_parallel(self, users, slot_duration, quotas=None):
        result = {}
        if (not self.is_active) or self.current_buffer >= self.buffer_capacity or slot_duration <= 0:
            return result
        rates = self.collect_rates(users)
        if not rates:
            return result
        remaining_buffer = self.buffer_capacity - self.current_buffer
        planned = {}
        for gu, rate in rates:
            amount = min(gu.current_buffer, rate * slot_duration)
            if quotas is not None:
                amount = min(amount, max(0.0, float(quotas.get(gu.user_id, 0.0))))
            if amount > 0:
                planned[gu.user_id] = [gu, amount]
        if not planned:
            return result
        total = sum(item[1] for item in planned.values())
        if total > remaining_buffer:
            scale = remaining_buffer / total
            for item in planned.values():
                item[1] *= scale
            total = remaining_buffer
        energy_cost = (self.hover_power + self.comm_power) * slot_duration
        if total <= 0 or self.current_battery < energy_cost:
            return result
        self.current_battery -= energy_cost
        self.current_buffer += total
        for uid, (gu, amount) in planned.items():
            if amount <= 0:
                continue
            gu.current_buffer = max(0.0, gu.current_buffer - amount)
            gu.connected = self
            self.connected_gu = gu
            if gu not in self.connected_gus:
                self.connected_gus.append(gu)
            self.buffer_gu_ids[uid] = self.buffer_gu_ids.get(uid, 0.0) + amount
            result[uid] = amount
        return result

    def offload_data(self, bs, slot_duration):
        if (not self.is_active) or self.current_buffer == 0:
            return False
        if not bs.connect_drone(self):
            return False
        path_loss = calculate_a2a_path_loss(self.position, bs.position)
        rate = calculate_a2a_rate(path_loss)
        if rate < R_MIN_BPS:
            return False
        data_amount = min(self.current_buffer, rate * slot_duration)
        energy_cost = (self.hover_power + self.comm_power) * slot_duration
        if self.current_battery >= energy_cost and data_amount > 0:
            self.current_buffer -= data_amount
            self.current_battery -= energy_cost
            total_in_buffer = sum(self.buffer_gu_ids.values())
            for gu_id, gu_data in list(self.buffer_gu_ids.items()):
                proportion = gu_data / total_in_buffer if total_in_buffer > 0 else 0.0
                gu_amount = data_amount * proportion
                bs.receive_data(self, gu_amount, gu_id)
                self.buffer_gu_ids[gu_id] -= gu_amount
                if self.buffer_gu_ids[gu_id] <= 0:
                    del self.buffer_gu_ids[gu_id]
            return data_amount
        return False

    def check_boundary(self, position):
        x, y, z = position
        return (x_min <= x <= x_max and y_min <= y <= y_max and h_min <= z <= h_max)

    def check_safety_distance(self, new_position, drones):
        for drone in drones:
            if drone.drone_id != self.drone_id:
                if calculate_distance(new_position, drone.position) < d_min:
                    return False
        return True
