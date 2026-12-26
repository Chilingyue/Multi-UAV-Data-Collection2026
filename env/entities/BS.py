from env.utils.comm_utils import is_within_range
from env.config import M, U2B_COMM_RANGE

class BaseStation:
    def __init__(self, bs_id, position, comm_range=U2B_COMM_RANGE, max_bandwidth=10e6):
        self.bs_id = bs_id
        self.position = position
        self.comm_range = comm_range
        self.max_bandwidth = max_bandwidth
        self.connected_drones = []
        self.global_info = {}
        self.collected_data = {}
        self._ddqn_summary = None
        self.fairness_weights = {i+1: 1.0 for i in range(M)}
        self.unserved_gus = set(range(1, M+1))
        self.denom_total_per_gu = {}
        self.served_threshold = 0.05
        self.total_denom=0

    def connect_drone(self, drone):
        if is_within_range(self.position, drone.position, self.comm_range):
            if drone not in self.connected_drones:
                self.connected_drones.append(drone)
            return True
        return False

    def receive_data(self, drone, data_amount, gu_id):
        if drone in self.connected_drones:
            prev = self.collected_data.get(gu_id, 0.0)
            newv = prev + data_amount
            self.collected_data[gu_id] = newv
            self._ddqn_summary = None

            denom = getattr(self, "denom_total_per_gu", {}).get(gu_id, 0.0)
            served_thresh = getattr(self, "served_threshold", 0.05)
            if denom > 0 and (newv / denom) >= served_thresh:
                self.unserved_gus.discard(gu_id)

            return True
        return False

    def update_global_info(self, drones):
        for drone in drones:
            connected = list(getattr(drone, "connected_gus", []))
            if not connected and getattr(drone, "connected_gu", None) is not None:
                connected = [drone.connected_gu]
            for gu in connected:
                self.global_info[gu.user_id] = {
                    'position': gu.position,
                    'data_demand': gu.current_buffer,
                    'wait_time': gu.wait_time
                }

    def update_fairness_weights(self):
        all_vals = [self.collected_data.get(i, 0.0) for i in range(1, M+1)]
        if not all_vals:
            return
        min_data = min(all_vals)
        for gu_id in range(1, M+1):
            collected = self.collected_data.get(gu_id, 0.0)
            self.fairness_weights[gu_id] = max(0.1, 1.0 + (min_data - collected) / (abs(min_data) + 1e-6))
