import math

from env.config import BITS_PER_MB, d_min, x_max, y_max
from env.utils.comm_utils import (calculate_a2a_path_loss, calculate_a2a_rate,
                                  calculate_a2g_path_loss, calculate_a2g_rate,
                                  calculate_distance)

FORCE_UPLOAD_BUFFER_RATIO = .014
EMPTY_BITS = 1e-5


class ServicePlan:
    force_upload_ratio = FORCE_UPLOAD_BUFFER_RATIO
    min_upload_bits = 6 * BITS_PER_MB

    def __init__(self, bs, drones, users, horizon, slot_seconds, weight):
        self.bs = bs
        self.drones = drones
        self.horizon = horizon
        self.slot_seconds = slot_seconds
        self.seconds_left = horizon
        self.returning = set()
        self.focus = {}
        self.hover_cache = {}
        self.rematch = False
        self.blocked = {}
        self.remaining = {}
        self.level = {}
        self.busy_users = set()
        self.weight = weight
        self.sites = self._upload_sites()
        self.rates = {i: calculate_a2a_rate(calculate_a2a_path_loss(p, bs.position))
                      for i, p in self.sites.items()}
        altitude = drones[0].flight_altitude
        rx = calculate_a2g_rate(calculate_a2g_path_loss((0, 0, altitude), (0, 0, 0)))
        self.slot_payload = rx * slot_seconds
        tx = min(self.rates.values())
        budget = horizon * len(drones) / (1 / rx + 1 / tx)
        travel = math.sqrt(x_max * y_max * len(users)) / drones[0].max_speed
        usable = max(.30, .74 - travel / (horizon * len(drones)))
        self.step = min(1., usable * budget / max(bs.total_denom, 1.))
        bs.service_plan = self

    def _upload_sites(self):
        x, y, _ = self.bs.position
        n = len(self.drones)
        corner = x in (0, x_max) or y in (0, y_max)
        spacing = math.pi / (2 * max(n - 1, 1)) if corner else 2 * math.pi / n
        radius = (d_min + 6) / (2 * math.sin(spacing / 2)) if n > 1 else 0.
        sites = {}
        for i, drone in enumerate(self.drones):
            angle = i * spacing
            dx, dy = radius * math.cos(angle), radius * math.sin(angle)
            sites[drone.drone_id] = (round(x + (-dx if x == x_max else dx)),
                                     round(y + (-dy if y == y_max else dy)), drone.flight_altitude)
        return sites

    def before_slot(self, seconds_left):
        self.seconds_left = seconds_left
        self.busy_users.clear()
        committed = self.bs.collected_data.copy()
        for d in self.drones:
            if d.is_active:
                for uid, bits in d.buffer_gu_ids.items():
                    committed[uid] = committed.get(uid, 0.) + bits
        self._allocate(committed)

    def _allocate(self, committed):
        for uid, demand in self.bs.denom_total_per_gu.items():
            first = demand * self.step
            bits = committed.get(uid, 0.)
            extra = first * max(.25, self.weight ** 2)
            level = 0 if bits + EMPTY_BITS < first else 1 + int((bits + EMPTY_BITS - first) / extra)
            self.level[uid] = level
            self.remaining[uid] = max(0., first + level * extra - bits)

    def reserve(self, user, bits):
        uid = user.user_id
        self.remaining[uid] -= bits
        self.busy_users.add(uid)
        if self.remaining[uid] <= EMPTY_BITS or user.current_buffer <= EMPTY_BITS:
            self.rematch = True
            for i in list(self.focus):
                if self.focus[i] == uid:
                    del self.focus[i]

    def priority(self, drone, user, distance_norm, backlog):
        uid = user.user_id
        repeat_cost = (1 - self.weight) * 10 * self.level[uid]
        keep = self.focus.get(drone.drone_id) == uid
        visit = min(self.remaining[uid], 3 * self.slot_payload)
        ready = min(1., user.current_buffer / max(visit, EMPTY_BITS))
        return (2. + 2.5 * keep - repeat_cost - 4. * distance_norm - 1.5 * (1. - ready)
                + .2 * backlog - (5. if self.blocked.get(drone.drone_id) == uid else 0.))

    def mask(self, drone, target):
        i = drone.drone_id
        site = self.sites[i]
        at_bs = calculate_distance(drone.position, site) < 1.
        payload = drone.current_buffer
        return_time = (calculate_distance(drone.position, site) / drone.max_speed
                       + payload / self.rates[i] + 3 * self.slot_seconds)
        must_return = (i in self.returning or self.seconds_left <= return_time
                       or payload >= self.force_upload_ratio * drone.buffer_capacity)
        can_return = payload > EMPTY_BITS and (must_return or payload >= self.min_upload_bits
                                               or target is self.bs or target is None)
        can_serve = target is not self.bs and target is not None and not must_return
        near = (can_serve and drone.position[2] == drone.flight_altitude
                and math.dist(drone.position[:2], target.position[:2]) <= 35
                and calculate_distance(drone.position, target.position) <= min(
                    drone.comm_range, target.comm_range))
        if not can_return and not can_serve:
            return (True, False, False, False)
        hover = self.hover_cache.get(target.user_id) if can_serve else None
        at_hover = near and hover is not None and calculate_distance(drone.position, hover[1]) < 1.
        return (can_return and not at_bs, can_return and at_bs, can_serve and not at_hover, near)


class ParallelServicePlan(ServicePlan):

    def __init__(self, bs, drones, users, horizon, slot_seconds, weight):
        super().__init__(bs, drones, users, horizon, slot_seconds, weight)
        load = bs.total_denom / len(drones)
        self.force_upload_ratio = min(1., .4 * load / drones[0].buffer_capacity)
        self.min_upload_bits = .7 * self.force_upload_ratio * drones[0].buffer_capacity

        travel = math.sqrt(x_max * y_max * len(users)) / (drones[0].max_speed * len(drones))
        self.target = max(.25, .92 - (.95 - .2 * weight) * travel / horizon)
        self.band = self.target / 3
        self.shares = {}

    def _allocate(self, committed):
        demands = self.bs.denom_total_per_gu
        for uid, demand in demands.items():
            self.shares[uid] = committed.get(uid, 0.) / demand
        extra = self.band * (.15 + .45 * self.weight)
        self.step = min(1., max(self.target, min(self.shares.values()) + extra))
        for uid, share in self.shares.items():
            self.level[uid] = int((share + 1e-12) / self.band)
            self.remaining[uid] = max(0., self.step - share) * demands[uid]
