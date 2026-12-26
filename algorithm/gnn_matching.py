
from dataclasses import dataclass, field
from math import dist as distance

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithm.service_plan import EMPTY_BITS, ParallelServicePlan
from env.config import d_min, x_max, y_max
from env.utils.comm_utils import calculate_a2a_path_loss, calculate_a2g_path_loss, calculate_distance

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _unit_interval(value):
    return min(max(float(value), 0.0), 1.0)


@dataclass(slots=True)
class EdgeSample:
    drone_idx: int
    target_idx: int
    features: np.ndarray


class BipartiteMessagePassingGNN(nn.Module):
    def __init__(self, edge_dim: int, source_dim: int = 5, target_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.source_encoder = nn.Linear(source_dim, hidden_dim)
        self.target_encoder = nn.Linear(target_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.source_to_target = nn.Linear(hidden_dim * 2, hidden_dim)
        self.target_to_source = nn.Linear(hidden_dim * 2, hidden_dim)
        self.source_update = nn.Linear(hidden_dim * 2, hidden_dim)
        self.target_update = nn.Linear(hidden_dim * 2, hidden_dim)
        self.edge_score = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, source_features, target_features, edge_features, source_index, target_index):
        source_h = F.relu(self.source_encoder(source_features))
        target_h = F.relu(self.target_encoder(target_features))
        edge_h = F.relu(self.edge_encoder(edge_features))

        source_msg = F.relu(self.source_to_target(torch.cat([source_h[source_index], edge_h], dim=1)))
        target_msg = F.relu(self.target_to_source(torch.cat([target_h[target_index], edge_h], dim=1)))

        agg_target = torch.zeros_like(target_h)
        agg_source = torch.zeros_like(source_h)
        agg_target.index_add_(0, target_index, source_msg)
        agg_source.index_add_(0, source_index, target_msg)

        target_count = torch.zeros((target_h.shape[0], 1), device=target_h.device)
        source_count = torch.zeros((source_h.shape[0], 1), device=source_h.device)
        ones = torch.ones((edge_h.shape[0], 1), device=edge_h.device)
        target_count.index_add_(0, target_index, ones)
        source_count.index_add_(0, source_index, ones)
        agg_target = agg_target / target_count.clamp_min(1.0)
        agg_source = agg_source / source_count.clamp_min(1.0)

        source_h = F.relu(self.source_update(torch.cat([source_h, agg_source], dim=1)))
        target_h = F.relu(self.target_update(torch.cat([target_h, agg_target], dim=1)))

        edge_context = torch.cat([source_h[source_index], target_h[target_index], edge_h], dim=1)
        return self.edge_score(edge_context)

@dataclass
class MatchingProfile:
    graph_ns: list[int] = field(default_factory=list)
    assignment_ns: list[int] = field(default_factory=list)
    solver_ns: list[int] = field(default_factory=list)
    gnn_scoring_ns: list[int] = field(default_factory=list)
    gnn_forward_ns: list[int] = field(default_factory=list)
    assignment_samples: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

class GraphPolicy(BipartiteMessagePassingGNN):

    def __init__(self, edge_dim):
        super().__init__(edge_dim=edge_dim + 5)
        self.edge_score[-1] = torch.nn.Linear(self.edge_score[-1].in_features, 5)

    def forward(self, sources, targets, edges, src, dst):
        context = super().forward(sources, targets, edges, src, dst)
        gates = torch.nn.functional.softplus(context)
        return (gates * edges[:, -5:]).sum(-1, keepdim=True)


@dataclass
class _Decision:
    slot: int
    inputs: tuple
    allowed: torch.Tensor
    sample: torch.Tensor


class GNNMatcher:

    def __init__(self, edge_feat_dim=7, lr=3e-4, exploration_std=0.008):
        if not np.isfinite(exploration_std) or exploration_std <= 0:
            raise ValueError("exploration_std must be positive")
        self.model = GraphPolicy(edge_dim=edge_feat_dim).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.exploration_std = exploration_std
        self.last_matching_matrix = None
        self._trajectory: list[_Decision] = []
        self._baseline = None
        self._episodes = 0
        self.updates = 0
        self.last_return = self.last_loss = self.last_grad_norm = 0.
        self.last_decisions = 0

    def empty_matching_matrix(self, drones, ground_users):
        return np.zeros((len(drones), len(ground_users) + 1), dtype=np.float32)

    def _source_node_features(self, drones,noise=False):
        features = []
        for drone in drones:
            x, y, z = drone.position
            if noise:
                if np.random.random() > 0.8:
                    x, y, z = 0, 0, 0
                else:
                    x += np.random.normal(0, 0.05 * 2000)
                    y += np.random.normal(0, 0.05 * 2000)
                    z += np.random.normal(0, 0.05 * 200)
            buffer_ratio = drone.current_buffer / max(drone.buffer_capacity, 1e-6)
            features.append([
                float(x) / 2000.0,
                float(y) / 2000.0,
                float(z) / 200.0,
                _unit_interval(buffer_ratio),
                1.0 if drone.is_active else 0.0,
            ])
        return np.array(features, dtype=np.float32)

    @staticmethod
    def _service_fraction(gu, bs):
        denom = bs.denom_total_per_gu.get(gu.user_id, 0.)
        if denom <= 0:
            return 0.
        plan = getattr(bs, "service_plan", None)
        if isinstance(plan, ParallelServicePlan):
            return _unit_interval(plan.shares[gu.user_id])
        if plan is not None:
            return _unit_interval(1. - plan.remaining[gu.user_id] / (denom * plan.step)
                                  + plan.level[gu.user_id])
        return _unit_interval(bs.collected_data.get(gu.user_id, 0.) / denom)

    def _target_node_features(self, ground_users, bs,noise=False):
        features = []
        for gu in ground_users:
            x, y, z = gu.position
            if noise:
                if np.random.random() > 0.8:
                    x, y, z = 0, 0, 0
                else:
                    x += np.random.normal(0, 0.05 * 2000)
                    y += np.random.normal(0, 0.05 * 2000)
                    z += np.random.normal(0, 0.05 * 200)
            progress = self._service_fraction(gu, bs)
            buffer_ratio = gu.current_buffer / max(gu.buffer_capacity, 1e-6)
            features.append([
                float(x) / 2000.0,
                float(y) / 2000.0,
                float(z) / 200.0,
                1.0,
                0.0,
                _unit_interval(buffer_ratio),
                _unit_interval(getattr(gu, "wait_time", 0.0) / 1000.0),
                _unit_interval(progress),
            ])

        bx, by, bz = bs.position
        features.append([
            float(bx) / 2000.0,
            float(by) / 2000.0,
            float(bz) / 200.0,
            0.0,
            1.0,
            0.0,
            0.0,
            _unit_interval(bs.comm_range / 1000.0),
        ])
        return np.array(features, dtype=np.float32)

    def _edge_tensors(self, drones, ground_users, bs, edges,noise):
        source_features = torch.FloatTensor(self._source_node_features(drones,noise)).to(device)
        target_features = torch.FloatTensor(self._target_node_features(ground_users, bs,noise)).to(device)
        edge_features = torch.FloatTensor(np.stack([edge.features for edge in edges])).to(device)
        source_index = torch.LongTensor([edge.drone_idx for edge in edges]).to(device)
        target_index = torch.LongTensor([edge.target_idx for edge in edges]).to(device)
        return source_features, target_features, edge_features, source_index, target_index

    def build_bipartite_graph(self, drones, ground_users, bs, use_data_rate: bool = True):
        edges: list[EdgeSample] = []
        bs_target_idx = len(ground_users)
        plan = bs.service_plan
        span = distance((0, 0), (x_max, y_max))
        min_level = min(plan.level.values(), default=0)

        max_rate = max((gu.data_rate for gu in ground_users), default=1.0)
        user_features = []
        for gu in ground_users:
            progress = self._service_fraction(gu, bs)
            visit = min(plan.remaining[gu.user_id], 3 * plan.slot_payload)
            shortfall = 1. - _unit_interval(gu.current_buffer / max(visit, EMPTY_BITS))
            user_features.append((
                _unit_interval(gu.current_buffer / max(gu.buffer_capacity, 1e-6)),
                _unit_interval(getattr(gu, "wait_time", 0.0) / 1000.0),
                1.0 - _unit_interval(progress),
                _unit_interval(gu.data_rate / max(max_rate, 1e-12)) if use_data_rate else 0.0,
                shortfall, plan.level[gu.user_id] - min_level, distance(gu.position[:2], bs.position[:2]),
            ))

        for d_idx, drone in enumerate(drones):
            if not drone.is_active:
                continue

            drone_buf_ratio = _unit_interval(drone.current_buffer / max(drone.buffer_capacity, 1e-6))
            home = distance(drone.position[:2], bs.position[:2])
            load = _unit_interval(drone_buf_ratio / plan.force_upload_ratio)
            for g_idx, gu in enumerate(ground_users):
                dist = calculate_distance(drone.position, gu.position)
                pl = calculate_a2g_path_loss(drone.position, gu.position)
                buf_norm, wait_norm, deficit, rate_norm, shortfall, level, radius = user_features[g_idx]
                keep = plan.focus.get(drone.drone_id) == gu.user_id
                features = np.array([
                    dist / 3000.0, buf_norm, wait_norm, deficit,
                    pl / 200.0, drone_buf_ratio, rate_norm,
                    -distance(drone.position[:2], gu.position[:2]) / span,
                    -shortfall, -level, float(keep), (2 * load - 1) * (home - radius) / span,
                ], dtype=np.float32)
                edges.append(EdgeSample(d_idx, g_idx, features))

            bs_dist = calculate_distance(drone.position, bs.position)
            bs_pl = calculate_a2a_path_loss(drone.position, bs.position)
            bs_features = np.array([
                bs_dist / 3000.0,
                0.0,
                0.0,
                0.0,
                bs_pl / 200.0,
                drone_buf_ratio,
                1.0,
                -bs_dist / span,
                load - 1.,
                0., float(drone.drone_id in plan.returning), 0.,
            ], dtype=np.float32)
            edges.append(EdgeSample(d_idx, bs_target_idx, bs_features))

        return edges

    @staticmethod
    def _blocked_visits(plan, drones, drone):
        if not hasattr(plan, "_failed_visits"):
            plan._failed_visits = {}
        uid = drone.drone_id
        neighbors = tuple((d.drone_id, tuple(d.position)) for d in drones
                          if d is not drone and distance(d.position, drone.position) < 2 * d_min)
        geometry = (tuple(drone.position), neighbors)
        previous, blocked = plan._failed_visits.get(uid, (None, set()))
        if not neighbors or geometry != previous:
            blocked = set()
        if uid in plan.blocked:
            blocked.add(plan.blocked[uid])
        plan._failed_visits[uid] = (geometry, blocked)
        return blocked

    @staticmethod
    def _allowed_edges(drones, ground_users, bs):
        allowed = np.zeros((len(drones), len(ground_users) + 1), dtype=bool)
        plan = getattr(bs, "service_plan", None)
        if isinstance(plan, ParallelServicePlan):
            eligible = np.array([plan.remaining[gu.user_id] > EMPTY_BITS for gu in ground_users])
        else:
            eligible = True
        for j, drone in enumerate(drones):
            if not drone.is_active:
                continue
            loaded = drone.current_buffer > EMPTY_BITS
            can_visit = bool(ground_users) and (
                plan is None or any(plan.mask(drone, ground_users[0])[2:]))
            allowed[j, :-1] = can_visit and eligible
            if can_visit and plan is not None:
                blocked = GNNMatcher._blocked_visits(plan, drones, drone)
                if blocked:
                    allowed[j, :-1] &= [gu.user_id not in blocked for gu in ground_users]
            allowed[j, -1] = loaded and not allowed[j, :-1].any()
        return allowed

    @staticmethod
    def _decode(scores, allowed):
        result = np.zeros(allowed.shape, dtype=np.float32)
        rows = np.flatnonzero(allowed.any(axis=1))
        if not rows.size:
            return result
        values = np.full(allowed.shape, -np.inf)
        values[allowed] = scores
        if not np.isfinite(values[allowed]).all():
            raise FloatingPointError("Non-finite GNN score")
        penalty = (2 * len(rows) + 1) * max(1., np.abs(scores).max())
        cost = np.full((len(rows), allowed.shape[1] + len(rows)), penalty)
        cost[:, :allowed.shape[1]] = -values[rows]
        left, right = linear_sum_assignment(cost)
        real = right < allowed.shape[1]
        result[rows[left[real]], right[real]] = 1.
        return result

    def _means(self, inputs, valid):
        src = inputs[-2][valid]
        scores = self.model(*inputs).squeeze(-1)[valid]
        total = scores.new_zeros(len(inputs[0])).index_add_(0, src, scores)
        count = torch.zeros_like(total).index_add_(0, src, torch.ones_like(scores))
        return scores - (total / count.clamp_min(1))[src]

    @torch.no_grad()
    def _assign(self, drones, ground_users, bs, edges, noise, slot):
        allowed = self._allowed_edges(drones, ground_users, bs)
        available = np.zeros_like(allowed)
        for edge in edges:
            available[edge.drone_idx, edge.target_idx] = True
        allowed &= available
        if not allowed.any():
            self.last_matching_matrix = self.empty_matching_matrix(drones, ground_users)
            return [None] * len(drones)

        inputs = self._edge_tensors(drones, ground_users, bs, edges, noise)
        src, dst = inputs[-2:]
        valid = torch.as_tensor(allowed, device=device)[src, dst]
        scores = self._means(inputs, valid)
        if slot is not None:
            scores = scores + self.exploration_std * torch.randn_like(scores)
            self._trajectory.append(_Decision(slot, inputs, valid, scores))

        flat = np.empty(allowed.shape, dtype=np.float64)
        flat[src[valid].cpu().numpy(), dst[valid].cpu().numpy()] = scores.cpu().numpy()
        self.last_matching_matrix = self._decode(flat[allowed], allowed)
        assignments = [None] * len(drones)
        targets = [*ground_users, bs]
        for j, i in zip(*self.last_matching_matrix.nonzero()):
            assignments[j] = targets[i]
        return assignments

    def sample_assignments(self, drones, ground_users, bs, edges, noise=False, *, slot):
        return self._assign(drones, ground_users, bs, edges, noise, slot)

    def infer_assignments(self, drones, ground_users, bs, edges, noise=False):
        return self._assign(drones, ground_users, bs, edges, noise, None)

    def finish_episode(self, rewards):
        rewards = np.asarray(rewards, dtype=np.float64)
        if rewards.ndim != 1 or not rewards.size or not np.isfinite(rewards).all():
            raise ValueError("Expected a finite nonempty reward sequence")
        returns = np.cumsum(rewards[::-1])[::-1]
        if self._baseline is None:
            self._baseline = np.zeros_like(returns)
        if returns.shape != self._baseline.shape:
            raise ValueError("The mission horizon changed during training")
        self.last_return = float(returns[0])
        self.last_decisions = len(self._trajectory)
        self.last_loss = self.last_grad_norm = 0.
        self.optimizer.zero_grad(set_to_none=True)
        for decision in self._trajectory:
            t = decision.slot
            advantage = float(returns[t] - self._baseline[t])
            if advantage == 0.:
                continue
            means = self._means(decision.inputs, decision.allowed)
            policy = torch.distributions.Normal(means, self.exploration_std)
            log_prob = policy.log_prob(decision.sample).sum()
            loss = -advantage * log_prob / len(rewards)
            loss.backward()
            self.last_loss += loss.detach().item()
        if any(p.grad is not None for p in self.model.parameters()):
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.last_grad_norm = float(norm)
            self.optimizer.step()
            self.updates += 1
        self._baseline += (1. if self._episodes == 0 else .1) * (returns - self._baseline)
        self._episodes += 1
        self._trajectory.clear()
