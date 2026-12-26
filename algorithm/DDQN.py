
import random
from collections import deque, namedtuple
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from algorithm.service_plan import FORCE_UPLOAD_BUFFER_RATIO
from env.config import GD_BUFFER_CAPACITY_BITS, UAV_BUFFER_CAPACITY_BITS

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


class DoubleQLAgent:
    def __init__(self,
                 num_gus: int,
                 num_drones: int,
                 order_actions: List[List[int]],
                 state_dim: int = 24,
                 global_state_dim: int = 16,
                 gamma: float = 0.99,
                 lr: float = 5e-4,
                 buffer_capacity: int = 50000,
                 batch_size: int = 128,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.995,
                 target_update_interval: int | None = 50,
                 learn_start: int = 5000,
                 max_grad_norm: float = 5.0,
                 *, range_fairness: bool = False):

        self.num_gus = num_gus
        self.num_drones = num_drones
        self.range_fairness = range_fairness

        self.action_dim = 4

        self.order_actions = order_actions
        self.order_action_dim = len(order_actions)

        self.state_dim = state_dim
        self.q_net = QNetwork(state_dim, self.action_dim).to(device)
        self.target_q_net = QNetwork(state_dim, self.action_dim).to(device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.q_optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        self.global_state_dim = global_state_dim
        self.order_q_net = QNetwork(global_state_dim, self.order_action_dim).to(device)
        self.order_target_q_net = QNetwork(global_state_dim, self.order_action_dim).to(device)
        self.order_target_q_net.load_state_dict(self.order_q_net.state_dict())
        self.order_optimizer = optim.Adam(self.order_q_net.parameters(), lr=lr)

        self.buffer = ReplayBuffer(buffer_capacity)
        self.order_buffer = ReplayBuffer(buffer_capacity)

        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_interval = target_update_interval
        self.slot_target_sync_count = 0
        self.train_step = 0
        self.order_train_step = 0

        self.learn_start = learn_start
        self.max_grad_norm = max_grad_norm


    def _service_summary(self, ground_users, bs, M):
        cached = getattr(bs, "_ddqn_summary", None)
        key = (M, self.range_fairness)
        if cached is not None and cached[0] is ground_users and cached[1] == key:
            return cached[2]

        total_collected = sum(bs.collected_data.values())
        total_denom = getattr(bs, "total_denom", 0.0)
        c_s = total_collected / total_denom if total_denom > 0 else 0.0

        fracs = []
        denom_total_per_gu = getattr(bs, "denom_total_per_gu", {})
        for gu in ground_users:
            d_i = denom_total_per_gu.get(gu.user_id, 0.0)
            ci = bs.collected_data.get(gu.user_id, 0.0) / max(d_i, 1e-6) if d_i > 0 else 0.0
            ci = min(1.0, max(0.0, ci))
            fracs.append(ci)

        if self.range_fairness and fracs:
            f_s = 1.0 - (max(fracs) - min(fracs))
        elif fracs:
            s = sum(fracs)
            s2 = sum(i*i for i in fracs)
            f_s = s * s / (M * s2) if s2 > 0 else 1.0
        else:
            f_s = 1.0

        summary = (c_s, f_s)
        bs._ddqn_summary = (ground_users, key, summary)
        return summary

    def get_state(self, drone, ground_users, bs, macro_target,M) -> np.ndarray:
        x, y, z = drone.position
        buf_ratio = drone.current_buffer / max(drone.buffer_capacity, 1e-6)
        bat_ratio = drone.current_battery / drone.battery_capacity

        is_gu = 0.0
        is_bs = 0.0
        is_none = 0.0
        target_dist = 0.0
        target_buf = 0.0
        target_deficit = 0.0

        if macro_target is None:
            is_none = 1.0
        elif macro_target == bs:
            is_bs = 1.0
            target_dist = np.linalg.norm(np.array(drone.position[:2]) - np.array(bs.position[:2]))
        else:
            is_gu = 1.0
            gx, gy, gz = macro_target.position
            target_dist = np.linalg.norm(np.array(drone.position[:2]) - np.array([gx, gy]))
            target_buf = macro_target.current_buffer / macro_target.buffer_capacity
            denom_total_per_gu = getattr(bs, "denom_total_per_gu", {})
            denom_i = denom_total_per_gu.get(macro_target.user_id, 0.0)
            ci = bs.collected_data.get(macro_target.user_id, 0.0) / max(denom_i, 1e-6) if denom_i > 0 else 0.0
            ci = min(1.0, max(0.0, ci))
            target_deficit = 1.0 - ci

        c_s, f_s = self._service_summary(ground_users, bs, M)

        state = np.array([
            x / 2000.0,
            y / 2000.0,
            z / 200.0,
            buf_ratio,
            bat_ratio,
            is_gu,
            is_bs,
            is_none,
            target_dist / 3000.0,
            target_buf,
            target_deficit,
            c_s,
            f_s,
        ], dtype=np.float32)

        if len(state) < self.state_dim:
            state = np.concatenate([state, np.zeros(self.state_dim - len(state), dtype=np.float32)])
        else:
            state = state[:self.state_dim]
        plan = getattr(bs, "service_plan", None)
        if plan is not None and self.state_dim >= 24:
            state[13:16] = (bs.position[0]/2000., bs.position[1]/2000.,
                            plan.seconds_left / plan.horizon)
            state[16] = min(1., buf_ratio / plan.force_upload_ratio)
            if is_gu:
                uid = macro_target.user_id
                state[17] = plan.remaining[uid] / (bs.denom_total_per_gu[uid] * plan.step)
                state[18] = min(plan.level[uid], 1)
            state[19] = drone.drone_id in plan.returning
            state[20:24] = plan.mask(drone, macro_target)
        return state

    def get_global_state(self, drones, ground_users, bs,M) -> np.ndarray:
        uav_bufs = np.array([d.current_buffer for d in drones], dtype=np.float32)
        gu_bufs = np.array([gu.current_buffer for gu in ground_users], dtype=np.float32)

        if len(uav_bufs) > 0:
            uav_mean = float(uav_bufs.mean())
            uav_max = float(uav_bufs.max())
        else:
            uav_mean = uav_max = 0.0

        if len(gu_bufs) > 0:
            gu_mean = float(gu_bufs.mean())
            gu_max = float(gu_bufs.max())
        else:
            gu_mean = gu_max = 0.0

        c_s, f_s = self._service_summary(ground_users, bs, M)

        state = np.array([
            uav_mean / UAV_BUFFER_CAPACITY_BITS,
            uav_max / UAV_BUFFER_CAPACITY_BITS,
            gu_mean / GD_BUFFER_CAPACITY_BITS,
            gu_max / GD_BUFFER_CAPACITY_BITS,
            c_s,
            f_s,
        ], dtype=np.float32)

        if len(state) < self.global_state_dim:
            state = np.concatenate([state, np.zeros(self.global_state_dim - len(state), dtype=np.float32)])
        else:
            state = state[:self.global_state_dim]
        plan = getattr(bs, "service_plan", None)
        upload_ratio = plan.force_upload_ratio if plan is not None else FORCE_UPLOAD_BUFFER_RATIO
        for d in drones:
            k = 6 + 2 * (d.drone_id - 1)
            if k+1 < self.global_state_dim:
                state[k] = d.current_buffer / (d.buffer_capacity * upload_ratio)
                state[k+1] = float(d.current_battery / d.battery_capacity)
        return state


    def select_action(self, state: np.ndarray, epsilon: float = 0.0, valid_actions=None) -> int:
        if epsilon is None:
            epsilon = self.epsilon
        if valid_actions is None:
            valid_actions = list(range(self.action_dim))
        valid_actions = [int(a) for a in valid_actions if 0 <= int(a) < self.action_dim]
        if not valid_actions:
            valid_actions = list(range(self.action_dim))
        if random.random() < epsilon:
            return random.choice(valid_actions)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = self.q_net(state_t).squeeze(0)
            mask = torch.full_like(q_values, float('-inf'))
            mask[torch.LongTensor(valid_actions).to(device)] = 0.0
            q_values = q_values + mask
        return int(q_values.argmax(dim=0).item())

    def get_order_action(self, global_state: np.ndarray, epsilon: float = 0.0) -> int:
        if epsilon is None:
            epsilon = self.epsilon
        if random.random() < epsilon:
            return random.randrange(self.order_action_dim)
        s = torch.FloatTensor(global_state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = self.order_q_net(s)
        return int(q_values.argmax(dim=1).item())


    def update_Q(self):
        if len(self.buffer) < self.batch_size or len(self.buffer) < self.learn_start:
            return

        batch = self.buffer.sample(self.batch_size)
        state_batch = torch.FloatTensor(np.array(batch.state)).to(device)
        action_batch = torch.LongTensor(batch.action).unsqueeze(1).to(device)
        reward_batch = torch.FloatTensor(batch.reward).unsqueeze(1).to(device)
        next_state_batch = torch.FloatTensor(np.array(batch.next_state)).to(device)
        done_batch = torch.FloatTensor(batch.done).unsqueeze(1).to(device)

        q_values = self.q_net(state_batch).gather(1, action_batch)

        with torch.no_grad():
            next_q_online = self.q_net(next_state_batch)
            if self.state_dim >= 24:
                mask = next_state_batch[:, 20:24].bool()
                next_q_online.masked_fill_(~mask & mask.any(dim=1, keepdim=True), -torch.inf)
            next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = self.target_q_net(next_state_batch)
            target_q = next_q_target.gather(1, next_actions)
            y = reward_batch + (1.0 - done_batch) * self.gamma * target_q

        loss = nn.functional.mse_loss(q_values, y)
        self.q_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)

        self.q_optimizer.step()

        self.train_step += 1
        if self.target_update_interval is not None and self.train_step % self.target_update_interval == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())

    def update_order_Q(self):
        if len(self.order_buffer) < self.batch_size or len(self.order_buffer) < self.learn_start:
            return

        batch = self.order_buffer.sample(self.batch_size)
        s_batch = torch.FloatTensor(np.array(batch.state)).to(device)
        a_batch = torch.LongTensor(batch.action).unsqueeze(1).to(device)
        r_batch = torch.FloatTensor(batch.reward).unsqueeze(1).to(device)
        s_next_batch = torch.FloatTensor(np.array(batch.next_state)).to(device)
        done_batch = torch.FloatTensor(batch.done).unsqueeze(1).to(device)

        q_values = self.order_q_net(s_batch).gather(1, a_batch)

        with torch.no_grad():
            next_q_online = self.order_q_net(s_next_batch)
            next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = self.order_target_q_net(s_next_batch)
            target_q = next_q_target.gather(1, next_actions)
            y = r_batch + (1.0 - done_batch) * self.gamma * target_q

        loss = nn.functional.mse_loss(q_values, y)
        self.order_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.order_q_net.parameters(), self.max_grad_norm)

        self.order_optimizer.step()

        self.order_train_step += 1
        if self.target_update_interval is not None and self.order_train_step % self.target_update_interval == 0:
            self.order_target_q_net.load_state_dict(self.order_q_net.state_dict())


    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, float(done))

    def store_order_transition(self, state, action, reward, next_state, done):
        self.order_buffer.push(state, action, reward, next_state, float(done))

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def reset_epsilon(self):
        self.epsilon = self.epsilon_start
