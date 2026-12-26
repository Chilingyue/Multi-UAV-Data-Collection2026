
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

class QNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)

class TriggerDDQN:
    def __init__(
        self,
        state_dim: int = 5,
        action_dim: int = 2,
        gamma: float = 0.95,
        lr: float = 1e-3,
        buffer_size: int = 50000,
        batch_size: int = 128,
        target_update: int | None = 500,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.9995,
        device: str | None = None,
        seed: int = 0,
    ):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update

        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.q = QNet(state_dim, action_dim).to(self.device)
        self.q_tgt = QNet(state_dim, action_dim).to(self.device)
        self.q_tgt.load_state_dict(self.q.state_dict())
        self.q_tgt.eval()

        self.opt = optim.Adam(self.q.parameters(), lr=lr)
        self.replay = deque(maxlen=buffer_size)
        self.step = 0

    def select_action(self, s: np.ndarray, eps: float | None = None) -> int:
        e = self.eps if eps is None else eps
        if random.random() < e:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            x = torch.tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
            qv = self.q(x)
            return int(torch.argmax(qv, dim=1).item())

    def store(self, s, a, r, s2, done):
        self.replay.append((np.array(s, dtype=np.float32),
                            int(a),
                            float(r),
                            np.array(s2, dtype=np.float32),
                            bool(done)))

    def update(self):
        if len(self.replay) < self.batch_size:
            return

        batch = random.sample(self.replay, self.batch_size)
        s, a, r, s2, done = zip(*batch)

        s = torch.tensor(np.stack(s), dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32, device=self.device).unsqueeze(1)
        s2 = torch.tensor(np.stack(s2), dtype=torch.float32, device=self.device)
        done = torch.tensor(done, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_sa = self.q(s).gather(1, a)

        with torch.no_grad():
            a_star = torch.argmax(self.q(s2), dim=1, keepdim=True)
            q_tgt = self.q_tgt(s2).gather(1, a_star)
            y = r + (1.0 - done) * self.gamma * q_tgt

        loss = (y - q_sa).pow(2).mean()

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        self.step += 1
        if self.target_update is not None and self.step % self.target_update == 0:
            self.q_tgt.load_state_dict(self.q.state_dict())

        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def reset_epsilon(self, eps: float = 1.0):
        self.eps = eps
