from dataclasses import dataclass


@dataclass(frozen=True)
class EarlyStoppingConfig:
    max_epochs: int = 300
    min_epochs: int = 50
    eval_interval: int = 5
    patience: int = 20
    min_delta: float = 0.001

    def __post_init__(self):
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        if not 0 <= self.min_epochs <= self.max_epochs:
            raise ValueError("min_epochs must be between 0 and max_epochs")
        if self.eval_interval < 1 or self.patience < 1:
            raise ValueError("eval_interval and patience must be positive")
        if self.min_delta < 0:
            raise ValueError("min_delta must be non-negative")


class EarlyStopping:

    def __init__(self, config: EarlyStoppingConfig | None = None):
        self.config = config or EarlyStoppingConfig()
        self.best_score = None
        self.best_epoch = 0
        self.best_state = None
        self.evaluations = 0

    def due(self, epoch: int) -> bool:
        return epoch % self.config.eval_interval == 0 or epoch == self.config.max_epochs

    def update(self, epoch: int, score: float, state=None):
        improved = (
            self.best_score is None
            or score > self.best_score + self.config.min_delta
        )
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.best_state = state
        self.evaluations += 1
        stop = (
            epoch >= self.config.min_epochs
            and epoch - self.best_epoch >= self.config.patience
        )
        return stop, improved
