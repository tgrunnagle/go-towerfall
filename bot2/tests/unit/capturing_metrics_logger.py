"""A stand-in for MetricsLogger that keeps what it was given, for tests."""

from bot.training.metrics import EpisodeMetrics, TrainingStepMetrics


class CapturingMetricsLogger:
    """Stands in for MetricsLogger and keeps what it was given."""

    def __init__(self) -> None:
        self.training_steps: list[TrainingStepMetrics] = []
        self.episodes: list[EpisodeMetrics] = []
        self.scalars: list[tuple[str, float, int]] = []

    @property
    def episode_count(self) -> int:
        return len(self.episodes)

    def log_training_step(self, step_data: TrainingStepMetrics) -> None:
        self.training_steps.append(step_data)

    def log_episode(self, episode_data: EpisodeMetrics) -> None:
        self.episodes.append(episode_data)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.scalars.append((tag, value, step))

    def log_scalars(self, main_tag: str, values: dict[str, float], step: int) -> None:
        for tag, value in values.items():
            self.scalars.append((f"{main_tag}/{tag}", value, step))

    def close(self) -> None:
        pass
