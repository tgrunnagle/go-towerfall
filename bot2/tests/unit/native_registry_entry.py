"""Write native registry entries, as the registry did before the SB3 format.

Native models can no longer be registered or loaded, but registries holding
them still list. This writes such an entry: its metadata and a stand-in
weights file at the path the metadata names.
"""

from datetime import datetime, timezone

from bot.training.registry import (
    ModelMetadata,
    ModelRegistry,
    NetworkArchitecture,
    StorageBackend,
    TrainingMetrics,
)


def add_native_entry(
    registry: ModelRegistry,
    generation: int,
    metrics: TrainingMetrics,
    *,
    hidden_size: int = 16,
    opponent_model_id: str | None = None,
) -> str:
    """Write a native entry for a generation and return its model ID."""
    model_id = ModelRegistry.MODEL_ID_FORMAT.format(generation=generation)
    backend = StorageBackend(registry.registry_path)
    checkpoint = backend.get_checkpoint_path(model_id)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"native weights")
    backend.save_metadata(
        ModelMetadata(
            model_id=model_id,
            generation=generation,
            created_at=datetime.now(timezone.utc),
            training_duration_seconds=1.0,
            opponent_model_id=opponent_model_id,
            training_metrics=metrics,
            hyperparameters={},
            architecture=NetworkArchitecture(
                observation_size=8,
                action_size=4,
                hidden_size=hidden_size,
                actor_hidden=8,
            ),
            checkpoint_path=f"models/{model_id}/model.pt",
        )
    )
    return model_id
