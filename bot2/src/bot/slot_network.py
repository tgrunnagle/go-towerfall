"""The slot network: a policy network that reads the observation's slots with shared
weights.

`SlotExtractor` is a features extractor for SB3's `MlpPolicy`. One encoder per kind
of slot (players, arrows, items) reads every slot of its kind, and a small
convolution reads the two map patches. The policy's own hidden layers follow it.
`NetworkConfig.kind` `slots` builds it, one for the actor and one for the critic.

`bot.training.lineups.numpy_policy` runs the same function in numpy; change both
together.

A saved model refers to `SlotExtractor` by its module and name, so neither may
change while a model that uses it is to be loaded, nor may the network's shape. The
Bot Service loads such models without the training packages: import none here.
"""

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from bot.observation.egocentric import DEFAULT_EGOCENTRIC_CONFIG

SLOT_UNITS = 64
"""Units of each of an encoder's two layers."""

ORDERED_ARROWS = 2
"""The nearest arrows, whose encodings are also kept one by one."""

PATCH_CHANNELS = (16, 32)
PATCH_KERNEL = 3
PATCH_STRIDES = (1, 2)
PATCH_UNITS = 128
"""The convolutions over the map patches (without padding), and the layer after."""


def _encoder(slot_size: int) -> nn.Sequential:
    """The layers every slot of one kind goes through."""
    return nn.Sequential(
        nn.Linear(slot_size, SLOT_UNITS),
        nn.ReLU(),
        nn.Linear(SLOT_UNITS, SLOT_UNITS),
        nn.ReLU(),
    )


def _encode(encoder: nn.Sequential, slots: torch.Tensor) -> torch.Tensor:
    """Each slot's encoding, zero for a slot whose `present` (its first value) is 0."""
    return encoder(slots) * slots[..., :1]


class SlotExtractor(BaseFeaturesExtractor):
    """The slot network up to the policy's hidden layers.

    Its features are the own state, the players' encodings in order, those of the
    `ORDERED_ARROWS` nearest arrows in order, the sum over all arrows, the sum over
    the items, and the map patches' layer.
    """

    def __init__(self, observation_space: spaces.Box) -> None:
        """Create the encoders.

        Raises:
            ValueError: If the space is not the egocentric observation's
        """
        config = DEFAULT_EGOCENTRIC_CONFIG
        if observation_space.shape != (config.total_size,):
            raise ValueError(
                f"The slot network reads the {config.total_size} values of the "
                f"egocentric observation, got shape {observation_space.shape}"
            )
        encodings = config.max_other_players + ORDERED_ARROWS + 2
        super().__init__(
            observation_space,
            config.own_size + encodings * SLOT_UNITS + PATCH_UNITS,
        )
        self.players = _encoder(config.per_player_size)
        self.arrows = _encoder(config.per_arrow_size)
        self.items = _encoder(config.per_item_size)
        side = config.patch_cells
        for stride in PATCH_STRIDES:
            side = (side - PATCH_KERNEL) // stride + 1
        first, second = PATCH_CHANNELS
        self.patches = nn.Sequential(
            nn.Conv2d(2, first, PATCH_KERNEL, PATCH_STRIDES[0]),
            nn.ReLU(),
            nn.Conv2d(first, second, PATCH_KERNEL, PATCH_STRIDES[1]),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(second * side * side, PATCH_UNITS),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        sections = DEFAULT_EGOCENTRIC_CONFIG.sections(observations)
        arrows = _encode(self.arrows, sections.arrows)
        return torch.cat(
            [
                sections.own,
                _encode(self.players, sections.players).flatten(1),
                arrows[:, :ORDERED_ARROWS].flatten(1),
                arrows.sum(dim=1),
                _encode(self.items, sections.items).sum(dim=1),
                self.patches(sections.patches),
            ],
            dim=1,
        )
