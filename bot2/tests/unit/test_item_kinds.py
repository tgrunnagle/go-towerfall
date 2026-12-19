"""The item kinds of the observation against the backend's.

The backend's `TestItemKinds_MatchBotObservation` makes the same comparison from the
other side, since CI runs only the components whose files a PR changes.
"""

import re
from pathlib import Path

from bot.models.constants import ARROW_ITEM_KINDS, ITEM_KINDS

_REPO = Path(__file__).resolve().parents[3]
_GAME_OBJECTS = _REPO / "backend" / "pkg" / "server" / "game_objects"
_CONSTANTS = _REPO / "backend" / "pkg" / "server" / "constants" / "constants.go"


def _backend_kinds() -> list[tuple[str, str]]:
    """(kind, type) of each entry of the backend's itemKinds, in its order."""
    names = dict(
        re.findall(
            r"^\s*(ItemKind\w+)\s*=\s*\"(\w+)\"",
            _CONSTANTS.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )
    entries = re.findall(
        r"Kind:\s*constants\.(ItemKind\w+),\s*Type:\s*(ItemType\w+),",
        (_GAME_OBJECTS / "item_kinds.go").read_text(encoding="utf-8"),
    )
    return [(names[name], item_type) for name, item_type in entries]


class TestItemKinds:
    """AC1.6: the kinds the observation one-hot encodes are the backend's."""

    def test_match_backend(self) -> None:
        backend = _backend_kinds()
        assert backend, "found no item kinds in item_kinds.go"
        assert ITEM_KINDS == tuple(kind for kind, _ in backend)
        assert ARROW_ITEM_KINDS == tuple(
            kind for kind, item_type in backend if item_type == "ItemTypeArrow"
        )
