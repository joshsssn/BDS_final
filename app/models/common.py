"""Models shared by several services."""

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict

ItemT = TypeVar("ItemT")


class Page(BaseModel, Generic[ItemT]):
    """One page of results. `next_cursor` is None on the last page (keyset pagination)."""

    items: list[ItemT]
    next_cursor: str | None = None


class EntityMatch(BaseModel):
    """A name resolved against the full-text indexes `player_name_ft` or `club_name_ft`."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"kind": "player", "id": 8, "name": "Gabriel Souza", "score": 1.38}]}
    )

    kind: Literal["player", "club"]
    id: int
    name: str
    score: float
