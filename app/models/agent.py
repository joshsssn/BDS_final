"""Agent models.

Evidence ids use the form `Label:id`, for example `Player:12`, `Transfer:t01`, `Club:4`, `Rumour:r1`,
or `PREDICTED_MOVE:9->5` for a prediction. The verifier checks that each one exists in the graph.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Nature = Literal["verified", "predicted", "rumour"]


class Claim(BaseModel):
    """One statement of the answer, with its level of truth and the graph ids that prove it."""

    text: str
    nature: Nature
    evidence_ids: list[str] = Field(default_factory=list)
    removal_reason: str | None = Field(None, description="Set by the verifier when the claim is removed")

    @model_validator(mode="before")
    @classmethod
    def _accept_common_key_variants(cls, data: Any) -> Any:
        """Accept the key names LLMs commonly use instead of ours (`claim` for `text`, `evidence` for
        `evidence_ids`...). The evaluation saw whole answers lost to such a renamed key. A missing `nature`
        defaults to `verified`: the verifier still checks it against the tools the evidence came from."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for alias in ("claim", "statement", "content", "sentence"):
            if "text" not in data and alias in data:
                data["text"] = data.pop(alias)
        for alias in ("evidence", "citations", "ids", "sources", "evidence_id"):
            if "evidence_ids" not in data and alias in data:
                value = data.pop(alias)
                data["evidence_ids"] = [value] if isinstance(value, str) else value
        data.setdefault("nature", "verified")
        return data


class ToolCall(BaseModel):
    """One step of the agent trace, in call order."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool = True
    summary: str = ""


class AgentAnswer(BaseModel):
    """Answer of the agent: text, checked claims, removed claims and the full tool trace."""

    answer: str
    claims: list[Claim] = Field(default_factory=list)
    removed_claims: list[Claim] = Field(default_factory=list)
    trace: list[ToolCall] = Field(default_factory=list)
    refused: bool = False
    needs_clarification: bool = Field(False, description="True when the answer is a question about an ambiguous name")
