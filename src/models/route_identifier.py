"""Route classification model."""

from typing import Literal

from pydantic import BaseModel


class RouteIdentifier(BaseModel):
    """Structured output for the classify_query node."""

    route: Literal["index", "general", "search"]
