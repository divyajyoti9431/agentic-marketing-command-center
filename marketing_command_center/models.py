from pydantic import BaseModel
from typing import Any


class CommandRequest(BaseModel):
    query: str
    session_id: str = "default"


class CommandResponse(BaseModel):
    session_id: str
    routing: dict[str, Any]
    agent_outputs: dict[str, str]
    synthesis: str


class IngestRequest(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any] = {}


class CampaignUpsertRequest(BaseModel):
    campaign_id: str
    data: dict[str, Any]
