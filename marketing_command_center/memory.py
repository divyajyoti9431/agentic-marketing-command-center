from collections import defaultdict
from datetime import datetime
from typing import Any
import json


class MemoryStore:
    """Session memory + campaign state store."""

    def __init__(self):
        self._sessions: dict[str, list[dict]] = defaultdict(list)
        self._campaigns: dict[str, dict] = {}
        self._agent_outputs: dict[str, list[dict]] = defaultdict(list)

    # --- Session / conversation memory ---

    def add_message(self, session_id: str, role: str, content: str):
        self._sessions[session_id].append({
            "role": role,
            "content": content,
            "ts": datetime.utcnow().isoformat(),
        })

    def get_history(self, session_id: str, last_n: int = 10) -> list[dict[str, str]]:
        msgs = self._sessions[session_id][-last_n:]
        return [{"role": m["role"], "content": m["content"]} for m in msgs]

    # --- Campaign state ---

    def upsert_campaign(self, campaign_id: str, data: dict[str, Any]):
        if campaign_id not in self._campaigns:
            data["created_at"] = datetime.utcnow().isoformat()
        data["updated_at"] = datetime.utcnow().isoformat()
        self._campaigns[campaign_id] = {**self._campaigns.get(campaign_id, {}), **data}

    def get_campaign(self, campaign_id: str) -> dict | None:
        return self._campaigns.get(campaign_id)

    def list_campaigns(self) -> list[dict]:
        return list(self._campaigns.values())

    # --- Agent output log ---

    def log_agent_output(self, session_id: str, agent: str, output: str):
        self._agent_outputs[session_id].append({
            "agent": agent,
            "output": output,
            "ts": datetime.utcnow().isoformat(),
        })

    def get_agent_outputs(self, session_id: str) -> list[dict]:
        return self._agent_outputs[session_id]
