"""
Multi-agent system: Orchestrator + specialist agents (Content, Analytics, SEO).
Uses OpenAI function calling for intelligent routing.
"""

import json
import openai
from .config import AGENT_ROLES, MODEL, MAX_TOKENS
from .memory import MemoryStore
from .rag import RAGPipeline


class BaseAgent:
    def __init__(self, client: openai.OpenAI, rag: RAGPipeline):
        self.client = client
        self.rag = rag

    def _call(self, system: str, messages: list[dict], max_tokens: int = MAX_TOKENS) -> str:
        response = self.client.chat.completions.create(
            model=MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}] + messages,
        )
        return response.choices[0].message.content


class ContentAgent(BaseAgent):
    def run(self, task: str, context: str = "") -> str:
        rag_ctx = self.rag.format_context(task)
        system = AGENT_ROLES["content"]
        if rag_ctx:
            system += f"\n\n---\nRelevant company context:\n{rag_ctx}"
        if context:
            system += f"\n\nOrchestrator notes: {context}"
        return self._call(system, [{"role": "user", "content": task}])


class AnalyticsAgent(BaseAgent):
    def run(self, task: str, context: str = "") -> str:
        rag_ctx = self.rag.format_context(task)
        system = AGENT_ROLES["analytics"]
        if rag_ctx:
            system += f"\n\n---\nRelevant data context:\n{rag_ctx}"
        if context:
            system += f"\n\nOrchestrator notes: {context}"
        return self._call(system, [{"role": "user", "content": task}])


class SEOAgent(BaseAgent):
    def run(self, task: str, context: str = "") -> str:
        rag_ctx = self.rag.format_context(task)
        system = AGENT_ROLES["seo"]
        if rag_ctx:
            system += f"\n\n---\nRelevant SEO context:\n{rag_ctx}"
        if context:
            system += f"\n\nOrchestrator notes: {context}"
        return self._call(system, [{"role": "user", "content": task}])


ROUTING_FUNCTION = {
    "type": "function",
    "function": {
        "name": "route_to_agents",
        "description": (
            "Decide which specialist agents to invoke for this marketing request "
            "and provide each with a focused sub-task."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agents": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent": {
                                "type": "string",
                                "enum": ["content", "analytics", "seo"],
                            },
                            "sub_task": {
                                "type": "string",
                                "description": "Focused instruction for this specific agent",
                            },
                            "context": {
                                "type": "string",
                                "description": "Optional additional context for this agent",
                            },
                        },
                        "required": ["agent", "sub_task"],
                    },
                    "description": "List of agents to invoke with their tasks",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Brief explanation of why these agents were selected",
                },
            },
            "required": ["agents", "reasoning"],
        },
    },
}


class OrchestratorAgent(BaseAgent):
    def __init__(self, client: openai.OpenAI, rag: RAGPipeline, memory: MemoryStore):
        super().__init__(client, rag)
        self.memory = memory
        self.content_agent = ContentAgent(client, rag)
        self.analytics_agent = AnalyticsAgent(client, rag)
        self.seo_agent = SEOAgent(client, rag)

    def _route(self, user_query: str, history: list[dict]) -> dict:
        rag_ctx = self.rag.format_context(user_query)
        system = AGENT_ROLES["orchestrator"]
        if rag_ctx:
            system += f"\n\n---\nRelevant context retrieved:\n{rag_ctx}"

        messages = [{"role": "system", "content": system}] + history + [
            {"role": "user", "content": user_query}
        ]

        response = self.client.chat.completions.create(
            model=MODEL,
            max_tokens=512,
            messages=messages,
            tools=[ROUTING_FUNCTION],
            tool_choice={"type": "function", "function": {"name": "route_to_agents"}},
        )

        tool_call = response.choices[0].message.tool_calls
        if tool_call:
            return json.loads(tool_call[0].function.arguments)

        # Fallback keyword routing
        q = user_query.lower()
        agents = []
        if any(w in q for w in ["write", "copy", "email", "ad", "post", "content", "campaign"]):
            agents.append({"agent": "content", "sub_task": user_query})
        if any(w in q for w in ["metric", "kpi", "analytics", "performance", "data", "roi", "ctr", "cpl"]):
            agents.append({"agent": "analytics", "sub_task": user_query})
        if any(w in q for w in ["seo", "keyword", "rank", "search", "organic", "optimize"]):
            agents.append({"agent": "seo", "sub_task": user_query})
        if not agents:
            agents = [{"agent": "content", "sub_task": user_query}]
        return {"agents": agents, "reasoning": "Keyword-based fallback routing"}

    def run(self, session_id: str, user_query: str) -> dict:
        self.memory.add_message(session_id, "user", user_query)
        history = self.memory.get_history(session_id, last_n=6)[:-1]

        routing = self._route(user_query, history)
        agent_results: dict[str, str] = {}

        for spec in routing["agents"]:
            agent_name = spec["agent"]
            sub_task = spec["sub_task"]
            ctx = spec.get("context", "")

            if agent_name == "content":
                output = self.content_agent.run(sub_task, ctx)
            elif agent_name == "analytics":
                output = self.analytics_agent.run(sub_task, ctx)
            elif agent_name == "seo":
                output = self.seo_agent.run(sub_task, ctx)
            else:
                continue

            agent_results[agent_name] = output
            self.memory.log_agent_output(session_id, agent_name, output)

        synthesis = self._synthesize(user_query, routing["reasoning"], agent_results, history)
        self.memory.add_message(session_id, "assistant", synthesis)

        return {
            "routing": routing,
            "agent_outputs": agent_results,
            "synthesis": synthesis,
            "session_id": session_id,
        }

    def _synthesize(
        self,
        query: str,
        routing_reason: str,
        results: dict[str, str],
        history: list[dict],
    ) -> str:
        if not results:
            return "No agent output was produced."
        if len(results) == 1:
            return next(iter(results.values()))

        parts = [f"**{k.upper()} AGENT:**\n{v}" for k, v in results.items()]
        combined = "\n\n---\n\n".join(parts)

        system = (
            AGENT_ROLES["orchestrator"]
            + "\n\nYou have received outputs from multiple specialist agents. "
            "Synthesize them into a single, cohesive, actionable response. "
            "Remove redundancy. Highlight the most important insights and actions. "
            "Format clearly with headers if helpful."
        )
        messages = [{"role": "system", "content": system}] + history + [
            {
                "role": "user",
                "content": (
                    f"Original request: {query}\n\n"
                    f"Routing rationale: {routing_reason}\n\n"
                    f"Agent outputs to synthesize:\n\n{combined}"
                ),
            }
        ]
        response = self.client.chat.completions.create(
            model=MODEL,
            max_tokens=1500,
            messages=messages,
        )
        return response.choices[0].message.content
