"""
RAG pipeline: TF-IDF vectorization + cosine similarity retrieval.
No heavy ML dependencies — uses sklearn and numpy only.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, top_k: int = 3):
        self.top_k = top_k
        self._docs: list[Document] = []
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self._matrix = None
        self._fitted = False

    def ingest(self, docs: list[Document]):
        self._docs.extend(docs)
        self._refit()

    def _refit(self):
        if not self._docs:
            return
        corpus = [d.content for d in self._docs]
        self._matrix = self._vectorizer.fit_transform(corpus)
        self._fitted = True

    def retrieve(self, query: str) -> list[Document]:
        if not self._fitted or not self._docs:
            return []
        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).flatten()
        top_idx = np.argsort(scores)[::-1][: self.top_k]
        return [self._docs[i] for i in top_idx if scores[i] > 0.01]

    def format_context(self, query: str) -> str:
        docs = self.retrieve(query)
        if not docs:
            return ""
        parts = []
        for doc in docs:
            tag = doc.metadata.get("type", "doc")
            parts.append(f"[{tag.upper()}] {doc.content}")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Seed knowledge base — brand guidelines, persona profiles, campaign history
# ---------------------------------------------------------------------------

SEED_DOCS = [
    Document(
        id="brand-voice",
        content=(
            "Brand Voice Guidelines: Our brand is confident, approachable, and data-driven. "
            "Tone: professional yet conversational. Avoid jargon. Use active voice. "
            "Key messages: speed, reliability, measurable ROI. Target audience: mid-market B2B SaaS buyers."
        ),
        metadata={"type": "brand"},
    ),
    Document(
        id="persona-marketing-mgr",
        content=(
            "Persona — Marketing Manager (Maya): Age 32, 5 years in demand gen. "
            "Pain points: proving attribution, managing agency relationships, tight budgets. "
            "Goals: increase MQLs by 40%, lower CPL to under $80. "
            "Preferred channels: LinkedIn ads, email nurture, webinars."
        ),
        metadata={"type": "persona"},
    ),
    Document(
        id="persona-cmo",
        content=(
            "Persona — CMO (David): Age 45, reports to CEO. "
            "Pain points: board-level ROI visibility, brand consistency across markets. "
            "Goals: 3x pipeline from digital, enter 2 new verticals. "
            "Preferred formats: executive dashboards, quarterly business reviews."
        ),
        metadata={"type": "persona"},
    ),
    Document(
        id="campaign-q1-results",
        content=(
            "Q1 2026 Campaign Results: Paid search CTR 4.2% (industry avg 2.1%). "
            "Email open rate 31%, click-through 8.4%. LinkedIn CPL $94 (target $80). "
            "Top converting keyword cluster: 'marketing automation ROI'. "
            "Worst performer: broad match brand terms (wasted spend 22%)."
        ),
        metadata={"type": "analytics"},
    ),
    Document(
        id="competitor-intel",
        content=(
            "Competitor Analysis: Competitor A dominates 'CRM integration' keywords (avg pos 1.2). "
            "Competitor B runs aggressive LinkedIn retargeting at $12 CPM. "
            "Gap opportunity: 'AI marketing analytics' cluster — low competition, high intent. "
            "Our share of voice in email marketing: 18% (up from 11% in Q4 2025)."
        ),
        metadata={"type": "competitive"},
    ),
    Document(
        id="seo-strategy",
        content=(
            "SEO Strategy 2026: Focus on topical clusters: (1) Marketing Attribution, "
            "(2) AI in Marketing, (3) B2B Demand Generation. "
            "Priority pages: /roi-calculator, /case-studies, /integrations. "
            "Target: 60% organic traffic growth. Current DR: 52, target DR: 65 by Q4. "
            "Quick wins: fix 47 broken internal links, add FAQ schema to top 10 pages."
        ),
        metadata={"type": "seo"},
    ),
    Document(
        id="email-templates",
        content=(
            "High-performing email patterns: Subject lines with numbers outperform by 26%. "
            "Personalization token {first_name} in subject = +18% open rate. "
            "Best send times: Tuesday 10am, Thursday 2pm (local time). "
            "CTA best practices: single CTA per email, button over text link, action-oriented verbs. "
            "Unsubscribe rate spikes above 4 emails/month per segment."
        ),
        metadata={"type": "playbook"},
    ),
    Document(
        id="budget-allocation",
        content=(
            "2026 Marketing Budget Allocation: Total $1.2M. "
            "Paid search: 35% ($420K). Paid social: 25% ($300K). "
            "Content/SEO: 15% ($180K). Events/webinars: 10% ($120K). "
            "Email/automation: 8% ($96K). ABM: 7% ($84K). "
            "Q2 directive: shift 5% from paid social to ABM based on Q1 pipeline quality."
        ),
        metadata={"type": "budget"},
    ),
]
