"""Hybrid retrieval: dense (pgvector) + lexical (PostgreSQL FTS), fused with RRF.

In local mode (no embeddings, no external AI), retrieve_lexical() uses:
1. Topic-aware synonym expansion (e.g. "timings", "curfew", "back at night" ->
   "entry", "exit", "return", "9", "pm").
2. Boilerplate/disclaimer stripping so end-of-document disclaimers do not hijack
   policy queries.
3. Relative score filtering so weak off-topic sections are dropped.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from sqlalchemy import Float, func, select
from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.document import ChunkEmbedding, Document, DocumentChunk
from app.models.enums import DocumentStatus, DocumentType

log = get_logger("ai.retrieval")

RRF_K = 60


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    text: str
    page_number: int | None
    section_path: str | None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    score: float = 0.0

    @property
    def source_label(self) -> str:
        parts = [self.document_title]
        if self.page_number is not None:
            parts.append(f"p.{self.page_number}")
        if self.section_path:
            parts.append(self.section_path)
        return " — ".join(parts)


_STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be been being but by
    can could did do does doing done for from get give had has have how i if in into
    is it its me more most my no not of on or our please should so some tell than
    that the their them then there these they this to us was we were what when where
    which who whom why will with would you your hostel hostels kutumba know want need
    happen happens explain describe mean means time back night
    """.split()
)

_WORD = re.compile(r"(?:[^\W_]|[\u0900-\u097F])+")

# Strip trailing sample-document boilerplate/disclaimer when scoring unless the
# user is specifically asking about amendments or draft status.
_DISCLAIMER_SPLIT = re.compile(r"\n---\s*\n+\*\*END OF SAMPLE POLICY HANDBOOK\*\*", re.IGNORECASE)

# Topic-aware synonym expansions so natural student phrasing finds the exact
# policy section even when exact words differ.
_TOPIC_EXPANSIONS: list[tuple[re.Pattern[str], list[str]]] = [
    (
        re.compile(r"\b(timing\w*|curfew\w*|return\w*|back at night|after 9|9\s*pm|gate|entry|exit|late)\b", re.IGNORECASE),
        ["entry", "exit", "return", "9", "pm", "residents"],
    ),
    (
        re.compile(r"\b(leave\w*|outstation|overnight|absent|absence|home)\b", re.IGNORECASE),
        ["leave", "outstation", "overnight", "approval", "warden"],
    ),
    (
        re.compile(r"\b(visitor\w*|guest\w*|parents?|friends?|sleep over)\b", re.IGNORECASE),
        ["visitor", "visitors", "reception", "identification", "residential"],
    ),
    (
        re.compile(r"\b(fee\w*|late fee\w*|payment\w*|install?ment\w*|receipt\w*|dues|fine\w*|penalt\w*|charge\w*)\b", re.IGNORECASE),
        ["fee", "payment", "charges", "receipts", "dues"],
    ),
    (
        re.compile(r"\b(room change|swap|shift|allocat\w*|handover)\b", re.IGNORECASE),
        ["room", "allocation", "change", "request", "beds"],
    ),
    (
        re.compile(r"\b(mess|dining|food|meal\w*|kitchen|canteen|diet\w*)\b", re.IGNORECASE),
        ["mess", "dining", "meal", "food", "kitchen"],
    ),
    (
        re.compile(r"\b(mainten\w*|repair\w*|complaint\w*|plumb\w*|electric\w*|leak\w*|escalat\w*)\b", re.IGNORECASE),
        ["maintenance", "complaint", "repairs", "electrical", "escalate"],
    ),
    (
        re.compile(r"\b(health|hygiene|fire|drill\w*|emergency|illness|sick|contagious|hazard\w*)\b", re.IGNORECASE),
        ["health", "hygiene", "safety", "emergency", "fire"],
    ),
    (
        re.compile(r"\b(electric\w*|water|power|heater\w*|appliance\w*|light\w*|fan\w*|common)\b", re.IGNORECASE),
        ["electricity", "water", "appliances", "facilities", "common"],
    ),
    (
        re.compile(r"\b(disciplin\w*|punish\w*|violat\w*|theft|harass\w*|damage\w*|warning)\b", re.IGNORECASE),
        ["disciplinary", "violations", "review", "authority", "damages"],
    ),
    (
        re.compile(r"\b(vacat\w*|clear\w*|check ?out|key\w*|permanently)\b", re.IGNORECASE),
        ["vacating", "clearance", "keys", "inspection", "permanently"],
    ),
    (
        re.compile(r"\b(amend\w*|draft|review|handbook|edition|uncovered)\b", re.IGNORECASE),
        ["amendments", "review", "handbook", "administration", "official"],
    ),
]


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _variants(word: str) -> set[str]:
    forms = {word}
    if word.endswith("ies") and len(word) > 4:
        forms.add(word[:-3] + "y")
    if word.endswith("ing") and len(word) > 5:
        forms.update({word[:-3], word[:-3] + "e"})
    if word.endswith("ed") and len(word) > 4:
        forms.update({word[:-2], word[:-1]})
    if word.endswith("es") and len(word) > 4:
        forms.add(word[:-2])
    if word.endswith("s") and len(word) > 3:
        forms.add(word[:-1])
    elif word.isascii() and len(word) > 2:
        forms.add(word + "s")
    return forms


def keyword_terms(query: str, *, limit: int = 16) -> list[str]:
    """Extract meaningful words plus topic-aware synonyms, without duplicates."""
    terms: list[str] = []
    for word in _words(query):
        if len(word) < 2 or word in _STOPWORDS or word in terms:
            continue
        terms.append(word)

    for pattern, expansions in _TOPIC_EXPANSIONS:
        if pattern.search(query):
            for exp in expansions:
                if exp not in terms:
                    terms.append(exp)

    return terms[:limit]


def _clean_for_scoring(text: str, query: str) -> str:
    """Ignore end-of-handbook boilerplate disclaimer unless specifically queried."""
    if re.search(r"\b(amend\w*|draft|disclaimer|review)\b", query, re.IGNORECASE):
        return text
    return _DISCLAIMER_SPLIT.split(text, maxsplit=1)[0]


def _coverage_filter(
    rows: list[tuple[object, str, float]],
    terms: list[str],
    variants: dict[str, set[str]],
    required: int,
    query: str,
) -> list[tuple[float, float, object, str]]:
    """Score chunks by keyword coverage + heading bonus, dropping weak tail hits."""
    scored: list[tuple[float, float, object, str]] = []
    for chunk, title, rank_value in rows:
        body = _clean_for_scoring(chunk.text, query)  # type: ignore[attr-defined]
        sec_path = (chunk.section_path or "")  # type: ignore[attr-defined]
        # Skip standalone title/banner chunks with almost no body content
        if len(body.strip()) < 40:
            continue

        body_tokens = set(_words(body))
        sec_tokens = set(_words(sec_path))
        matched = sum(1 for term in terms if variants[term] & body_tokens)
        if matched < required:
            continue

        sec_hits = sum(1 for term in terms if variants[term] & sec_tokens)
        coverage = (matched / len(terms)) + 0.15 * (sec_hits / len(terms))
        scored.append((coverage, float(rank_value), chunk, title))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not scored:
        return []

    best_cov = scored[0][0]
    # Keep only strong matches relative to the top hit
    return [item for item in scored if item[0] >= max(0.15, best_cov * 0.55)]


class RetrievalService:
    def __init__(self, *, embedding_model: str) -> None:
        self._embedding_model = embedding_model

    async def _dense(
        self,
        session: AsyncSession,
        query_vector: list[float],
        *,
        limit: int,
        doc_types: list[DocumentType] | None,
    ) -> list[tuple[uuid.UUID, float]]:
        stmt = (
            select(
                DocumentChunk.id,
                ChunkEmbedding.embedding.cosine_distance(query_vector).label("distance"),
            )
            .join(ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                ChunkEmbedding.model == self._embedding_model,
                Document.status == DocumentStatus.INDEXED,
            )
            .order_by(sql_text("distance"))
            .limit(limit)
        )
        if doc_types:
            stmt = stmt.where(Document.doc_type.in_(doc_types))
        rows = (await session.execute(stmt)).all()
        return [(r[0], float(r[1])) for r in rows]

    async def _lexical(
        self,
        session: AsyncSession,
        query: str,
        *,
        limit: int,
        doc_types: list[DocumentType] | None,
    ) -> list[tuple[uuid.UUID, float]]:
        tsquery = func.websearch_to_tsquery("simple", query)
        rank = func.ts_rank_cd(DocumentChunk.tsv, tsquery).cast(Float)
        stmt = (
            select(DocumentChunk.id, rank.label("rank"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.tsv.op("@@")(tsquery),
                Document.status == DocumentStatus.INDEXED,
            )
            .order_by(sql_text("rank DESC"))
            .limit(limit)
        )
        if doc_types:
            stmt = stmt.where(Document.doc_type.in_(doc_types))
        rows = (await session.execute(stmt)).all()
        return [(r[0], float(r[1])) for r in rows]

    async def retrieve(
        self,
        *,
        session: AsyncSession,
        query: str,
        query_vector: list[float],
        top_k: int = 5,
        candidate_k: int = 20,
        doc_types: list[DocumentType] | None = None,
    ) -> list[RetrievedChunk]:
        dense = await self._dense(session, query_vector, limit=candidate_k, doc_types=doc_types)
        lexical = await self._lexical(session, query, limit=candidate_k, doc_types=doc_types)

        scores: dict[uuid.UUID, float] = {}
        dense_rank: dict[uuid.UUID, int] = {}
        lexical_rank: dict[uuid.UUID, int] = {}

        for rank, (cid, _) in enumerate(dense, start=1):
            dense_rank[cid] = rank
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        for rank, (cid, _) in enumerate(lexical, start=1):
            lexical_rank[cid] = rank
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        if not scores:
            return []

        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        ids = [cid for cid, _ in ordered]

        rows = (
            await session.execute(
                select(DocumentChunk, Document.title)
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(DocumentChunk.id.in_(ids))
            )
        ).all()
        by_id = {c.id: (c, title) for c, title in rows}

        results: list[RetrievedChunk] = []
        for cid, score in ordered:
            if cid not in by_id:
                continue
            chunk, title = by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_title=title,
                    text=chunk.text,
                    page_number=chunk.page_number,
                    section_path=chunk.section_path,
                    dense_rank=dense_rank.get(cid),
                    lexical_rank=lexical_rank.get(cid),
                    score=score,
                )
            )

        log.info(
            "retrieval_complete",
            dense_hits=len(dense),
            lexical_hits=len(lexical),
            returned=len(results),
        )
        return results

    async def retrieve_lexical(
        self,
        *,
        session: AsyncSession,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        doc_types: list[DocumentType] | None = None,
        min_matched: int | None = None,
    ) -> list[RetrievedChunk]:
        """Topic-aware keyword retrieval without embeddings or external AI."""
        terms = keyword_terms(query)
        if not terms:
            return []
        variants = {term: _variants(term) for term in terms}
        forms = sorted({form for group in variants.values() for form in group})
        tsquery = func.to_tsquery("simple", " | ".join(f"'{form}'" for form in forms))
        rank = func.ts_rank_cd(DocumentChunk.tsv, tsquery).cast(Float)
        stmt = (
            select(DocumentChunk, Document.title, rank.label("rank"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.tsv.op("@@")(tsquery),
                Document.status == DocumentStatus.INDEXED,
            )
            .order_by(sql_text("rank DESC"))
            .limit(candidate_k)
        )
        if doc_types:
            stmt = stmt.where(Document.doc_type.in_(doc_types))
        rows = [(r[0], r[1], r[2]) for r in (await session.execute(stmt)).all()]

        required = min_matched if min_matched is not None else (1 if len(terms) <= 2 else 2)
        kept = _coverage_filter(rows, terms, variants, required, query)

        results: list[RetrievedChunk] = []
        for position, (coverage, _db_rank, chunk, title) in enumerate(kept[:top_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_title=title,
                    text=chunk.text,
                    page_number=chunk.page_number,
                    section_path=chunk.section_path,
                    dense_rank=None,
                    lexical_rank=position,
                    score=min(round(coverage, 4), 1.0),
                )
            )
        log.info(
            "lexical_retrieval_complete",
            terms=len(terms),
            candidates=len(rows),
            returned=len(results),
        )
        return results


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Assemble numbered passages the model must cite by tag."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[S{i}] (source: {c.source_label})\n{c.text}")
    return "\n\n---\n\n".join(blocks)
