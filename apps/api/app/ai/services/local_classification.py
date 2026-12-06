"""Save a local model prediction as a ComplaintAIAnalysis row."""

from __future__ import annotations

import time
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.services import local_predictor
from app.core.logging import get_logger
from app.models.complaint import ComplaintAIAnalysis
from app.models.enums import (
    AIErrorCategory,
    AIOperationStatus,
    ComplaintCategory,
    ComplaintPriority,
)

log = get_logger("ai.local_classification")


class LocalComplaintAnalysisService:
    async def analyse(
        self, *, session: AsyncSession, complaint_id: uuid.UUID, complaint_text: str
    ) -> ComplaintAIAnalysis:
        record = ComplaintAIAnalysis(
            complaint_id=complaint_id,
            status=AIOperationStatus.PENDING,
            provider="local",
            model=local_predictor.MODEL_NAME,
            prompt_version=local_predictor.MODEL_VERSION,
        )
        started = time.perf_counter()
        try:
            result = local_predictor.predict(complaint_text)
            record.category = ComplaintCategory(result.category)
            record.priority = ComplaintPriority(result.priority)
            record.confidence = result.confidence
            record.raw_response = result.as_dict()
            record.status = AIOperationStatus.SUCCESS
        except Exception:
            # Keep a visible FAILED row; the warden can still sort it by hand.
            record.status = AIOperationStatus.FAILED
            record.error_category = AIErrorCategory.UNKNOWN
            log.exception("local_analysis_failed", complaint_id=str(complaint_id))
        record.latency_ms = int((time.perf_counter() - started) * 1000)
        session.add(record)
        await session.flush()
        return record
