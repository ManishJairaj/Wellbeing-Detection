"""
Discoveries API — Endpoints for querying and refreshing hidden wellbeing patterns.

Provides:
  - GET /api/discoveries: Retrieve current discovered patterns and evidence count.
  - POST /api/discoveries/refresh: Trigger on-demand pattern discovery across all entries.
  - GET /api/discoveries/{pattern_id}: Retrieve single pattern with ground-truth supporting entries.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.schemas.discovery import DiscoveredPatternSchema, DiscoveryListResponse, PatternDetailResponse
from app.services.discovery_service import discovery_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/discoveries", tags=["discoveries"])


@router.get("", response_model=DiscoveryListResponse)
def list_discoveries(db: Session = Depends(get_db)) -> DiscoveryListResponse:
    """
    List all discovered patterns. If entries >= 10 and patterns haven't been mined yet,
    runs discovery automatically.
    """
    patterns, total_processed, message = discovery_service.get_discoveries(db)
    return DiscoveryListResponse(
        patterns=[DiscoveredPatternSchema.model_validate(p) for p in patterns],
        total=len(patterns),
        entries_analyzed=total_processed,
        message=message,
    )


@router.post("/refresh", response_model=DiscoveryListResponse)
def refresh_discoveries(db: Session = Depends(get_db)) -> DiscoveryListResponse:
    """
    Force re-run pattern discovery across all processed entries and update database.
    """
    patterns, total_processed, message = discovery_service.run_discovery(db)
    return DiscoveryListResponse(
        patterns=[DiscoveredPatternSchema.model_validate(p) for p in patterns],
        total=len(patterns),
        entries_analyzed=total_processed,
        message=message,
    )


@router.get("/{pattern_id}", response_model=PatternDetailResponse)
def get_discovery(pattern_id: int, db: Session = Depends(get_db)) -> PatternDetailResponse:
    """
    Get detailed information for a pattern, including ground-truth supporting entries.
    """
    detail = discovery_service.get_pattern_with_evidence(db, pattern_id)
    if not detail:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pattern {pattern_id} not found",
        )
    return PatternDetailResponse.model_validate(detail)
