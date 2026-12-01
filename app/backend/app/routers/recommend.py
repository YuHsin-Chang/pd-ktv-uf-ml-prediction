"""FastAPI router for /recommend."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from ..explain import explain
from ..recommend import feasible_range, recommend
from ..schemas import (
    ExplainRequest,
    FeasibleRangeRequest,
    FeasibleRangeResponse,
    RecommendRequest,
    RecommendResponse,
)

log = logging.getLogger(__name__)

router = APIRouter()


@router.post("/recommend", response_model=RecommendResponse)
def post_recommend(req: RecommendRequest) -> RecommendResponse:
    try:
        return recommend(req)
    except FileNotFoundError as e:
        log.exception("model file missing")
        raise HTTPException(status_code=500, detail="model unavailable") from e
    except Exception as e:
        log.exception("recommend failed")
        raise HTTPException(status_code=500, detail="internal error") from e


@router.post("/feasible-range", response_model=FeasibleRangeResponse)
def post_feasible_range(req: FeasibleRangeRequest) -> FeasibleRangeResponse:
    """Number of feasible prescriptions for this patient at each target Kt/V (used to grey out unreachable slider segments).

    A pre-submission estimate only.
    """
    try:
        return feasible_range(req)
    except FileNotFoundError as e:
        log.exception("model file missing")
        raise HTTPException(status_code=500, detail="model unavailable") from e
    except Exception as e:
        log.exception("feasible-range failed")
        raise HTTPException(status_code=500, detail="internal error") from e


@router.post("/explain")
def post_explain(req: ExplainRequest) -> dict:
    """Explainability for a single prescription: what-if scenarios + grouped SHAP (Kt/V model only). No records are stored."""
    try:
        return explain(req)
    except FileNotFoundError as e:
        log.exception("model file missing")
        raise HTTPException(status_code=500, detail="model unavailable") from e
    except Exception as e:
        log.exception("explain failed")
        raise HTTPException(status_code=500, detail="internal error") from e
