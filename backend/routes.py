"""
routes.py
----------
The API surface the frontend calls. One endpoint:

    GET /api/analyze-claim?query=CLM0000405
    GET /api/analyze-claim?query=RJ16MS6077

Both a claim number and a vehicle registration number work - database.py
figures out which one it is.
"""

from fastapi import APIRouter, HTTPException, Query

import database
from fraud_model import evaluate_claim

router = APIRouter()


@router.get("/analyze-claim")
def analyze_claim(query: str = Query(..., min_length=3, description="Claim number or vehicle registration number")):
    record = database.lookup_claim(query)

    if record is None:
        raise HTTPException(status_code=404, detail=f"No claim or vehicle found for '{query}'.")

    portfolio_stats = database.get_portfolio_stats()

    # -------- THIS is the line that calls your existing fraud function --------
    result = evaluate_claim(record["features"], portfolio_stats)
    # -----------------------------------------------------------------------

    return {
        "claim": record["claim_row"],
        "history": record["history"],
        "features": record["features_display"],
        "fraud_result": result,
    }


@router.get("/health")
def health():
    return {"status": "ok"}
