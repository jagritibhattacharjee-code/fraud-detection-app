"""
database.py
------------
Loads data/claims.csv ONCE when the server starts, runs it through
feature_engineering.engineer_features() so every row already has its
F001-F030 columns, and builds the portfolio_stats dict the rule engine
needs (percentile thresholds computed across the whole portfolio).

Exposes lookup_claim(identifier) which finds a claim by either
CLAIM_NO or VEHICLE_REGISTRATION_NUMBER and returns everything
routes.py needs: the raw claim fields (for the UI's "Claim Details"
card), the engineered feature dict (fed straight into fraud_model.evaluate_claim),
and the vehicle's claim history (for the "Historical Claims" table).

Swap CSV_PATH for a real DB query later -- everything downstream
(feature_engineering, fraud_model, routes) stays unchanged, since they
only care about getting a pandas DataFrame / feature dict, not about
where it came from.
"""

import os
import pandas as pd
import numpy as np

from feature_engineering import engineer_features
from fraud_model import build_portfolio_stats

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "claims.csv")

_engineered_df = None
_portfolio_stats = None


def load_data():
    """Call once at API startup (see main.py)."""
    global _engineered_df, _portfolio_stats
    raw_df = pd.read_csv(CSV_PATH)
    _engineered_df = engineer_features(raw_df)
    _portfolio_stats = build_portfolio_stats(_engineered_df)
    print(f"[database] Loaded {len(_engineered_df)} claims, "
          f"{_engineered_df['VEHICLE_REGISTRATION_NUMBER'].nunique()} distinct vehicles.")


def get_portfolio_stats():
    if _portfolio_stats is None:
        raise RuntimeError("Data not loaded yet - call load_data() at startup.")
    return _portfolio_stats


def _clean(value):
    """Make a pandas/numpy scalar JSON-serialisable."""
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def lookup_claim(identifier: str):
    """
    identifier can be a CLAIM_NO (e.g. 'CLM0000405') or a
    VEHICLE_REGISTRATION_NUMBER (e.g. 'RJ16MS6077').

    Returns None if nothing matches, otherwise a dict with:
      - claim_row: the matched claim's raw fields (dict)
      - features: the matched claim's engineered feature dict
                  (exactly what fraud_model.evaluate_claim expects)
      - history: list of the vehicle's other claims (raw fields)
    """
    if _engineered_df is None:
        raise RuntimeError("Data not loaded yet - call load_data() at startup.")

    identifier = identifier.strip().upper()

    match = _engineered_df[_engineered_df["CLAIM_NO"].astype(str).str.upper() == identifier]

    if match.empty:
        vehicle_matches = _engineered_df[
            _engineered_df["VEHICLE_REGISTRATION_NUMBER"].astype(str).str.upper() == identifier
        ]
        if vehicle_matches.empty:
            return None
        # Multiple claims can exist for one vehicle - take the most recent.
        match = vehicle_matches.sort_values("LOSS_DATE").tail(1)

    claim_row = match.iloc[0]
    vehicle_reg = claim_row["VEHICLE_REGISTRATION_NUMBER"]

    history_df = _engineered_df[
        (_engineered_df["VEHICLE_REGISTRATION_NUMBER"] == vehicle_reg)
        & (_engineered_df["CLAIM_KEY"] != claim_row["CLAIM_KEY"])
    ].sort_values("LOSS_DATE", ascending=False)

    feature_cols = [
        "F001_VEHICLE_CLAIM_COUNT", "F002_VEHICLE_POLICY_COUNT", "F003_DISTINCT_OWNER_COUNT",
        "F004_DISTINCT_INSURED_COUNT", "F005_REGISTRATION_CHANGE_COUNT", "F007_DAYS_SINCE_PREVIOUS_CLAIM",
        "F010_PREVIOUS_THEFT_FLAG", "GAP_SINCE_PREVIOUS_THEFT_APPROVAL", "F011_PREVIOUS_CTL_FLAG",
        "GAP_SINCE_PREVIOUS_CTL_APPROVAL", "F012_PREVIOUS_SALVAGE_FLAG", "F013_PREVIOUS_SEVERE_DAMAGE_COUNT",
        "F014_PREVIOUS_REOPENED_CLAIM_COUNT", "GAP_SINCE_ANY_PREVIOUS_CLAIM_APPROVAL",
        "F015_LIFETIME_CLAIM_AMOUNT", "F016_AVERAGE_CLAIM_AMOUNT", "F017_CLAIM_SEVERITY_INDEX",
        "F029_CLAIMS_LAST_365_DAYS", "SURVEYOR_SUSPICIOUS_CLAIM_COUNT", "DEALER_SUSPICIOUS_CLAIM_COUNT",
        "ACCIDENT_PLACE_PORTFOLIO_FREQUENCY", "INCURRED_AMOUNT",
    ]
    features_display = {col: _clean(claim_row[col]) for col in feature_cols}
    # evaluate_claim/pd.isna expects NaN (not None) for missing numeric gaps,
    # but None is what a JSON response needs -- so keep two copies.
    features = dict(features_display)
    for col, val in features.items():
        if val is None:
            features[col] = float("nan")

    raw_fields = [
        "CLAIM_NO", "POLICY_NO", "VEHICLE_REGISTRATION_NUMBER", "CHASSIS_NO", "VEH_CLASS", "VEH_MAKE",
        "LOSS_DATE", "LOSS_CAUSE_KEY", "DAMAGE_SEVERITY", "DAMAGE_TYPE", "SALVAGE_FLAG", "TYPE_OF_CLAIM",
        "INCURRED_AMOUNT", "SETTLEMENT_AMOUNT", "PAID_AMOUNT", "TOTAL_IDV", "VEHICLE_AGE",
        "POLICY_EFFECTIVE_DATE", "POLICY_EXPIRY_DATE", "POLICY_STATUS", "SURVEYOR_KEY", "DEALER_PARTY_KEY",
        "ACCIDENT_PLACE", "FRAUD_SCORE",
    ]
    claim_row_out = {col: _clean(claim_row[col]) for col in raw_fields}

    history = []
    for _, row in history_df.head(10).iterrows():
        history.append({
            "CLAIM_NO": _clean(row["CLAIM_NO"]),
            "LOSS_DATE": _clean(row["LOSS_DATE"]),
            "SETTLEMENT_AMOUNT": _clean(row["SETTLEMENT_AMOUNT"]),
            "FRAUD_SCORE": _clean(row["FRAUD_SCORE"]),
            "POLICY_STATUS": _clean(row["POLICY_STATUS"]),
        })

    return {
        "claim_row": claim_row_out,
        "features": features,
        "features_display": features_display,
        "history": history,
    }
