"""
fraud_model.py
---------------
This is YOUR existing rule engine, unchanged from model_6_fraud_engine.ipynb
(Sections 6-8). It takes an already-engineered feature dict for a single
claim + the portfolio_stats dict, and returns the fraud score / risk
category / triggered rules / explanations.

Nothing in this file was modified from your notebook logic - only copied
out so it can be imported by the API instead of run cell-by-cell in Colab.
"""

import numpy as np
import pandas as pd

THRESHOLDS = {
    "TC001_THEFT_REINSURANCE_WINDOW_DAYS": 90,
    "TC002_CTL_REINSURANCE_WINDOW_DAYS": 180,
    "TC003_SALVAGE_REINSURANCE_WINDOW_DAYS": 180,
    "TC004_REGISTRATION_CHANGE_THRESHOLD": 1,
    "TC005_VEHICLE_POLICY_COUNT_THRESHOLD": 3,
    "TC006_VEHICLE_CLAIM_COUNT_THRESHOLD": 4,
    "TC007_CLAIM_BURST_WINDOW_DAYS": 365,
    "TC008_CLAIM_BURST_THRESHOLD": 3,
    "TC009_RAPID_REPEAT_CLAIM_WINDOW_DAYS": 90,
    "TC010_RAPID_REINSURANCE_WINDOW_DAYS": 60,
    "TC011_OWNER_CHANGE_THRESHOLD": 3,
    "TC012_CLAIM_SEVERITY_THRESHOLD": 0.90,
    "TC013_LIFETIME_CLAIM_VALUE_PERCENTILE": 0.95,
    "TC014_AVERAGE_CLAIM_VALUE_PERCENTILE": 0.90,
    "TC015_HIGH_INCURRED_AMOUNT_PERCENTILE": 0.95,
    "TC016_SURVEYOR_CONCENTRATION_THRESHOLD": 5,
    "TC017_DEALER_CONCENTRATION_THRESHOLD": 5,
    "TC018_ACCIDENT_HOTSPOT_PERCENTILE": 0.95,
    "TC019_WORKSHOP_CONCENTRATION_THRESHOLD": 5,
    "TC020_COMPOSITE_RULE_TRIGGER_COUNT": 3,
    "TC022_MAXIMUM_FRAUD_SCORE": 100,
    "TC023_VERY_LOW_RISK_UPPER_LIMIT": 20,
    "TC024_LOW_RISK_UPPER_LIMIT": 40,
    "TC025_MEDIUM_RISK_UPPER_LIMIT": 60,
    "TC026_HIGH_RISK_UPPER_LIMIT": 80,
    "TC027_CRITICAL_RISK_LOWER_LIMIT": 81,
}

RULE_SCORES = {
    "VR001": 30.0, "VR002": 30.0, "VR003": 20.9, "VR004": 19.8, "VR005": 17.8,
    "VR006": 14.9, "VR007": 14.9, "VR008": 9.6, "VR009": 10.8, "VR010": 9.6,
    "VR011": 14.9, "VR012": 8.0, "VR013": 8.0, "VR014": 6.0, "VR015": 6.0,
    "VR016": 6.0, "VR017": 6.0, "VR018": 6.0, "VR019": 19.8, "VR020": 30.0,
}

MAXIMUM_POSSIBLE_SCORE = 313.0

CRITICAL_SEVERITY_RULES = {"VR001", "VR002"}
HIGH_SEVERITY_RULES = {"VR003", "VR004", "VR005", "VR006", "VR007", "VR011", "VR019"}

RULE_DESCRIPTIONS = {
    "VR001": "Vehicle previously reported stolen has been insured again within 90 days of theft settlement.",
    "VR002": "Vehicle declared Constructive Total Loss has been insured again.",
    "VR003": "Salvaged vehicle has returned for insurance.",
    "VR004": "Vehicle chassis linked to multiple registration numbers.",
    "VR005": "Same vehicle insured repeatedly under different policies.",
    "VR006": "Vehicle has an unusually high number of historical claims.",
    "VR007": "Multiple claims submitted within one year.",
    "VR008": "Repeat claim submitted within a short interval.",
    "VR009": "Vehicle insured immediately after claim settlement.",
    "VR010": "Vehicle has changed owners multiple times.",
    "VR011": "Settlement amount is close to the insured value.",
    "VR012": "Vehicle has accumulated unusually high payouts.",
    "VR013": "Vehicle repeatedly incurs high-value claims.",
    "VR014": "Exceptionally large incurred amount recorded.",
    "VR015": "Same surveyor repeatedly associated with flagged vehicles.",
    "VR016": "Same dealer repeatedly linked with suspicious claims.",
    "VR017": "Claim occurred at a frequently recurring accident location.",
    "VR018": "Workshop repeatedly associated with suspicious repairs.",
    "VR019": "Multiple independent fraud indicators detected for the same vehicle.",
    "VR020": "Multiple high-confidence fraud indicators triggered simultaneously.",
}


def build_portfolio_stats(engineered_df):
    return {
        "p95_lifetime_claim_amount": engineered_df["F015_LIFETIME_CLAIM_AMOUNT"].quantile(
            THRESHOLDS["TC013_LIFETIME_CLAIM_VALUE_PERCENTILE"]
        ),
        "p90_average_claim_amount": engineered_df["F016_AVERAGE_CLAIM_AMOUNT"].quantile(
            THRESHOLDS["TC014_AVERAGE_CLAIM_VALUE_PERCENTILE"]
        ),
        "p95_incurred_amount": engineered_df["INCURRED_AMOUNT"].quantile(
            THRESHOLDS["TC015_HIGH_INCURRED_AMOUNT_PERCENTILE"]
        ),
        "p95_accident_location_frequency": engineered_df["ACCIDENT_PLACE_PORTFOLIO_FREQUENCY"].quantile(
            THRESHOLDS["TC018_ACCIDENT_HOTSPOT_PERCENTILE"]
        ),
    }


def _rule_result(triggered, rule_id, explanation, triggered_features):
    return {
        "rule_triggered": bool(triggered),
        "rule_id": rule_id,
        "score": RULE_SCORES[rule_id] if triggered else 0.0,
        "explanation": explanation if triggered else "",
        "triggered_features": triggered_features if triggered else [],
    }


def rule_VR001(features):
    previous_theft = features.get("F010_PREVIOUS_THEFT_FLAG", 0) == 1
    gap = features.get("GAP_SINCE_PREVIOUS_THEFT_APPROVAL", np.nan)
    within_window = (not pd.isna(gap)) and (0 <= gap <= THRESHOLDS["TC001_THEFT_REINSURANCE_WINDOW_DAYS"])
    triggered = previous_theft and within_window
    return _rule_result(triggered, "VR001", RULE_DESCRIPTIONS["VR001"], ["F010_PREVIOUS_THEFT_FLAG", "GAP_SINCE_PREVIOUS_THEFT_APPROVAL"])


def rule_VR002(features):
    previous_ctl = features.get("F011_PREVIOUS_CTL_FLAG", 0) == 1
    gap = features.get("GAP_SINCE_PREVIOUS_CTL_APPROVAL", np.nan)
    within_window = (not pd.isna(gap)) and (0 <= gap <= THRESHOLDS["TC002_CTL_REINSURANCE_WINDOW_DAYS"])
    triggered = previous_ctl and within_window
    return _rule_result(triggered, "VR002", RULE_DESCRIPTIONS["VR002"], ["F011_PREVIOUS_CTL_FLAG", "GAP_SINCE_PREVIOUS_CTL_APPROVAL"])


def rule_VR003(features):
    triggered = features.get("F012_PREVIOUS_SALVAGE_FLAG", 0) == 1
    return _rule_result(triggered, "VR003", RULE_DESCRIPTIONS["VR003"], ["F012_PREVIOUS_SALVAGE_FLAG"])


def rule_VR004(features):
    triggered = features.get("F005_REGISTRATION_CHANGE_COUNT", 0) > THRESHOLDS["TC004_REGISTRATION_CHANGE_THRESHOLD"]
    return _rule_result(triggered, "VR004", RULE_DESCRIPTIONS["VR004"], ["F005_REGISTRATION_CHANGE_COUNT"])


def rule_VR005(features):
    triggered = features.get("F002_VEHICLE_POLICY_COUNT", 0) >= THRESHOLDS["TC005_VEHICLE_POLICY_COUNT_THRESHOLD"]
    return _rule_result(triggered, "VR005", RULE_DESCRIPTIONS["VR005"], ["F002_VEHICLE_POLICY_COUNT"])


def rule_VR006(features):
    triggered = features.get("F001_VEHICLE_CLAIM_COUNT", 0) >= THRESHOLDS["TC006_VEHICLE_CLAIM_COUNT_THRESHOLD"]
    return _rule_result(triggered, "VR006", RULE_DESCRIPTIONS["VR006"], ["F001_VEHICLE_CLAIM_COUNT"])


def rule_VR007(features):
    triggered = features.get("F029_CLAIMS_LAST_365_DAYS", 0) >= THRESHOLDS["TC008_CLAIM_BURST_THRESHOLD"]
    return _rule_result(triggered, "VR007", RULE_DESCRIPTIONS["VR007"], ["F029_CLAIMS_LAST_365_DAYS"])


def rule_VR008(features):
    gap = features.get("F007_DAYS_SINCE_PREVIOUS_CLAIM", np.nan)
    triggered = (not pd.isna(gap)) and (gap < THRESHOLDS["TC009_RAPID_REPEAT_CLAIM_WINDOW_DAYS"])
    return _rule_result(triggered, "VR008", RULE_DESCRIPTIONS["VR008"], ["F007_DAYS_SINCE_PREVIOUS_CLAIM"])


def rule_VR009(features):
    gap = features.get("GAP_SINCE_ANY_PREVIOUS_CLAIM_APPROVAL", np.nan)
    triggered = (not pd.isna(gap)) and (0 <= gap < THRESHOLDS["TC010_RAPID_REINSURANCE_WINDOW_DAYS"])
    return _rule_result(triggered, "VR009", RULE_DESCRIPTIONS["VR009"], ["GAP_SINCE_ANY_PREVIOUS_CLAIM_APPROVAL"])


def rule_VR010(features):
    triggered = features.get("F003_DISTINCT_OWNER_COUNT", 0) >= THRESHOLDS["TC011_OWNER_CHANGE_THRESHOLD"]
    return _rule_result(triggered, "VR010", RULE_DESCRIPTIONS["VR010"], ["F003_DISTINCT_OWNER_COUNT"])


def rule_VR011(features):
    triggered = features.get("F017_CLAIM_SEVERITY_INDEX", 0) >= THRESHOLDS["TC012_CLAIM_SEVERITY_THRESHOLD"]
    return _rule_result(triggered, "VR011", RULE_DESCRIPTIONS["VR011"], ["F017_CLAIM_SEVERITY_INDEX"])


def rule_VR012(features, portfolio_stats):
    triggered = features.get("F015_LIFETIME_CLAIM_AMOUNT", 0) > portfolio_stats["p95_lifetime_claim_amount"]
    return _rule_result(triggered, "VR012", RULE_DESCRIPTIONS["VR012"], ["F015_LIFETIME_CLAIM_AMOUNT"])


def rule_VR013(features, portfolio_stats):
    triggered = features.get("F016_AVERAGE_CLAIM_AMOUNT", 0) > portfolio_stats["p90_average_claim_amount"]
    return _rule_result(triggered, "VR013", RULE_DESCRIPTIONS["VR013"], ["F016_AVERAGE_CLAIM_AMOUNT"])


def rule_VR014(features, portfolio_stats):
    triggered = features.get("INCURRED_AMOUNT", 0) > portfolio_stats["p95_incurred_amount"]
    return _rule_result(triggered, "VR014", RULE_DESCRIPTIONS["VR014"], ["INCURRED_AMOUNT"])


def rule_VR015(features):
    triggered = features.get("SURVEYOR_SUSPICIOUS_CLAIM_COUNT", 0) > THRESHOLDS["TC016_SURVEYOR_CONCENTRATION_THRESHOLD"]
    return _rule_result(triggered, "VR015", RULE_DESCRIPTIONS["VR015"], ["SURVEYOR_SUSPICIOUS_CLAIM_COUNT"])


def rule_VR016(features):
    triggered = features.get("DEALER_SUSPICIOUS_CLAIM_COUNT", 0) > THRESHOLDS["TC017_DEALER_CONCENTRATION_THRESHOLD"]
    return _rule_result(triggered, "VR016", RULE_DESCRIPTIONS["VR016"], ["DEALER_SUSPICIOUS_CLAIM_COUNT"])


def rule_VR017(features, portfolio_stats):
    triggered = features.get("ACCIDENT_PLACE_PORTFOLIO_FREQUENCY", 0) > portfolio_stats["p95_accident_location_frequency"]
    return _rule_result(triggered, "VR017", RULE_DESCRIPTIONS["VR017"], ["ACCIDENT_PLACE_PORTFOLIO_FREQUENCY"])


def rule_VR018(features):
    triggered = features.get("DEALER_SUSPICIOUS_CLAIM_COUNT", 0) > THRESHOLDS["TC019_WORKSHOP_CONCENTRATION_THRESHOLD"]
    return _rule_result(triggered, "VR018", RULE_DESCRIPTIONS["VR018"], ["DEALER_SUSPICIOUS_CLAIM_COUNT"])


def rule_VR019(base_rule_results):
    triggered_count = sum(1 for r in base_rule_results.values() if r["rule_triggered"])
    triggered = triggered_count >= THRESHOLDS["TC020_COMPOSITE_RULE_TRIGGER_COUNT"]
    return _rule_result(triggered, "VR019", RULE_DESCRIPTIONS["VR019"], [f"{triggered_count} base rules triggered"])


def rule_VR020(all_rule_results_including_vr019):
    critical_hits = sum(
        1 for rid in CRITICAL_SEVERITY_RULES if all_rule_results_including_vr019.get(rid, {}).get("rule_triggered")
    )
    high_hits = sum(
        1 for rid in HIGH_SEVERITY_RULES if all_rule_results_including_vr019.get(rid, {}).get("rule_triggered")
    )
    triggered = critical_hits >= 1 and high_hits >= 2
    return _rule_result(triggered, "VR020", RULE_DESCRIPTIONS["VR020"], [f"{critical_hits} critical rule(s)", f"{high_hits} high rule(s)"])


def determine_risk_category(fraud_percentage):
    if fraud_percentage <= THRESHOLDS["TC023_VERY_LOW_RISK_UPPER_LIMIT"]:
        return "Very Low", "Auto-approve claim (subject to standard validation)"
    elif fraud_percentage <= THRESHOLDS["TC024_LOW_RISK_UPPER_LIMIT"]:
        return "Low", "Standard claims processing"
    elif fraud_percentage <= THRESHOLDS["TC025_MEDIUM_RISK_UPPER_LIMIT"]:
        return "Medium", "Manual verification by claims officer"
    elif fraud_percentage <= THRESHOLDS["TC026_HIGH_RISK_UPPER_LIMIT"]:
        return "High", "Refer to fraud investigation team before settlement"
    else:
        return "Critical", "Immediate fraud investigation and payment hold (subject to business policy)"


def evaluate_claim(features, portfolio_stats):
    """
    THE core function: takes one claim's engineered feature dict + portfolio
    stats, runs all 20 rules, and returns score/category/explanations.
    """
    if portfolio_stats is None:
        raise ValueError("portfolio_stats must be supplied (see build_portfolio_stats()).")

    base_rule_results = {
        "VR001": rule_VR001(features),
        "VR002": rule_VR002(features),
        "VR003": rule_VR003(features),
        "VR004": rule_VR004(features),
        "VR005": rule_VR005(features),
        "VR006": rule_VR006(features),
        "VR007": rule_VR007(features),
        "VR008": rule_VR008(features),
        "VR009": rule_VR009(features),
        "VR010": rule_VR010(features),
        "VR011": rule_VR011(features),
        "VR012": rule_VR012(features, portfolio_stats),
        "VR013": rule_VR013(features, portfolio_stats),
        "VR014": rule_VR014(features, portfolio_stats),
        "VR015": rule_VR015(features),
        "VR016": rule_VR016(features),
        "VR017": rule_VR017(features, portfolio_stats),
        "VR018": rule_VR018(features),
    }

    all_rule_results = dict(base_rule_results)
    all_rule_results["VR019"] = rule_VR019(base_rule_results)
    all_rule_results["VR020"] = rule_VR020(all_rule_results)

    triggered_rules = [rid for rid, res in all_rule_results.items() if res["rule_triggered"]]
    raw_score = sum(res["score"] for res in all_rule_results.values())
    fraud_percentage = min((raw_score / MAXIMUM_POSSIBLE_SCORE) * 100, 100.0)
    risk_category, recommended_action = determine_risk_category(fraud_percentage)

    explanations = [f"[{rid}] {all_rule_results[rid]['explanation']}" for rid in triggered_rules]

    return {
        "fraud_score": round(raw_score, 2),
        "max_score": MAXIMUM_POSSIBLE_SCORE,
        "fraud_percentage": round(fraud_percentage, 2),
        "risk_category": risk_category,
        "recommended_action": recommended_action,
        "triggered_rules": triggered_rules,
        "explanations": explanations,
        "rule_results": all_rule_results,
    }
