"""
feature_engineering.py
-----------------------
Extracted directly from model_6_fraud_engine.ipynb (Section 5).
Converts the RAW claims dataframe (one row per historical claim) into an
ENGINEERED dataframe with every F001-F030 feature the rule engine needs.

This runs ONCE at server startup (see database.py) over the whole claims.csv
so that every claim already has its lifetime/history features pre-computed -
we do not recompute this per-request.
"""

import numpy as np
import pandas as pd

DATE_COLUMNS = [
    "LOSS_DATE",
    "INTIMATION_DATE",
    "REGISTRATION_DATE",
    "POLICY_EFFECTIVE_DATE",
    "POLICY_EXPIRY_DATE",
    "APPROVED_DATE",
    "MANUFACTURE_DATE",
]

AMOUNT_COLUMNS = [
    "INCURRED_AMOUNT",
    "SETTLEMENT_AMOUNT",
    "PAID_AMOUNT",
    "TOTAL_IDV",
]

THEFT_KEYWORDS = {"Theft"}
CTL_SEVERITY_VALUES = {"Constructive Total Loss"}
SEVERE_SEVERITY_VALUES = {"Severe"}
LUXURY_MAKES = {"BMW", "Audi", "Mercedes"}
COMMERCIAL_CLASSES = {"Commercial Vehicle", "Taxi", "Goods Carrier", "Bus"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute every engineered feature (F001-F030) defined in the Feature
    Engineering catalogue. "Previous ..." features use only claim history
    strictly BEFORE the current claim. Lifetime/footprint counts (e.g.
    Vehicle Claim Count) use the full known history including the current
    claim.
    """
    feat_df = df.copy()

    for col in DATE_COLUMNS:
        feat_df[col] = pd.to_datetime(feat_df[col], errors="coerce")

    feat_df = feat_df.sort_values(["VEHICLE_REGISTRATION_NUMBER", "LOSS_DATE"]).reset_index(drop=True)

    feat_df["F001_VEHICLE_CLAIM_COUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["CLAIM_KEY"].transform("count")
    feat_df["F002_VEHICLE_POLICY_COUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["POLICY_KEY"].transform("nunique")
    feat_df["F003_DISTINCT_OWNER_COUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["CUSTOMER_KEY"].transform("nunique")
    feat_df["F004_DISTINCT_INSURED_COUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["INSURED_ID"].transform("nunique")
    feat_df["F005_REGISTRATION_CHANGE_COUNT"] = feat_df.groupby("CHASSIS_NO")["VEHICLE_REGISTRATION_NUMBER"].transform("nunique")

    feat_df["F006_VEHICLE_AGE_AT_CLAIM"] = (
        feat_df["LOSS_DATE"].dt.year - feat_df["MANUFACTURE_DATE"].dt.year
    ).clip(lower=0)

    feat_df["F007_DAYS_SINCE_PREVIOUS_CLAIM"] = (
        feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["LOSS_DATE"].diff().dt.days
    )

    feat_df["F008_DAYS_SINCE_PREVIOUS_POLICY"] = (
        feat_df.sort_values(["VEHICLE_REGISTRATION_NUMBER", "POLICY_EFFECTIVE_DATE"])
        .groupby("VEHICLE_REGISTRATION_NUMBER")["POLICY_EFFECTIVE_DATE"]
        .diff()
        .dt.days
        .reindex(feat_df.index)
    )

    def previous_flag_and_gap(group, condition_mask):
        flags = np.zeros(len(group), dtype=int)
        gaps = np.full(len(group), np.nan)
        approved_dates = group["APPROVED_DATE"].values
        policy_eff_dates = group["POLICY_EFFECTIVE_DATE"].values
        cond = condition_mask.values
        last_approved = None
        seen_any = False
        for i in range(len(group)):
            if seen_any:
                flags[i] = 1
                if last_approved is not None and not pd.isna(policy_eff_dates[i]):
                    gap_days = (policy_eff_dates[i] - last_approved) / np.timedelta64(1, "D")
                    gaps[i] = gap_days
            if cond[i]:
                seen_any = True
                last_approved = approved_dates[i]
        return flags, gaps

    theft_flags_all, theft_gaps_all = [], []
    ctl_flags_all, ctl_gaps_all = [], []
    salvage_flags_all, severe_counts_all = [], []
    any_prev_gaps_all, owner_change_counts_all, claims_365_all = [], [], []

    for vehicle_reg, group in feat_df.groupby("VEHICLE_REGISTRATION_NUMBER", sort=False):
        group = group.sort_values("LOSS_DATE")
        is_theft = group["LOSS_CAUSE_KEY"].isin(THEFT_KEYWORDS)
        is_ctl = group["DAMAGE_SEVERITY"].isin(CTL_SEVERITY_VALUES)
        is_salvage = group["SALVAGE_FLAG"].astype(str).str.strip().eq("Yes")
        is_severe = group["DAMAGE_SEVERITY"].isin(SEVERE_SEVERITY_VALUES)

        t_flags, t_gaps = previous_flag_and_gap(group, is_theft)
        c_flags, c_gaps = previous_flag_and_gap(group, is_ctl)

        s_flags = np.zeros(len(group), dtype=int)
        seen_salvage = False
        salvage_vals = is_salvage.values
        for i in range(len(group)):
            if seen_salvage:
                s_flags[i] = 1
            if salvage_vals[i]:
                seen_salvage = True

        severe_vals = is_severe.values.astype(int)
        cum_severe = np.concatenate([[0], np.cumsum(severe_vals)[:-1]]) if len(severe_vals) > 0 else np.array([])

        any_gaps = np.full(len(group), np.nan)
        approved_dates = group["APPROVED_DATE"].values
        policy_eff_dates = group["POLICY_EFFECTIVE_DATE"].values
        for i in range(1, len(group)):
            prev_approved = approved_dates[i - 1]
            if not pd.isna(prev_approved) and not pd.isna(policy_eff_dates[i]):
                any_gaps[i] = (policy_eff_dates[i] - prev_approved) / np.timedelta64(1, "D")

        group_by_policy = group.sort_values("POLICY_EFFECTIVE_DATE")
        customer_changes = (group_by_policy["CUSTOMER_KEY"] != group_by_policy["CUSTOMER_KEY"].shift(1)).astype(int)
        customer_changes.iloc[0] = 0
        cumulative_owner_changes = customer_changes.cumsum().reindex(group.index)

        loss_dates = group["LOSS_DATE"].values
        claims_365 = np.zeros(len(group), dtype=int)
        for i in range(len(group)):
            window_start = loss_dates[i] - np.timedelta64(365, "D")
            claims_365[i] = np.sum((loss_dates >= window_start) & (loss_dates <= loss_dates[i]))

        theft_flags_all.append(pd.Series(t_flags, index=group.index))
        theft_gaps_all.append(pd.Series(t_gaps, index=group.index))
        ctl_flags_all.append(pd.Series(c_flags, index=group.index))
        ctl_gaps_all.append(pd.Series(c_gaps, index=group.index))
        salvage_flags_all.append(pd.Series(s_flags, index=group.index))
        severe_counts_all.append(pd.Series(cum_severe, index=group.index))
        any_prev_gaps_all.append(pd.Series(any_gaps, index=group.index))
        owner_change_counts_all.append(cumulative_owner_changes)
        claims_365_all.append(pd.Series(claims_365, index=group.index))

    feat_df["F010_PREVIOUS_THEFT_FLAG"] = pd.concat(theft_flags_all).reindex(feat_df.index)
    feat_df["GAP_SINCE_PREVIOUS_THEFT_APPROVAL"] = pd.concat(theft_gaps_all).reindex(feat_df.index)
    feat_df["F011_PREVIOUS_CTL_FLAG"] = pd.concat(ctl_flags_all).reindex(feat_df.index)
    feat_df["GAP_SINCE_PREVIOUS_CTL_APPROVAL"] = pd.concat(ctl_gaps_all).reindex(feat_df.index)
    feat_df["F012_PREVIOUS_SALVAGE_FLAG"] = pd.concat(salvage_flags_all).reindex(feat_df.index)
    feat_df["F013_PREVIOUS_SEVERE_DAMAGE_COUNT"] = pd.concat(severe_counts_all).reindex(feat_df.index)
    feat_df["GAP_SINCE_ANY_PREVIOUS_CLAIM_APPROVAL"] = pd.concat(any_prev_gaps_all).reindex(feat_df.index)
    feat_df["F030_PREVIOUS_OWNER_CHANGE_COUNT"] = pd.concat(owner_change_counts_all).reindex(feat_df.index)
    feat_df["F029_CLAIMS_LAST_365_DAYS"] = pd.concat(claims_365_all).reindex(feat_df.index)
    feat_df["F014_PREVIOUS_REOPENED_CLAIM_COUNT"] = 0

    feat_df["F015_LIFETIME_CLAIM_AMOUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["INCURRED_AMOUNT"].transform("sum")
    feat_df["F016_AVERAGE_CLAIM_AMOUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["SETTLEMENT_AMOUNT"].transform("mean")

    feat_df["F017_CLAIM_SEVERITY_INDEX"] = feat_df["INCURRED_AMOUNT"] / feat_df["TOTAL_IDV"].replace(0, np.nan)
    feat_df["F017_CLAIM_SEVERITY_INDEX"] = feat_df["F017_CLAIM_SEVERITY_INDEX"].fillna(0)

    age_bins = [-0.01, 2, 5, 10, 100]
    age_labels = ["0-2 Years", "3-5 Years", "6-10 Years", "10+ Years"]
    feat_df["F018_VEHICLE_AGE_BAND"] = pd.cut(feat_df["VEHICLE_AGE"], bins=age_bins, labels=age_labels)

    idv_bins = [-0.01, 150000, 300000, 500000, np.inf]
    idv_labels = ["Low (<=1.5L)", "Medium (1.5L-3L)", "High (3L-5L)", "Very High (>5L)"]
    feat_df["F019_IDV_BAND"] = pd.cut(feat_df["TOTAL_IDV"], bins=idv_bins, labels=idv_labels)

    idv_p90 = feat_df["TOTAL_IDV"].quantile(0.90)
    feat_df["F020_LUXURY_VEHICLE_FLAG"] = (
        feat_df["VEH_MAKE"].isin(LUXURY_MAKES) | (feat_df["TOTAL_IDV"] >= idv_p90)
    ).astype(int)

    feat_df["F021_COMMERCIAL_VEHICLE_FLAG"] = feat_df["VEH_CLASS"].isin(COMMERCIAL_CLASSES).astype(int)
    feat_df["F022_DISTINCT_SURVEYOR_COUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["SURVEYOR_KEY"].transform("nunique")
    feat_df["F023_DISTINCT_DEALER_COUNT"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["DEALER_PARTY_KEY"].transform("nunique")
    feat_df["F024_ACCIDENT_LOCATION_DIVERSITY"] = feat_df.groupby("VEHICLE_REGISTRATION_NUMBER")["ACCIDENT_PLACE"].transform("nunique")

    suspicious_claim_flag = (
        (feat_df["F010_PREVIOUS_THEFT_FLAG"] == 1)
        | (feat_df["F011_PREVIOUS_CTL_FLAG"] == 1)
        | (feat_df["F012_PREVIOUS_SALVAGE_FLAG"] == 1)
        | (feat_df["F005_REGISTRATION_CHANGE_COUNT"] > 1)
        | (feat_df["F002_VEHICLE_POLICY_COUNT"] >= 3)
    ).astype(int)
    feat_df["SUSPICIOUS_CLAIM_FLAG"] = suspicious_claim_flag

    feat_df["SURVEYOR_SUSPICIOUS_CLAIM_COUNT"] = feat_df.groupby("SURVEYOR_KEY")["SUSPICIOUS_CLAIM_FLAG"].transform("sum")
    feat_df["DEALER_SUSPICIOUS_CLAIM_COUNT"] = feat_df.groupby("DEALER_PARTY_KEY")["SUSPICIOUS_CLAIM_FLAG"].transform("sum")
    feat_df["ACCIDENT_PLACE_PORTFOLIO_FREQUENCY"] = feat_df.groupby("ACCIDENT_PLACE")["CLAIM_KEY"].transform("count")

    def normalize(series):
        s_min, s_max = series.min(), series.max()
        if s_max == s_min:
            return pd.Series(0.0, index=series.index)
        return (series - s_min) / (s_max - s_min)

    repeat_usage_raw = (
        normalize(feat_df["F001_VEHICLE_CLAIM_COUNT"])
        + normalize(feat_df["F002_VEHICLE_POLICY_COUNT"])
        + normalize(feat_df["F003_DISTINCT_OWNER_COUNT"])
        + normalize(feat_df["F005_REGISTRATION_CHANGE_COUNT"])
    )
    feat_df["F025_VEHICLE_REPEAT_USAGE_SCORE"] = (repeat_usage_raw / 4) * 100

    fraud_history_raw = (
        feat_df["F010_PREVIOUS_THEFT_FLAG"]
        + feat_df["F011_PREVIOUS_CTL_FLAG"]
        + feat_df["F012_PREVIOUS_SALVAGE_FLAG"]
        + (feat_df["F014_PREVIOUS_REOPENED_CLAIM_COUNT"] > 0).astype(int)
    )
    feat_df["F026_VEHICLE_FRAUD_HISTORY_SCORE"] = (fraud_history_raw / 4) * 100

    financial_risk_raw = (
        normalize(feat_df["F015_LIFETIME_CLAIM_AMOUNT"])
        + normalize(feat_df["F016_AVERAGE_CLAIM_AMOUNT"])
        + normalize(feat_df["F017_CLAIM_SEVERITY_INDEX"])
    )
    feat_df["F027_VEHICLE_FINANCIAL_RISK_SCORE"] = (financial_risk_raw / 3) * 100

    lifecycle_risk_raw = (
        normalize(feat_df["F006_VEHICLE_AGE_AT_CLAIM"])
        + normalize(feat_df["F007_DAYS_SINCE_PREVIOUS_CLAIM"].fillna(feat_df["F007_DAYS_SINCE_PREVIOUS_CLAIM"].max()))
        + normalize(feat_df["F008_DAYS_SINCE_PREVIOUS_POLICY"].fillna(feat_df["F008_DAYS_SINCE_PREVIOUS_POLICY"].max()))
        + normalize(feat_df["GAP_SINCE_ANY_PREVIOUS_CLAIM_APPROVAL"].fillna(feat_df["GAP_SINCE_ANY_PREVIOUS_CLAIM_APPROVAL"].max()))
    )
    feat_df["F028_VEHICLE_LIFECYCLE_RISK_SCORE"] = (lifecycle_risk_raw / 4) * 100

    return feat_df
