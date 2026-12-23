from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.common.errors import AnalysisError, InvalidArgumentError
from src.common.validation import require_non_empty


@dataclass(frozen=True)
class KMetrics:
    k: int
    inertia: float
    silhouette: float
    fit_time_s: float


@dataclass(frozen=True)
class KMeansEvaluation:
    metrics: list[KMetrics]
    elbow_k: int
    best_silhouette_k: int
    best_silhouette_score: float
    selected_k: int


@dataclass(frozen=True)
class ClusterPersona:
    cluster_id: int
    name: str
    count: int
    share_pct: float
    summary: str
    business_action: str


@dataclass(frozen=True)
class KMeansFitResult:
    k: int
    model: KMeans
    labels: np.ndarray
    inertia: float
    silhouette: float
    fit_time_s: float
    profile_raw_means: pd.DataFrame
    profile_scaled_means: pd.DataFrame
    personas: list[ClusterPersona]


def detect_elbow_k(metrics: list[KMetrics]) -> int:
    if len(metrics) < 3:
        return metrics[0].k
    ks = np.array([m.k for m in metrics], dtype=float)
    inertias = np.array([m.inertia for m in metrics], dtype=float)
    ks_norm = (ks - ks.min()) / (ks.max() - ks.min())
    in_norm = (inertias - inertias.min()) / (inertias.max() - inertias.min())
    p1 = np.array([ks_norm[0], in_norm[0]])
    p2 = np.array([ks_norm[-1], in_norm[-1]])
    line_vec = p2 - p1
    line_len = float(np.linalg.norm(line_vec))
    if line_len == 0.0:
        return metrics[0].k
    distances = [
        abs(float(line_vec[0] * (y - p1[1]) - line_vec[1] * (x - p1[0]))) / line_len
        for x, y in zip(ks_norm, in_norm, strict=True)
    ]
    return int(metrics[int(np.argmax(distances))].k)


def evaluate_kmeans_range(
    scaled_df: pd.DataFrame,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
    n_init: int = 10,
    selected_k_override: int | None = None,
) -> KMeansEvaluation:
    require_non_empty(scaled_df, name="scaled credit card dataset")
    if k_min < 2 or k_max < k_min:
        raise InvalidArgumentError(f"Invalid k range: [{k_min}, {k_max}]. Require 2 <= k_min <= k_max.")
    if len(scaled_df) <= k_max:
        raise InvalidArgumentError(
            f"Dataset has {len(scaled_df)} rows, which must exceed k_max={k_max}."
        )

    x = scaled_df.to_numpy(dtype=float)
    metrics: list[KMetrics] = []
    for k in range(k_min, k_max + 1):
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(x)
        elapsed = time.perf_counter() - t0
        sil = float(silhouette_score(x, labels))
        metrics.append(
            KMetrics(
                k=k,
                inertia=float(km.inertia_),
                silhouette=sil,
                fit_time_s=elapsed,
            )
        )

    elbow_k = detect_elbow_k(metrics)
    best_sil_metric = max(metrics, key=lambda m: m.silhouette)
    selected_k = selected_k_override if selected_k_override is not None else elbow_k
    if not (k_min <= selected_k <= k_max):
        raise InvalidArgumentError(f"selected_k={selected_k} outside evaluated range [{k_min}, {k_max}].")

    return KMeansEvaluation(
        metrics=metrics,
        elbow_k=elbow_k,
        best_silhouette_k=best_sil_metric.k,
        best_silhouette_score=best_sil_metric.silhouette,
        selected_k=selected_k,
    )


def _infer_personas(
    profile_raw: pd.DataFrame,
    profile_scaled: pd.DataFrame,
    counts: pd.Series,
) -> list[ClusterPersona]:
    total = int(counts.sum())
    used_names: set[str] = set()
    personas: list[ClusterPersona] = []

    for cid in profile_raw.index:
        z = profile_scaled.loc[cid]
        raw = profile_raw.loc[cid]
        cnt = int(counts.loc[cid])
        share = 100.0 * cnt / total

        z_purch = float(z.get("PURCHASES", 0.0))
        z_cash = float(z.get("CASH_ADVANCE", 0.0))
        z_bal = float(z.get("BALANCE", 0.0))
        z_pfreq = float(z.get("PURCHASES_FREQUENCY", 0.0))
        z_inst = float(z.get("PURCHASES_INSTALLMENTS_FREQUENCY", 0.0))
        z_full = float(z.get("PRC_FULL_PAYMENT", 0.0))

        if z_purch >= 1.5:
            base_name = "VIP / High-Value Big Spenders"
            summary = (
                f"Highest purchase volume (${raw.get('PURCHASES', 0):,.0f} avg), "
                f"high credit limit (${raw.get('CREDIT_LIMIT', 0):,.0f}), and strong payment volume "
                f"(${raw.get('PAYMENTS', 0):,.0f}). Active across both one-off and installment purchases."
            )
            action = "Target with premium rewards cards, concierge perks, credit-line upgrades, and retention offers."
        elif z_cash >= 0.8 and z_bal >= 0.6:
            base_name = "Cash-Advance & High-Balance Revolvers"
            summary = (
                f"Heavy reliance on cash advances (${raw.get('CASH_ADVANCE', 0):,.0f} avg, "
                f"{raw.get('CASH_ADVANCE_TRX', 0):.1f} trx), elevated balance (${raw.get('BALANCE', 0):,.0f}), "
                f"and very low full-payment rate ({100.0 * raw.get('PRC_FULL_PAYMENT', 0):.1f}%)."
            )
            action = "Apply proactive credit-risk monitoring, debt-consolidation plans, and lower-APR structured repayment offers."
        elif z_pfreq >= 0.5 or z_inst >= 0.5:
            base_name = "Frequent Everyday / Installment Shoppers"
            summary = (
                f"Consistent retail spenders (purchase frequency {raw.get('PURCHASES_FREQUENCY', 0):.2f}, "
                f"installment frequency {raw.get('PURCHASES_INSTALLMENTS_FREQUENCY', 0):.2f}) with moderate balances "
                f"(${raw.get('BALANCE', 0):,.0f}) and higher full-payment discipline ({100.0 * raw.get('PRC_FULL_PAYMENT', 0):.1f}%)."
            )
            action = "Promote cashback categories, 0% APR installment merchant partnerships, and loyalty tier accelerators."
        elif z_full >= 0.5 and z_bal < 0.0:
            base_name = "Low-Balance Full Payers"
            summary = (
                f"Low revolving balance (${raw.get('BALANCE', 0):,.0f}) with high full-payment rate "
                f"({100.0 * raw.get('PRC_FULL_PAYMENT', 0):.1f}%) and conservative credit utilization."
            )
            action = "Encourage higher card share-of-wallet via everyday spend bonuses and autopay incentives."
        else:
            base_name = "Low-Activity / Frugal Cardholders"
            summary = (
                f"Lowest purchase volume (${raw.get('PURCHASES', 0):,.0f}) and purchase frequency "
                f"({raw.get('PURCHASES_FREQUENCY', 0):.2f}), modest balances (${raw.get('BALANCE', 0):,.0f}), "
                f"and lower credit limits (${raw.get('CREDIT_LIMIT', 0):,.0f})."
            )
            action = "Run activation campaigns (welcome-back spend bonuses, recurring bill-pay incentives) to prevent dormancy/churn."

        name = base_name
        suffix = 2
        while name in used_names:
            name = f"{base_name} ({suffix})"
            suffix += 1
        used_names.add(name)

        personas.append(
            ClusterPersona(
                cluster_id=int(cid),
                name=name,
                count=cnt,
                share_pct=share,
                summary=summary,
                business_action=action,
            )
        )
    return personas


def fit_final_kmeans(
    scaled_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    k: int,
    random_state: int = 42,
    n_init: int = 10,
) -> KMeansFitResult:
    require_non_empty(scaled_df, name="scaled credit card dataset")
    require_non_empty(cleaned_df, name="cleaned credit card dataset")
    if len(scaled_df) != len(cleaned_df):
        raise AnalysisError("scaled_df and cleaned_df must have the same number of rows.")

    x = scaled_df.to_numpy(dtype=float)
    t0 = time.perf_counter()
    model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
    labels = model.fit_predict(x)
    elapsed = time.perf_counter() - t0
    sil = float(silhouette_score(x, labels))

    raw_with_label = cleaned_df.copy()
    raw_with_label["Cluster"] = labels
    scaled_with_label = scaled_df.copy()
    scaled_with_label["Cluster"] = labels

    profile_raw = raw_with_label.groupby("Cluster").mean(numeric_only=True)
    profile_scaled = scaled_with_label.groupby("Cluster").mean(numeric_only=True)
    counts = raw_with_label["Cluster"].value_counts().sort_index()
    personas = _infer_personas(profile_raw, profile_scaled, counts)

    return KMeansFitResult(
        k=k,
        model=model,
        labels=labels,
        inertia=float(model.inertia_),
        silhouette=sil,
        fit_time_s=elapsed,
        profile_raw_means=profile_raw,
        profile_scaled_means=profile_scaled,
        personas=personas,
    )
