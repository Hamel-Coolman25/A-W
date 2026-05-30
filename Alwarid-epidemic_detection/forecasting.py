"""
forecasting.py — Prévision épidémique court terme (1-2 semaines)
Couche 2 du module épidémie — ARIMA sur séries temporelles agrégées.

Principe :
  - Agrège les passages par semaine / pathologie / service
  - Ajuste un modèle ARIMA sur l'historique
  - Prédit 1-2 semaines avec intervalles de confiance
  - JAMAIS de prédiction au-delà de 2 semaines (trop incertain)

Référence : recommandations OMS pour la surveillance épidémique.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import json
from datetime import datetime, timedelta
from collections import defaultdict

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_OK = True
except ImportError:
    STATSMODELS_OK = False
    print("⚠️  statsmodels non installé — pip install statsmodels")


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FORECAST_WEEKS  = 2       # horizon max de prévision
MIN_HISTORY     = 3       # semaines minimum d'historique pour ARIMA
OUTPUT_DIR      = "notebooks/"

# Groupes symptomatiques (pour agréger par pathologie)
SYMPTOM_GROUPS = {
    "grippe_IRA": ["fièvre", "toux", "myalgie", "fatigue", "toux productive", "dyspnée"],
    "gastro":     ["vomissements", "diarrhée", "nausées", "douleur abdominale", "crampes abdominales"],
    "respiratoire": ["dyspnée", "toux productive", "douleur thoracique", "essoufflement"],
    "traumato":   ["traumatisme membre", "plaie", "fracture", "contusion"],
    "cardio":     ["douleur thoracique", "palpitations", "hypertension", "oppression poitrine"],
}


# ─────────────────────────────────────────────
# AGRÉGATION
# ─────────────────────────────────────────────

def aggregate_weekly(records: list[dict]) -> pd.DataFrame:
    """
    Agrège les passages par semaine calendaire.
    Retourne un DataFrame avec colonnes :
      week_start, total_passages, passages_normaux, passages_anomalies,
      + une colonne par groupe symptomatique
    """
    rows = []
    for rec in records:
        ts  = rec["timestamp_dt"] if "timestamp_dt" in rec else datetime.strptime(rec["timestamp"], "%Y-%m-%d %H:%M")
        # Début de la semaine (lundi)
        week_start = ts - timedelta(days=ts.weekday())
        week_start = week_start.replace(hour=0, minute=0, second=0, microsecond=0)

        syms = rec["symptomes"] if isinstance(rec["symptomes"], list) else json.loads(rec["symptomes"])

        row = {
            "week_start":  week_start,
            "is_anomaly":  int(rec.get("is_anomaly", 0)),
        }
        # Appartenance aux groupes symptomatiques
        for group, keywords in SYMPTOM_GROUPS.items():
            row[f"group_{group}"] = int(any(s in keywords for s in syms))

        rows.append(row)

    df = pd.DataFrame(rows)
    df["week_start"] = pd.to_datetime(df["week_start"])

    # Agrégation par semaine
    agg = df.groupby("week_start").agg(
        total_passages   =("is_anomaly", "count"),
        passages_anomalies=("is_anomaly", "sum"),
        **{f"n_{g}": (f"group_{g}", "sum") for g in SYMPTOM_GROUPS}
    ).reset_index()
    agg["passages_normaux"] = agg["total_passages"] - agg["passages_anomalies"]

    # Tri chronologique
    agg = agg.sort_values("week_start").reset_index(drop=True)
    return agg


# ─────────────────────────────────────────────
# MODÈLE ARIMA
# ─────────────────────────────────────────────

def _select_arima_order(series: pd.Series) -> tuple:
    """
    Sélectionne automatiquement l'ordre ARIMA (p, d, q).
    Test ADF pour stationnarité → d.
    Règles simples pour p et q adaptées aux séries courtes.
    """
    if not STATSMODELS_OK:
        return (1, 1, 1)

    # Test de stationnarité
    try:
        adf_result = adfuller(series.dropna(), autolag="AIC")
        p_value = adf_result[1]
        d = 0 if p_value < 0.05 else 1
    except Exception:
        d = 1

    # Pour séries courtes (< 10 points) : modèle simple
    if len(series) < 8:
        return (1, d, 0)
    elif len(series) < 15:
        return (1, d, 1)
    else:
        return (2, d, 1)


def fit_arima(series: pd.Series, column_name: str = "série") -> dict:
    """
    Ajuste un modèle ARIMA sur la série et retourne prévisions + IC.

    Retourne :
    {
        "forecast": [val_s1, val_s2],          # prévisions semaines 1 et 2
        "lower":    [low_s1, low_s2],          # borne inférieure IC 90%
        "upper":    [upp_s1, upp_s2],          # borne supérieure IC 90%
        "last_value": float,                   # dernière valeur observée
        "trend": "hausse" | "stable" | "baisse",
        "order": (p, d, q),
        "n_obs": int,
    }
    """
    series = series.dropna()

    if len(series) < MIN_HISTORY:
        print(f"   ⚠️  {column_name} : pas assez d'historique ({len(series)} semaines < {MIN_HISTORY})")
        last = float(series.iloc[-1]) if len(series) > 0 else 0.0
        return {
            "forecast":   [last, last],
            "lower":      [max(0, last * 0.7), max(0, last * 0.6)],
            "upper":      [last * 1.3, last * 1.4],
            "last_value": last,
            "trend":      "stable",
            "order":      (0, 0, 0),
            "n_obs":      len(series),
            "warning":    "historique insuffisant",
        }

    order = _select_arima_order(series)

    try:
        model  = ARIMA(series, order=order)
        result = model.fit()
        forecast = result.get_forecast(steps=FORECAST_WEEKS)
        mean_fc  = forecast.predicted_mean
        conf_int = forecast.conf_int(alpha=0.10)   # IC 90%

        # Clamp à 0 (pas de passages négatifs)
        f1 = max(0.0, float(mean_fc.iloc[0]))
        f2 = max(0.0, float(mean_fc.iloc[1]))
        l1 = max(0.0, float(conf_int.iloc[0, 0]))
        l2 = max(0.0, float(conf_int.iloc[1, 0]))
        u1 = max(0.0, float(conf_int.iloc[0, 1]))
        u2 = max(0.0, float(conf_int.iloc[1, 1]))

        last = float(series.iloc[-1])
        trend = "hausse" if f1 > last * 1.15 else "baisse" if f1 < last * 0.85 else "stable"

        return {
            "forecast":   [round(f1, 1), round(f2, 1)],
            "lower":      [round(l1, 1), round(l2, 1)],
            "upper":      [round(u1, 1), round(u2, 1)],
            "last_value": round(last, 1),
            "trend":      trend,
            "order":      order,
            "n_obs":      len(series),
        }

    except Exception as e:
        print(f"   ⚠️  ARIMA échec pour {column_name} : {e}")
        last = float(series.iloc[-1])
        return {
            "forecast":   [last, last],
            "lower":      [max(0, last * 0.8), max(0, last * 0.7)],
            "upper":      [last * 1.2, last * 1.3],
            "last_value": last,
            "trend":      "stable",
            "order":      order,
            "n_obs":      len(series),
            "warning":    str(e),
        }


# ─────────────────────────────────────────────
# PRÉVISIONS COMPLÈTES
# ─────────────────────────────────────────────

def forecast_all(records: list[dict]) -> dict:
    """
    Lance les prévisions ARIMA sur toutes les séries agrégées.
    Retourne un dictionnaire de prévisions par série.
    """
    print("📈 Agrégation hebdomadaire...")
    weekly = aggregate_weekly(records)
    print(f"   {len(weekly)} semaines d'historique disponibles")
    print(weekly[["week_start", "total_passages"]].to_string(index=False))

    results = {}

    # Prévision passages totaux
    print("\n📊 Ajustement ARIMA...")
    results["total_passages"] = fit_arima(weekly["total_passages"], "passages totaux")
    _print_forecast("Passages totaux", results["total_passages"])

    # Prévision par groupe symptomatique
    for group in SYMPTOM_GROUPS:
        col = f"n_{group}"
        if col in weekly.columns:
            results[group] = fit_arima(weekly[col], group)
            _print_forecast(group, results[group])

    return {"weekly": weekly, "forecasts": results}


def _print_forecast(name: str, fc: dict):
    trend_emoji = "📈" if fc["trend"] == "hausse" else "📉" if fc["trend"] == "baisse" else "➡️"
    print(f"   {trend_emoji} {name:20s} | Actuel: {fc['last_value']:.0f} | "
          f"S+1: {fc['forecast'][0]:.0f} [{fc['lower'][0]:.0f}-{fc['upper'][0]:.0f}] | "
          f"S+2: {fc['forecast'][1]:.0f} [{fc['lower'][1]:.0f}-{fc['upper'][1]:.0f}]")


# ─────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────

def plot_forecasts(weekly: pd.DataFrame, forecasts: dict, output_dir: str = OUTPUT_DIR):
    """
    Génère les graphiques de prévision avec intervalles de confiance.
    Style : courbe historique + zone IC grisée + prévision en pointillés.
    """
    series_to_plot = [
        ("total_passages", "Passages totaux", "#2980b9"),
        ("grippe_IRA",     "Grippe / IRA",    "#e74c3c"),
        ("gastro",         "Gastro-entérite", "#e67e22"),
        ("respiratoire",   "Respiratoire",    "#8e44ad"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    last_week  = weekly["week_start"].max()
    next_weeks = [last_week + timedelta(weeks=1), last_week + timedelta(weeks=2)]

    for ax, (key, label, color) in zip(axes, series_to_plot):
        col = "total_passages" if key == "total_passages" else f"n_{key}"

        if col not in weekly.columns and key not in forecasts:
            ax.set_visible(False)
            continue

        fc   = forecasts.get(key, forecasts.get("total_passages"))
        hist = weekly[col] if col in weekly.columns else weekly["total_passages"]
        weeks_hist = weekly["week_start"].tolist()

        # Historique
        ax.plot(weeks_hist, hist, color=color, lw=2, marker="o", markersize=4, label="Historique")
        ax.fill_between(weeks_hist, hist * 0.85, hist * 1.15, alpha=0.1, color=color)

        # Prévisions
        ax.plot(next_weeks, fc["forecast"], color=color, lw=2,
                linestyle="--", marker="D", markersize=6, label="Prévision")

        # Intervalle de confiance 90%
        ax.fill_between(
            next_weeks,
            fc["lower"],
            fc["upper"],
            alpha=0.25, color=color,
            label="IC 90%"
        )

        # Ligne de séparation historique / prévision
        ax.axvline(last_week + timedelta(days=3.5), color="gray",
                   linestyle=":", lw=1.5, alpha=0.7)
        ax.text(last_week + timedelta(days=4), ax.get_ylim()[1] * 0.95,
                "← Obs. | Prév. →", fontsize=8, color="gray")

        # Tendance
        trend_txt = {"hausse": "📈 Hausse", "baisse": "📉 Baisse", "stable": "➡️ Stable"}
        ax.set_title(f"{label}  —  {trend_txt[fc['trend']]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Nb passages / semaine")
        ax.legend(fontsize=8, loc="upper left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, fontsize=8)

    plt.suptitle(
        f"Prévisions épidémiques — Horizon 2 semaines\n"
        f"⚠️  Intervalles de confiance 90% — Ne pas extrapoler au-delà de 2 semaines",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    path = f"{output_dir}forecasts.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n✅ Graphique sauvegardé → {path}")
    return path


def generate_forecast_alerts(forecasts: dict) -> list[dict]:
    """
    Génère des alertes de prévision quand une hausse significative est attendue.
    Seuil : prévision S+1 > actuel * 1.30 (hausse de 30%)
    """
    alerts = []
    labels = {
        "total_passages": "Passages totaux",
        "grippe_IRA":     "Grippe / IRA",
        "gastro":         "Gastro-entérite",
        "respiratoire":   "Respiratoire",
    }

    for key, fc in forecasts.items():
        if key not in labels:
            continue
        last = fc["last_value"]
        f1   = fc["forecast"][0]
        if last > 0 and f1 > last * 1.30:
            pct = (f1 - last) / last * 100
            alerts.append({
                "type":     "forecast_hausse",
                "serie":    labels.get(key, key),
                "actuel":   last,
                "prevu_s1": f1,
                "hausse_pct": round(pct, 1),
                "ic_upper": fc["upper"][0],
                "message":  (
                    f"📈 Hausse prévue de {pct:.0f}% pour '{labels.get(key, key)}' "
                    f"la semaine prochaine ({last:.0f} → {f1:.0f} passages)"
                ),
                "disclaimer": "Prévision ARIMA — IC 90% — Ne pas extrapoler au-delà de 2 semaines",
            })

    return alerts


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from detector import load_csv

    print("=" * 60)
    print("  MODULE PRÉVISION ARIMA")
    print("=" * 60)

    records = load_csv("data/passages_patients.csv")
    result  = forecast_all(records)
    plot_forecasts(result["weekly"], result["forecasts"])

    alerts = generate_forecast_alerts(result["forecasts"])
    if alerts:
        print(f"\n🚨 {len(alerts)} alerte(s) de prévision :")
        for a in alerts:
            print(f"  {a['message']}")
    else:
        print("\n✅ Aucune hausse significative prévue.")
