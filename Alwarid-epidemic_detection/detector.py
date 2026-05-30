"""
detector.py — Détection d'épidémie & logique d'alertes
Étape 5 : orchestration des deux couches + règles métier

Pipeline :
  CSV → CamemBERT → features → LSTM → erreur → seuil → alerte
"""

import json
import csv
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

from models.symptom_encoder   import SymptomEncoder
from models.lstm_autoencoder  import (
    load_model, predict, extract_temporal_features,
    build_feature_vector, build_sequences, WINDOW_SIZE
)

# ─────────────────────────────────────────────
# CONFIG ALERTES
# ─────────────────────────────────────────────
ALERT_LEVELS = {
    "surveillance":   {"color": "🟡", "score_min": 1.0, "action": "Logger, surveiller"},
    "alerte_precoce": {"color": "🟠", "score_min": 1.5, "action": "Notifier médecin référent"},
    "alerte_critique":{"color": "🔴", "score_min": 2.5, "action": "Notifier admin + médecins"},
}

# Règles métier : cluster spatial/temporel
SPATIAL_WINDOW_MINUTES = 120   # même salle, 2h
SPATIAL_MIN_PATIENTS   = 3     # au moins 3 patients
TEMPORAL_WINDOW_DAYS   = 3     # même créneau sur 3 jours différents
SIMILARITY_THRESHOLD   = 0.75  # similarité cosine min pour "même symptômes"


# ─────────────────────────────────────────────
# CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────

def load_csv(filepath: str) -> list[dict]:
    """Charge le CSV des passages patients."""
    records = []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["symptomes"]       = json.loads(row["symptomes"])
            row["duree_passage_min"] = int(row["duree_passage_min"])
            row["timestamp_dt"]   = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M")
            records.append(row)
    # Tri chronologique
    records.sort(key=lambda r: r["timestamp_dt"])
    return records


# ─────────────────────────────────────────────
# ENCODAGE DU DATASET COMPLET
# ─────────────────────────────────────────────

def encode_dataset(records: list[dict], encoder: SymptomEncoder) -> np.ndarray:
    """
    Encode tous les passages en vecteurs features NUMÉRIQUES pour le LSTM.

    On abandonne les 768 dims CamemBERT comme input LSTM :
    ils sont trop homogènes (mean~0, std~0.15) → MSE ~0.001 partout
    → le modèle reconstruit tout uniformément → seuil inutilisable.

    À la place : 20 features numériques interprétables avec une vraie
    variance entre passages normaux et anormaux.

    Feature vector (20 dims) :
      Temporelles (4) :
        0  heure normalisée (0-1)
        1  jour semaine normalisé (0-1)
        2  week-end (0/1)
        3  durée passage normalisée (0-1, max=240)

      Contextuelles densité (6) :
        4  nb patients même salle sur 1h glissante (norm. /10)
        5  nb patients même salle sur 6h glissantes (norm. /30)
        6  nb patients même service sur 1h glissante (norm. /20)
        7  nb patients même service sur 6h glissantes (norm. /60)
        8  densité globale sur 1h (tous services, norm. /50)
        9  nb symptômes du passage (norm. /10)

      Similarité sémantique (3) :
        10 similarité cosine moy. avec 3 derniers passages même salle
        11 similarité cosine moy. avec 5 derniers passages même service
        12 similarité cosine moy. avec 5 derniers passages globaux

      Spike / tendance (4) :
        13 ratio passages salle aujourd'hui vs moyenne 7j (norm. /5)
        14 ratio passages service aujourd'hui vs moyenne 7j (norm. /5)
        15 ratio passages globaux aujourd'hui vs moyenne 7j (norm. /3)
        16 accélération : ratio heure actuelle vs heure précédente même salle

      Patient (3) :
        17 patient déjà vu dans cette salle dans les 48h (0/1)
        18 patient déjà vu dans ce service dans les 7j (0/1)
        19 nb passages du patient dans les 7j (norm. /5)
    """
    print(f"⏳ Encodage de {len(records)} passages (features numériques)...")

    # Pré-calculer les embeddings CamemBERT une seule fois
    # (utilisés uniquement pour les similarités cosine — pas pour le LSTM directement)
    symptomes_list = [r["symptomes"] for r in records]
    embeddings     = encoder.encode_batch(symptomes_list)   # (N, 768) — pour similarités

    feature_matrix = []
    for i, rec in enumerate(records):
        fv = _build_numerical_features(records, i, embeddings)
        feature_matrix.append(fv)

    arr = np.array(feature_matrix, dtype=np.float32)
    print(f"✅ Encodage terminé — shape: {arr.shape}")
    print(f"   Mean={arr.mean():.4f}  Std={arr.std():.4f}  Min={arr.min():.4f}  Max={arr.max():.4f}")
    return arr


def _build_numerical_features(records: list[dict], i: int, embeddings: np.ndarray) -> np.ndarray:
    """Construit le vecteur de 20 features numériques pour le passage i."""
    rec = records[i]
    ts  = rec["timestamp_dt"]
    fv  = np.zeros(20, dtype=np.float32)

    # ── 0-3 : Temporelles ────────────────────────────────────────────
    fv[0] = ts.hour / 23.0
    fv[1] = ts.weekday() / 6.0
    fv[2] = 1.0 if ts.weekday() >= 5 else 0.0
    fv[3] = min(rec["duree_passage_min"], 240) / 240.0

    # ── 4-8 : Densité spatiale/temporelle ────────────────────────────
    t1h  = ts - timedelta(hours=1)
    t6h  = ts - timedelta(hours=6)
    nb_salle_1h = nb_salle_6h = nb_svc_1h = nb_svc_6h = nb_global_1h = 0
    for j in range(max(0, i - 200), i):
        r  = records[j]
        rts = r["timestamp_dt"]
        in1h = rts >= t1h
        in6h = rts >= t6h
        if in6h:
            if r["salle"]   == rec["salle"]:   nb_salle_6h += 1
            if r["service"] == rec["service"]: nb_svc_6h   += 1
        if in1h:
            if r["salle"]   == rec["salle"]:   nb_salle_1h += 1
            if r["service"] == rec["service"]: nb_svc_1h   += 1
            nb_global_1h += 1
    fv[4] = min(nb_salle_1h,  10) / 10.0
    fv[5] = min(nb_salle_6h,  30) / 30.0
    fv[6] = min(nb_svc_1h,    20) / 20.0
    fv[7] = min(nb_svc_6h,    60) / 60.0
    fv[8] = min(nb_global_1h, 50) / 50.0
    fv[9] = min(len(rec["symptomes"]), 10) / 10.0

    # ── 10-12 : Similarité sémantique ────────────────────────────────
    def cos_sim(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    e_i = embeddings[i]

    # Avec les 3 derniers passages même salle
    prev_salle = [j for j in range(max(0,i-30), i) if records[j]["salle"] == rec["salle"]][-3:]
    fv[10] = float(np.mean([cos_sim(e_i, embeddings[j]) for j in prev_salle])) if prev_salle else 0.0

    # Avec les 5 derniers passages même service
    prev_svc = [j for j in range(max(0,i-50), i) if records[j]["service"] == rec["service"]][-5:]
    fv[11] = float(np.mean([cos_sim(e_i, embeddings[j]) for j in prev_svc])) if prev_svc else 0.0

    # Avec les 5 passages précédents globaux
    prev_global = list(range(max(0, i-5), i))
    fv[12] = float(np.mean([cos_sim(e_i, embeddings[j]) for j in prev_global])) if prev_global else 0.0

    # ── 13-16 : Spike / tendance ─────────────────────────────────────
    today     = ts.date()
    t7j       = ts - timedelta(days=7)
    cnt_salle_by_day   = defaultdict(int)
    cnt_svc_by_day     = defaultdict(int)
    cnt_global_by_day  = defaultdict(int)
    prev_hour_salle    = 0
    cur_hour_salle     = 0
    t_prev_h = ts - timedelta(hours=1)

    for j in range(max(0, i - 500), i):
        r   = records[j]
        rts = r["timestamp_dt"]
        if rts < t7j:
            continue
        d = rts.date()
        if r["salle"] == rec["salle"]:
            cnt_salle_by_day[d] += 1
            if rts >= t_prev_h: cur_hour_salle  += 1
            elif rts >= (t_prev_h - timedelta(hours=1)): prev_hour_salle += 1
        if r["service"] == rec["service"]: cnt_svc_by_day[d]    += 1
        cnt_global_by_day[d] += 1

    def spike_ratio(counts_by_day, norm):
        today_cnt = counts_by_day.get(today, 0)
        past      = [v for d, v in counts_by_day.items() if d != today]
        avg       = float(np.mean(past)) if past else 1.0
        return min(today_cnt / (avg + 1e-3), norm) / norm

    fv[13] = spike_ratio(cnt_salle_by_day,  5.0)
    fv[14] = spike_ratio(cnt_svc_by_day,    5.0)
    fv[15] = spike_ratio(cnt_global_by_day, 3.0)
    fv[16] = min(cur_hour_salle / (prev_hour_salle + 1e-3), 5.0) / 5.0

    # ── 17-19 : Patient ──────────────────────────────────────────────
    t48h = ts - timedelta(hours=48)
    t7j2 = ts - timedelta(days=7)
    n_patient_7j = 0
    seen_salle_48h = seen_svc_7j = False
    for j in range(max(0, i - 200), i):
        r = records[j]
        if r["patient_id"] != rec["patient_id"]:
            continue
        rts = r["timestamp_dt"]
        if rts >= t48h and r["salle"] == rec["salle"]:
            seen_salle_48h = True
        if rts >= t7j2 and r["service"] == rec["service"]:
            seen_svc_7j = True
        if rts >= t7j2:
            n_patient_7j += 1
    fv[17] = 1.0 if seen_salle_48h else 0.0
    fv[18] = 1.0 if seen_svc_7j    else 0.0
    fv[19] = min(n_patient_7j, 5) / 5.0

    return fv


# ─────────────────────────────────────────────
# DÉTECTION PAR ISOLATION FOREST
# ─────────────────────────────────────────────

IF_MODEL_PATH    = "models/isolation_forest.pkl"
SCALER_PATH      = "models/scaler.pkl"
IF_CONTAMINATION = 0.05   # ~5% d'anomalies estimées


def train_isolation_forest(
    feature_matrix_normal: np.ndarray,
    model_path: str = IF_MODEL_PATH,
    scaler_path: str = SCALER_PATH,
    contamination: float = IF_CONTAMINATION,
) -> tuple:
    """
    Entraîne l'Isolation Forest sur les données normales uniquement.
    Retourne (model, scaler).

    Pourquoi Isolation Forest plutôt que LSTM Autoencoder ?
    - Plus adapté aux petits datasets (< 10k échantillons)
    - Pas besoin de séquences temporelles — chaque passage est évalué
    - Interprétable : chaque feature contribue au score
    - Converge toujours — pas de problème de seuil ou de loss
    """
    print(f"🌲 Entraînement Isolation Forest...")
    print(f"   Données normales : {feature_matrix_normal.shape}")

    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_matrix_normal)

    # Isolation Forest
    model = IsolationForest(
        n_estimators=200,       # plus d'arbres = plus stable
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,              # parallélisation
    )
    model.fit(X_scaled)

    # Sauvegarde
    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)
    print(f"   ✅ Modèle sauvegardé → {model_path}")
    print(f"   ✅ Scaler sauvegardé → {scaler_path}")

    return model, scaler


def load_isolation_forest(
    model_path: str = IF_MODEL_PATH,
    scaler_path: str = SCALER_PATH,
) -> tuple:
    """Charge le modèle et le scaler."""
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def detect_anomalies_if(
    feature_matrix: np.ndarray,
    records: list[dict],
    model,
    scaler,
) -> tuple:
    """
    Applique l'Isolation Forest sur tous les passages.
    Retourne (anomalies, scores) où scores est un array continu.

    Score IF : plus négatif = plus anormal.
    On le convertit en score positif normalisé (0=normal, 1=très anormal).
    """
    X_scaled = scaler.transform(feature_matrix)

    # Prédictions : -1 = anomalie, 1 = normal
    predictions = model.predict(X_scaled)           # -1 ou 1
    raw_scores  = model.decision_function(X_scaled) # plus négatif = plus anormal

    # Normaliser en score [0, 1] (1 = très anormal)
    score_min = raw_scores.min()
    score_max = raw_scores.max()
    anomaly_scores = 1 - (raw_scores - score_min) / (score_max - score_min + 1e-8)

    anomalies = []
    for i, (pred, score) in enumerate(zip(predictions, anomaly_scores)):
        if pred == -1:
            rec = records[i]
            anomalies.append({
                "patient_id":    rec["patient_id"],
                "timestamp":     rec["timestamp"],
                "salle":         rec["salle"],
                "service":       rec["service"],
                "symptomes":     rec["symptomes"],
                "if_score":      round(float(score), 4),
                "raw_score":     round(float(raw_scores[i]), 6),
                "feature_vector": feature_matrix[i].tolist(),
            })

    return anomalies, anomaly_scores


def explain_anomaly(record_features: np.ndarray, scaler, feature_names: list) -> dict:
    """
    Explique pourquoi un passage a été signalé comme anomalie.
    Retourne les 3 features les plus déviantes vs la moyenne normale.
    """
    # Features standardisées
    scaled = scaler.transform(record_features.reshape(1, -1))[0]
    # Les features avec la valeur absolue standardisée la plus haute = les plus déviantes
    deviations = {feature_names[i]: abs(float(scaled[i])) for i in range(len(feature_names))}
    top3 = sorted(deviations.items(), key=lambda x: -x[1])[:3]
    return {"top_features": top3}


FEATURE_NAMES = [
    "heure", "jour_semaine", "week_end", "duree_passage",
    "nb_salle_1h", "nb_salle_6h", "nb_service_1h", "nb_service_6h",
    "densite_globale_1h", "nb_symptomes",
    "sim_cosine_salle", "sim_cosine_service", "sim_cosine_global",
    "spike_salle_7j", "spike_service_7j", "spike_global_7j", "acceleration_horaire",
    "patient_vu_salle_48h", "patient_vu_service_7j", "nb_passages_patient_7j",
]


# ─────────────────────────────────────────────
# DÉTECTION PAR RÈGLES MÉTIER
# ─────────────────────────────────────────────

def detect_spatial_clusters(
    records: list[dict],
    encoder: SymptomEncoder,
) -> list[dict]:
    """
    Cluster spatial : N patients dans la même salle sur fenêtre courte
    avec symptômes similaires.
    """
    alerts = []
    by_salle = defaultdict(list)
    for r in records:
        by_salle[r["salle"]].append(r)

    for salle, passages in by_salle.items():
        passages.sort(key=lambda x: x["timestamp_dt"])
        for i, ref in enumerate(passages):
            cluster = [ref]
            for other in passages[i+1:]:
                delta = (other["timestamp_dt"] - ref["timestamp_dt"]).total_seconds() / 60
                if delta > SPATIAL_WINDOW_MINUTES:
                    break
                sim = encoder.similarity(ref["symptomes"], other["symptomes"])
                if sim >= SIMILARITY_THRESHOLD:
                    cluster.append(other)

            if len(cluster) >= SPATIAL_MIN_PATIENTS:
                alerts.append({
                    "type":         "cluster_spatial",
                    "salle":        salle,
                    "service":      ref["service"],
                    "n_patients":   len(cluster),
                    "fenetre_debut": cluster[0]["timestamp"],
                    "fenetre_fin":  cluster[-1]["timestamp"],
                    "symptomes_ref": ref["symptomes"],
                    "patients":     [c["patient_id"] for c in cluster],
                })
    return alerts


def detect_temporal_clusters(
    records: list[dict],
    encoder: SymptomEncoder,
) -> list[dict]:
    """
    Cluster temporel : même créneau horaire (±2h), jours différents,
    mêmes symptômes → pattern récurrent.
    """
    alerts = []
    # Grouper par (service, tranche horaire)
    by_service_hour = defaultdict(list)
    for r in records:
        hour_slot = r["timestamp_dt"].hour // 2   # tranches de 2h
        key = (r["service"], hour_slot)
        by_service_hour[key].append(r)

    for (service, slot), passages in by_service_hour.items():
        if len(passages) < 3:
            continue
        # Vérifier que les jours sont distincts
        jours = {p["timestamp_dt"].date() for p in passages}
        if len(jours) < TEMPORAL_WINDOW_DAYS:
            continue

        # Vérifier cohérence symptomatique
        embeddings = encoder.encode_batch([p["symptomes"] for p in passages])
        mean_vec   = embeddings.mean(axis=0)
        sims       = [
            float(np.dot(e, mean_vec) / (np.linalg.norm(e) * np.linalg.norm(mean_vec) + 1e-8))
            for e in embeddings
        ]
        if np.mean(sims) >= SIMILARITY_THRESHOLD:
            alerts.append({
                "type":          "cluster_temporel",
                "service":       service,
                "creneau_heures": f"{slot*2}h-{slot*2+2}h",
                "n_jours":        len(jours),
                "n_patients":     len(passages),
                "symptomes_dominants": passages[0]["symptomes"],
                "coherence_score": round(float(np.mean(sims)), 3),
            })

    return alerts


# ─────────────────────────────────────────────
# SCORING & NIVEAU D'ALERTE
# ─────────────────────────────────────────────

def compute_alert_level(score: float) -> dict:
    """Retourne le niveau d'alerte en fonction du score LSTM."""
    level = None
    for name, cfg in sorted(ALERT_LEVELS.items(), key=lambda x: -x[1]["score_min"]):
        if score >= cfg["score_min"]:
            level = name
            break
    if level is None:
        return {"level": "normal", "color": "🟢", "action": "Aucune action requise"}
    cfg = ALERT_LEVELS[level]
    return {"level": level, "color": cfg["color"], "action": cfg["action"]}


def format_alert(anomaly: dict, alert_level: dict) -> dict:
    """Formate une alerte pour affichage / API."""
    return {
        "alert_level":  alert_level["level"],
        "color":        alert_level["color"],
        "action":       alert_level["action"],
        "patient_id":   anomaly["patient_id"],
        "timestamp":    anomaly["timestamp"],
        "salle":        anomaly["salle"],
        "service":      anomaly["service"],
        "symptomes":    anomaly["symptomes"],
        "score":        anomaly["lstm_score"],
        "message":      (
            f"Comportement anormal détecté dans {anomaly['salle']} "
            f"(score={anomaly['lstm_score']:.2f}x seuil) — vérifiez"
        ),
        "explication":  (
            f"Fenêtre analysée : {anomaly['window_start']} → {anomaly['window_end']}. "
            f"Erreur de reconstruction LSTM : {anomaly['lstm_error']:.6f}."
        ),
        # ⚠️ Jamais de diagnostic — uniquement "comportement anormal"
        "disclaimer":   "Aide à la décision — Le médecin décide du niveau d'action.",
    }


# ─────────────────────────────────────────────
# PIPELINE COMPLET
# ─────────────────────────────────────────────

def format_alert_if(anomaly: dict, alert_level: dict) -> dict:
    """Formate une alerte Isolation Forest pour affichage / API."""
    # Trouver les features les plus déviantes pour l'explication
    fv = np.array(anomaly["feature_vector"])
    explanation_parts = []
    if fv[4] > 0.5:
        explanation_parts.append(f"densité élevée dans la salle ({fv[4]*10:.0f} patients/1h)")
    if fv[13] > 0.6:
        explanation_parts.append(f"spike +{fv[13]*500:.0f}% vs moyenne 7j")
    if fv[10] > 0.75:
        explanation_parts.append(f"symptômes similaires aux passages précédents (sim={fv[10]:.2f})")
    if not explanation_parts:
        explanation_parts.append("pattern inhabituel détecté sur plusieurs features")

    return {
        "alert_level":  alert_level["level"],
        "color":        alert_level["color"],
        "action":       alert_level["action"],
        "patient_id":   anomaly["patient_id"],
        "timestamp":    anomaly["timestamp"],
        "salle":        anomaly["salle"],
        "service":      anomaly["service"],
        "symptomes":    anomaly["symptomes"],
        "score":        anomaly["if_score"],
        "message":      (
            f"Comportement anormal détecté dans {anomaly['salle']} "
            f"(score={anomaly['if_score']:.2f}) — vérifiez"
        ),
        "explication":  "Signaux : " + " | ".join(explanation_parts),
        "disclaimer":   "Aide à la décision — Le médecin décide du niveau d'action.",
    }


def run_detection(
    csv_path:   str = "data/passages_patients.csv",
    model_path: str = "models/model.pt",
) -> dict:
    """
    Pipeline complet de détection.
    Retourne toutes les alertes LSTM + règles métier.
    """
    print("=" * 60)
    print("🦠 MODULE DÉTECTION ÉPIDÉMIE — PIPELINE COMPLET")
    print("=" * 60)

    # 1. Chargement
    records = load_csv(csv_path)
    print(f"\n📂 {len(records)} passages chargés depuis {csv_path}")

    # 2. Encoder
    encoder = SymptomEncoder()

    # 3. Features
    feature_matrix = encode_dataset(records, encoder)

    # 4. Modèle Isolation Forest
    if_model, scaler = load_isolation_forest()
    print(f"\n📦 Isolation Forest chargé")

    # 5. Détection IF
    if_anomalies, anomaly_scores = detect_anomalies_if(feature_matrix, records, if_model, scaler)
    print(f"\n🔍 Isolation Forest : {len(if_anomalies)} anomalies détectées")

    # 6. Alertes formatées
    alerts = []
    for anomaly in if_anomalies:
        level = compute_alert_level(anomaly["if_score"])
        alerts.append(format_alert_if(anomaly, level))

    # 7. Règles métier
    spatial_clusters  = detect_spatial_clusters(records, encoder)
    temporal_clusters = detect_temporal_clusters(records, encoder)
    print(f"🗺️  Clusters spatiaux  : {len(spatial_clusters)}")
    print(f"📅 Clusters temporels : {len(temporal_clusters)}")

    # 8. Résumé
    critiques  = [a for a in alerts if a["alert_level"] == "alerte_critique"]
    precoces   = [a for a in alerts if a["alert_level"] == "alerte_precoce"]
    surveille  = [a for a in alerts if a["alert_level"] == "surveillance"]

    print(f"\n{'='*60}")
    print(f"📊 RÉSUMÉ DES ALERTES")
    print(f"  🔴 Critiques   : {len(critiques)}")
    print(f"  🟠 Précoces    : {len(precoces)}")
    print(f"  🟡 Surveillance: {len(surveille)}")
    print(f"  Clusters spatiaux  : {len(spatial_clusters)}")
    print(f"  Clusters temporels : {len(temporal_clusters)}")
    print(f"{'='*60}\n")

    return {
        "alerts":            alerts,
        "spatial_clusters":  spatial_clusters,
        "temporal_clusters": temporal_clusters,
        "summary": {
            "total_records":      len(records),
            "lstm_anomalies":     len(lstm_anomalies),
            "alerte_critique":    len(critiques),
            "alerte_precoce":     len(precoces),
            "surveillance":       len(surveille),
            "spatial_clusters":   len(spatial_clusters),
            "temporal_clusters":  len(temporal_clusters),
        },
    }


if __name__ == "__main__":
    results = run_detection()
    # Afficher les 5 premières alertes critiques
    for a in results["alerts"][:5]:
        print(f"{a['color']} [{a['alert_level'].upper()}] {a['message']}")