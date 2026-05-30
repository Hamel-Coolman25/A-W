"""
data_generator.py — Générateur de données simulées pour le Module Épidémie
Calibré avec 3 sources réelles :

  1. MIMIC-IV Clinical Database Demo 2.2
       → Distribution horaire (pic 14h-20h)
       → Distribution par service (Urgences ~40%)
       → Distribution par jour (lundi/samedi sur-représentés)

  2. Synthea Canadian FHIR R4 (nov2021 + may2021)
       → Pathologies réelles : Condition.code.text par type d'encounter
       → Durées de passage : calculées depuis Encounter.period
       → Mapping ICD → symptômes français + groupes cliniques
       → Classes d'encounter : EMER (Urgences) vs AMB (ambulatoire)

  3. WHO FluNet — Maroc, semaines 2025-12 à 2026-11
       → Taux de positivité grippe hebdomadaire réel (Maroc)
       → Saisonnalité : pic semaine 51-52 (~44%), creux juillet-septembre (~0%)
       → Module la probabilité d'apparition des clusters grippaux

Structure d'un enregistrement :
  patient_id, timestamp, salle, service, symptomes,
  symptom_onset_date, exposure_date, duree_passage_min, is_anomaly, cluster_id
"""

import random
import csv
import json
import os
from datetime import datetime, timedelta, date
import numpy as np

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

START_DATE = datetime(2026, 3, 1)
END_DATE   = datetime(2026, 3, 28)

N_NORMAL   = 3000
N_CLUSTERS = 3

OUTPUT_FILE = "data/passages_patients.csv"

# Chemins Synthea (adaptés à la structure locale)
SYNTHEA_DIRS = [
    "data/synthea_sample_data_fhir_r4_nov2021/fhir",
    "data/synthetic_canadians_fhir_12may2021/fhir",
]
MAX_SYNTHEA_FILES = 200   # Nombre max de fichiers à parser (perf)


# ─────────────────────────────────────────────
# SOURCE 1 — MIMIC-IV
# Calibrations : distribution horaire, service, jour
# ─────────────────────────────────────────────

SALLES = {
    "Urgences":  ["Urgences-A", "Urgences-B", "Urgences-C"],
    "Médecine":  ["Med-1", "Med-2", "Med-3"],
    "Pédiatrie": ["Pédiatrie-A", "Pédiatrie-B"],
    "Gériatrie": ["Géria-1", "Géria-2"],
    "Chirurgie": ["Chir-1", "Chir-2"],
}

# MIMIC-IV : Emergency Department = ~40% des transferts
SERVICE_WEIGHTS = {
    "Urgences":  0.42,
    "Médecine":  0.28,
    "Pédiatrie": 0.12,
    "Gériatrie": 0.10,
    "Chirurgie": 0.08,
}

# Distribution horaire calibrée MIMIC-IV (pic réel 14h-20h)
HOUR_WEIGHTS = {
    0: 0.029, 1: 0.021, 2: 0.020, 3: 0.017, 4: 0.018, 5: 0.013,
    6: 0.018, 7: 0.011, 8: 0.014, 9: 0.026, 10: 0.023, 11: 0.033,
    12: 0.041, 13: 0.047, 14: 0.074, 15: 0.079, 16: 0.092, 17: 0.097,
    18: 0.086, 19: 0.055, 20: 0.060, 21: 0.054, 22: 0.039, 23: 0.032,
}
HOURS      = list(HOUR_WEIGHTS.keys())
HOUR_PROBS = list(HOUR_WEIGHTS.values())

# Distribution par jour calibrée MIMIC-IV
DAY_WEIGHTS = {
    0: 0.160,  # Lundi
    1: 0.149,  # Mardi
    2: 0.102,  # Mercredi
    3: 0.153,  # Jeudi
    4: 0.135,  # Vendredi
    5: 0.171,  # Samedi
    6: 0.131,  # Dimanche
}


# ─────────────────────────────────────────────
# SOURCE 2 — SYNTHEA FHIR
# Pathologies extraites de Condition.code.text
# Mapping vers symptômes français + groupes cliniques
# ─────────────────────────────────────────────

# Mapping Synthea Condition.text → groupe clinique + symptômes français
# Basé sur les conditions observées dans les fichiers FHIR Synthea Canadian
SYNTHEA_CONDITION_MAP = {
    # Respiratoire / IRA
    "Viral sinusitis (disorder)":             ("respiratoire", ["congestion nasale", "douleur sinusale", "fièvre légère"]),
    "Acute viral pharyngitis (disorder)":     ("grippe_IRA",   ["maux de gorge", "fièvre légère", "toux isolée"]),
    "Streptococcal sore throat (disorder)":   ("grippe_IRA",   ["maux de gorge", "fièvre", "douleur à la déglutition"]),
    "Acute bronchitis (disorder)":            ("respiratoire", ["toux productive", "dyspnée légère", "fièvre légère"]),
    "Childhood asthma":                       ("respiratoire", ["dyspnée", "toux", "sifflement respiratoire"]),
    "Asthma":                                 ("respiratoire", ["dyspnée", "toux", "sifflement respiratoire"]),
    "Pneumonia (disorder)":                   ("respiratoire", ["fièvre", "toux productive", "dyspnée", "douleur thoracique"]),
    "Influenza":                              ("grippe_IRA",   ["fièvre", "toux", "myalgie", "fatigue", "céphalée"]),
    "COVID-19":                               ("respiratoire", ["fièvre", "toux", "fatigue", "dyspnée"]),
    "Upper respiratory infection (disorder)": ("grippe_IRA",   ["congestion nasale", "toux isolée", "fièvre légère"]),
    "Sinusitis (disorder)":                   ("respiratoire", ["douleur sinusale", "congestion nasale", "fièvre légère"]),

    # Gastro-entérologique
    "Viral gastroenteritis":                  ("gastro",  ["vomissements", "diarrhée", "douleur abdominale", "nausées"]),
    "Gastroesophageal reflux disease":        ("gastro",  ["brûlures d'estomac", "nausées", "douleur épigastrique"]),
    "Appendicitis":                           ("gastro",  ["douleur abdominale", "fièvre", "nausées"]),
    "Diverticulitis":                         ("gastro",  ["douleur abdominale", "fièvre", "nausées"]),
    "Irritable bowel syndrome":               ("gastro",  ["crampes abdominales", "diarrhée", "ballonnements"]),
    "Nausea (finding)":                       ("gastro",  ["nausées", "vomissements"]),

    # Cardio-vasculaire
    "Hypertension":                           ("cardio", ["hypertension", "céphalée", "vertiges"]),
    "Essential hypertension (disorder)":      ("cardio", ["hypertension", "céphalée"]),
    "Heart failure (disorder)":               ("cardio", ["dyspnée", "oedème membres inférieurs", "fatigue"]),
    "Coronary Heart Disease":                 ("cardio", ["douleur thoracique", "oppression poitrine", "dyspnée"]),
    "Myocardial Infarction":                  ("cardio", ["douleur thoracique", "oppression poitrine", "douleur bras gauche"]),
    "Atrial Fibrillation":                    ("cardio", ["palpitations", "dyspnée", "fatigue"]),
    "Chest pain (finding)":                   ("cardio", ["douleur thoracique"]),
    "Palpitations (finding)":                 ("cardio", ["palpitations"]),
    "Ischemic heart disease (disorder)":      ("cardio", ["douleur thoracique", "oppression poitrine"]),

    # Traumatologie / Orthopédie
    "Fracture of bone (disorder)":            ("traumato", ["fracture", "douleur membre", "gonflement"]),
    "Closed fracture of hip":                 ("traumato", ["fracture", "douleur hanche", "impotence fonctionnelle"]),
    "Sprain of ankle joint (disorder)":       ("traumato", ["entorse", "douleur cheville", "gonflement"]),
    "Laceration (disorder)":                  ("traumato", ["plaie", "saignement"]),
    "Contusion (finding)":                    ("traumato", ["contusion", "douleur membre"]),
    "Low back pain (finding)":                ("traumato", ["douleur lombaire"]),
    "Chronic low back pain (finding)":        ("traumato", ["douleur lombaire", "raideur"]),
    "Knee pain (finding)":                    ("traumato", ["douleur genou"]),
    "Shoulder pain (finding)":                ("traumato", ["douleur épaule"]),

    # Neurologique / Autres
    "Seizure disorder":                       ("autres", ["convulsions", "perte de connaissance"]),
    "Epilepsy (disorder)":                    ("autres", ["convulsions", "confusion"]),
    "Migraine (disorder)":                    ("autres", ["céphalée intense", "photophobie", "nausées"]),
    "Headache (finding)":                     ("autres", ["céphalée"]),
    "Anxiety disorder":                       ("autres", ["anxiété", "palpitations", "dyspnée"]),
    "Major depressive disorder":              ("autres", ["asthénie", "anxiété"]),
    "Dizziness (finding)":                    ("autres", ["vertiges"]),
    "Urinary tract infection":                ("autres", ["brûlures mictionnelles", "fièvre légère", "pollakiurie"]),
    "Fever (finding)":                        ("grippe_IRA", ["fièvre"]),
    "Fatigue (finding)":                      ("autres", ["fatigue", "asthénie"]),
}

# Groupes symptomatiques de fallback (si Synthea absent ou condition non mappée)
SYMPTOMES_PAR_GROUPE = {
    "cardio": [
        ["douleur thoracique"], ["hypertension"], ["palpitations"],
        ["oppression poitrine"], ["douleur thoracique", "hypertension"],
    ],
    "traumato": [
        ["traumatisme membre"], ["plaie"], ["contusion"],
        ["fracture"], ["traumatisme membre", "douleur lombaire"],
    ],
    "respiratoire": [
        ["dyspnée légère"], ["toux isolée"], ["essoufflement"],
        ["dyspnée légère", "toux isolée"],
    ],
    "grippe_IRA": [
        ["fièvre légère"], ["fièvre légère", "toux isolée"], ["asthénie"],
    ],
    "gastro": [
        ["nausées"], ["douleur abdominale"],
    ],
    "autres": [
        ["céphalée"], ["vertige"], ["douleur lombaire"], ["anxiété"],
    ],
}

# Poids des groupes — baseline MIMIC-IV, affinés avec Synthea
GROUPE_WEIGHTS = {
    "cardio":      0.30,
    "traumato":    0.20,
    "respiratoire":0.20,
    "grippe_IRA":  0.15,
    "gastro":      0.07,
    "autres":      0.08,
}

# Durées de passage calibrées Synthea (Encounter.period en minutes)
# Classe EMER : médiane ~130min | Classe AMB : médiane ~15-30min
DUREE_PAR_SERVICE = {
    "Urgences":  (30, 180),   # EMER — calibré Synthea
    "Médecine":  (20, 90),    # AMB spécialisé
    "Pédiatrie": (15, 60),    # AMB pédiatrique
    "Gériatrie": (25, 120),   # AMB gériatrique
    "Chirurgie": (45, 240),   # Actes + suivi
}


# ─────────────────────────────────────────────
# SOURCE 3 — WHO FLUNET MAROC
# Taux de positivité hebdomadaire réel
# Maroc, sentinel sites, mars 2025 → mars 2026
# ─────────────────────────────────────────────

# Données FluNet Maroc extraites du CSV WHO
# Format : ISO week → taux de positivité (0.0 à 1.0)
FLUNET_MOROCCO = {
    "2025-12": 0.125, "2025-13": 0.139, "2025-14": 0.167, "2025-15": 0.000,
    "2025-16": 0.118, "2025-17": 0.043, "2025-18": 0.059, "2025-19": 0.000,
    "2025-20": 0.000, "2025-21": 0.053, "2025-22": 0.000, "2025-23": 0.111,
    "2025-24": 0.091, "2025-25": 0.250, "2025-26": 0.111, "2025-27": 0.000,
    "2025-28": 0.000, "2025-29": 0.000, "2025-30": 0.000, "2025-31": 0.000,
    "2025-32": 0.000, "2025-33": 0.000, "2025-34": 0.000, "2025-35": 0.000,
    "2025-36": 0.000, "2025-37": 0.000, "2025-38": 0.000, "2025-39": 0.031,
    "2025-40": 0.000, "2025-41": 0.000, "2025-42": 0.000, "2025-43": 0.015,
    "2025-44": 0.000, "2025-45": 0.093, "2025-46": 0.141, "2025-47": 0.157,
    "2025-48": 0.106, "2025-49": 0.287, "2025-50": 0.244, "2025-51": 0.446,
    "2025-52": 0.436, "2026-01": 0.440, "2026-02": 0.193, "2026-03": 0.279,
    "2026-04": 0.117, "2026-05": 0.151, "2026-06": 0.056, "2026-07": 0.045,
    "2026-08": 0.043, "2026-09": 0.091, "2026-10": 0.000,
}

def get_flunet_weight(dt: datetime) -> float:
    """
    Retourne le taux de positivité grippe FluNet Maroc
    pour la semaine ISO correspondant à la date donnée.
    Utilisé pour moduler la probabilité des cas grippaux.
    """
    iso = dt.isocalendar()
    week_key = f"{iso[0]}-{iso[1]:02d}"
    rate = FLUNET_MOROCCO.get(week_key, 0.05)  # 5% par défaut si semaine inconnue
    return rate

def flu_season_multiplier(dt: datetime) -> float:
    """
    Multiplie la probabilité grippe_IRA par un facteur
    basé sur la saisonnalité FluNet Maroc.
    Normalisé : taux moyen annuel ≈ 1.0
    Pic hiver → ~4x, creux été → ~0x
    """
    rate = get_flunet_weight(dt)
    # Taux moyen annuel Maroc ≈ 0.085
    avg_rate = 0.085
    multiplier = rate / avg_rate if avg_rate > 0 else 1.0
    return max(0.05, min(multiplier, 6.0))  # clamped [0.05, 6.0]


# ─────────────────────────────────────────────
# CHARGEMENT SYNTHEA (optionnel)
# ─────────────────────────────────────────────

def load_synthea_conditions(synthea_dirs: list, max_files: int = MAX_SYNTHEA_FILES) -> dict:
    """
    Parse les FHIR Bundles Synthea pour extraire :
    - La distribution réelle des pathologies (groupes cliniques)
    - Les durées de passage par classe d'encounter (EMER vs AMB)

    Retourne :
    {
        "groupe_counts": {"cardio": N, "respiratoire": N, ...},
        "duree_emer_min": int,   # p25 durée urgences
        "duree_emer_max": int,   # p75 durée urgences
        "synthea_loaded": bool
    }
    """
    groupe_counts = {g: 0 for g in GROUPE_WEIGHTS}
    durees_emer = []
    durees_amb  = []
    files_parsed = 0

    for synthea_dir in synthea_dirs:
        if not os.path.isdir(synthea_dir):
            continue

        json_files = [f for f in os.listdir(synthea_dir) if f.endswith(".json")]
        json_files = json_files[:max_files]

        for fname in json_files:
            fpath = os.path.join(synthea_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    bundle = json.load(f)

                entries = bundle.get("entry", [])
                files_parsed += 1

                for entry in entries:
                    resource = entry.get("resource", {})
                    rtype = resource.get("resourceType", "")

                    # Conditions → comptage groupes cliniques
                    if rtype == "Condition":
                        condition_text = resource.get("code", {}).get("text", "")
                        if condition_text in SYNTHEA_CONDITION_MAP:
                            groupe, _ = SYNTHEA_CONDITION_MAP[condition_text]
                            groupe_counts[groupe] = groupe_counts.get(groupe, 0) + 1

                    # Encounters → durées réelles
                    elif rtype == "Encounter":
                        enc_class = resource.get("class", {}).get("code", "")
                        period = resource.get("period", {})
                        start_str = period.get("start", "")
                        end_str   = period.get("end", "")
                        if start_str and end_str:
                            try:
                                s = datetime.fromisoformat(start_str)
                                e = datetime.fromisoformat(end_str)
                                dur = int((e - s).total_seconds() / 60)
                                if 1 <= dur <= 600:  # sanity check
                                    if enc_class == "EMER":
                                        durees_emer.append(dur)
                                    else:
                                        durees_amb.append(dur)
                            except Exception:
                                pass

            except Exception:
                pass

    if files_parsed == 0:
        return {"groupe_counts": groupe_counts, "synthea_loaded": False}

    # Durées percentiles pour calibration
    result = {
        "groupe_counts":  groupe_counts,
        "synthea_loaded": True,
        "files_parsed":   files_parsed,
    }

    if durees_emer:
        result["duree_emer_p25"] = int(np.percentile(durees_emer, 25))
        result["duree_emer_p75"] = int(np.percentile(durees_emer, 75))

    if durees_amb:
        result["duree_amb_p25"] = int(np.percentile(durees_amb, 25))
        result["duree_amb_p75"] = int(np.percentile(durees_amb, 75))

    return result


def compute_groupe_weights_from_synthea(synthea_data: dict) -> dict:
    """
    Si Synthea chargé : ajuste les poids des groupes cliniques
    selon la distribution réelle des pathologies observées.
    Fusionne avec les poids MIMIC-IV de base (50/50).
    """
    counts = synthea_data.get("groupe_counts", {})
    total  = sum(counts.values())

    if total == 0 or not synthea_data.get("synthea_loaded"):
        return GROUPE_WEIGHTS.copy()

    synthea_weights = {g: counts.get(g, 0) / total for g in GROUPE_WEIGHTS}

    # Fusion 50% MIMIC-IV + 50% Synthea
    merged = {}
    for g in GROUPE_WEIGHTS:
        merged[g] = 0.5 * GROUPE_WEIGHTS[g] + 0.5 * synthea_weights.get(g, 0)

    # Renormalisation
    total_merged = sum(merged.values())
    return {g: v / total_merged for g, v in merged.items()}


# ─────────────────────────────────────────────
# HELPERS GÉNÉRATION
# ─────────────────────────────────────────────

def random_timestamp(start: datetime, end: datetime) -> datetime:
    """
    Timestamp calibré MIMIC-IV.
    Distribution horaire : pic 14h-20h.
    Distribution par jour : lundi/samedi sur-représentés.
    """
    delta_days  = max((end - start).days, 1)
    day_offsets = list(range(delta_days))
    day_weights = [DAY_WEIGHTS[(start + timedelta(days=d)).weekday()] for d in day_offsets]
    day_offset  = random.choices(day_offsets, weights=day_weights, k=1)[0]
    ts = start + timedelta(days=day_offset)

    hour   = random.choices(HOURS, weights=HOUR_PROBS, k=1)[0]
    minute = random.randint(0, 59)
    return ts.replace(hour=hour, minute=minute, second=0, microsecond=0)


def pick_service() -> str:
    services = list(SERVICE_WEIGHTS.keys())
    weights  = list(SERVICE_WEIGHTS.values())
    return random.choices(services, weights=weights, k=1)[0]


def pick_salle(service: str) -> str:
    return random.choice(SALLES[service])


def pick_symptomes_normaux(groupe_weights: dict, ts: datetime) -> list:
    """
    Symptômes normaux pondérés.
    Intègre la saisonnalité FluNet Maroc sur le groupe grippe_IRA.
    """
    # Ajustement saisonnier FluNet sur grippe_IRA
    adjusted = groupe_weights.copy()
    flu_mult = flu_season_multiplier(ts)
    adjusted["grippe_IRA"] = adjusted.get("grippe_IRA", 0.12) * flu_mult

    # Renormalisation après ajustement saisonnier
    total = sum(adjusted.values())
    adjusted = {g: v / total for g, v in adjusted.items()}

    groupes  = list(adjusted.keys())
    weights  = list(adjusted.values())
    groupe   = random.choices(groupes, weights=weights, k=1)[0]
    symptomes = random.choice(SYMPTOMES_PAR_GROUPE[groupe])

    # 15% de chance de comorbidité (un symptôme d'un autre groupe)
    if random.random() < 0.15:
        autre_groupe = random.choice([g for g in groupes if g != groupe])
        extra = random.choice(SYMPTOMES_PAR_GROUPE[autre_groupe])
        symptomes = list(set(symptomes + extra))

    return symptomes


def pick_duree(service: str, synthea_data: dict = None) -> int:
    """
    Durée de passage calibrée.
    Si Synthea disponible : utilise les percentiles réels.
    Sinon : fallback MIMIC-IV.
    """
    if synthea_data and synthea_data.get("synthea_loaded"):
        if service == "Urgences":
            p25 = synthea_data.get("duree_emer_p25", 30)
            p75 = synthea_data.get("duree_emer_p75", 180)
            return random.randint(p25, p75)
        else:
            p25 = synthea_data.get("duree_amb_p25", 15)
            p75 = synthea_data.get("duree_amb_p75", 45)
            return random.randint(p25, p75)

    lo, hi = DUREE_PAR_SERVICE.get(service, (15, 90))
    return random.randint(lo, hi)


def compute_onset_and_exposure(timestamp: datetime, incubation_range: tuple) -> tuple:
    incubation    = random.randint(*incubation_range)
    onset_date    = (timestamp - timedelta(days=random.randint(0, 2))).date()
    exposure_date = (timestamp - timedelta(days=incubation + random.randint(0, 2))).date()
    return onset_date, exposure_date


def make_patient_id(index: int) -> str:
    return f"PAT-2026-{index:05d}"


# ─────────────────────────────────────────────
# CLUSTERS ÉPIDÉMIQUES
# ─────────────────────────────────────────────

CLUSTERS = [
    {
        "nom":       "Cluster Grippe — Urgences-A",
        "pathologie": "grippe",
        "service":   "Urgences",
        "salle":     "Urgences-A",
        "symptomes_cluster": ["fièvre", "toux", "fatigue", "myalgie", "céphalée"],
        "n_patients": 60,
        "incubation_jours": (1, 4),
        "fenetre_debut": START_DATE + timedelta(days=7),
        "fenetre_fin":   START_DATE + timedelta(days=10),
        "duree_passage": (30, 90),
        # FluNet : semaine 2026-10 → taux 0.000 (fin de saison)
        # Cluster reste simulé — représente cas nosocomiaux / cluster localisé
        "flunet_note": "Cluster localisé — indépendant de la saisonnalité globale",
    },
    {
        "nom":       "Cluster Gastro — Pédiatrie-B",
        "pathologie": "gastro-entérite",
        "service":   "Pédiatrie",
        "salle":     "Pédiatrie-B",
        "symptomes_cluster": ["vomissements", "diarrhée", "douleur abdominale", "fièvre", "nausées"],
        "n_patients": 45,
        "incubation_jours": (0, 2),
        "fenetre_debut": START_DATE + timedelta(days=14),
        "fenetre_fin":   START_DATE + timedelta(days=17),
        "duree_passage": (20, 60),
    },
    {
        "nom":       "Cluster Respiratoire — Med-2",
        "pathologie": "infection_respiratoire",
        "service":   "Médecine",
        "salle":     "Med-2",
        "symptomes_cluster": ["dyspnée", "toux productive", "fièvre", "douleur thoracique", "fatigue"],
        "n_patients": 40,
        "incubation_jours": (2, 6),
        "fenetre_debut": START_DATE + timedelta(days=20),
        "fenetre_fin":   START_DATE + timedelta(days=23),
        "duree_passage": (45, 120),
    },
]


# ─────────────────────────────────────────────
# GÉNÉRATION DONNÉES NORMALES
# ─────────────────────────────────────────────

def generate_normal_passages(n: int, groupe_weights: dict, synthea_data: dict, start_index: int = 0) -> list:
    records = []
    for i in range(n):
        service   = pick_service()
        salle     = pick_salle(service)
        ts        = random_timestamp(START_DATE, END_DATE)
        symptomes = pick_symptomes_normaux(groupe_weights, ts)
        onset, exposure = compute_onset_and_exposure(ts, (0, 3))
        duree     = pick_duree(service, synthea_data)

        records.append({
            "patient_id":         make_patient_id(start_index + i),
            "timestamp":          ts.strftime("%Y-%m-%d %H:%M"),
            "salle":              salle,
            "service":            service,
            "symptomes":          json.dumps(symptomes, ensure_ascii=False),
            "symptom_onset_date": str(onset),
            "exposure_date":      str(exposure),
            "duree_passage_min":  duree,
            "is_anomaly":         0,
            "cluster_id":         "",
        })
    return records


# ─────────────────────────────────────────────
# GÉNÉRATION CLUSTERS ÉPIDÉMIQUES
# ─────────────────────────────────────────────

def generate_cluster(cluster: dict, start_index: int) -> list:
    records = []
    for i in range(cluster["n_patients"]):
        ts = random_timestamp(cluster["fenetre_debut"], cluster["fenetre_fin"])

        n_sym     = random.randint(2, len(cluster["symptomes_cluster"]))
        symptomes = random.sample(cluster["symptomes_cluster"], n_sym)
        onset, exposure = compute_onset_and_exposure(ts, cluster["incubation_jours"])

        records.append({
            "patient_id":         make_patient_id(start_index + i),
            "timestamp":          ts.strftime("%Y-%m-%d %H:%M"),
            "salle":              cluster["salle"],
            "service":            cluster["service"],
            "symptomes":          json.dumps(symptomes, ensure_ascii=False),
            "symptom_onset_date": str(onset),
            "exposure_date":      str(exposure),
            "duree_passage_min":  random.randint(*cluster["duree_passage"]),
            "is_anomaly":         1,
            "cluster_id":         cluster["nom"],
        })
    return records


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def generate_dataset():
    print("=" * 60)
    print("  GÉNÉRATEUR DE DONNÉES — Module Épidémie SihhaTek")
    print("  3 sources : MIMIC-IV + Synthea FHIR + WHO FluNet")
    print("=" * 60)

    # ── Étape 1 : Chargement Synthea ──────────────────────────
    print("\n📂 Chargement Synthea FHIR...")
    synthea_data = load_synthea_conditions(SYNTHEA_DIRS)

    if synthea_data.get("synthea_loaded"):
        n_files = synthea_data.get("files_parsed", 0)
        counts  = synthea_data.get("groupe_counts", {})
        print(f"   ✅ {n_files} fichiers patients chargés")
        print(f"   Pathologies par groupe :")
        for g, c in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"     • {g:15s} : {c} occurrences")
        if "duree_emer_p25" in synthea_data:
            print(f"   Durée urgences  : {synthea_data['duree_emer_p25']}–{synthea_data['duree_emer_p75']} min (P25–P75)")
        if "duree_amb_p25" in synthea_data:
            print(f"   Durée ambulat.  : {synthea_data['duree_amb_p25']}–{synthea_data['duree_amb_p75']} min (P25–P75)")
    else:
        print("   ⚠️  Synthea non trouvé — fallback MIMIC-IV uniquement")
        print(f"   (chemins cherchés : {SYNTHEA_DIRS})")

    # ── Étape 2 : Poids des groupes (MIMIC + Synthea) ─────────
    groupe_weights = compute_groupe_weights_from_synthea(synthea_data)
    print(f"\n📊 Poids des groupes cliniques (fusionnés MIMIC + Synthea) :")
    for g, w in sorted(groupe_weights.items(), key=lambda x: -x[1]):
        bar = "█" * int(w * 40)
        print(f"   {g:15s} : {w:.3f}  {bar}")

    # ── Étape 3 : Saisonnalité FluNet ─────────────────────────
    week_2026_10 = get_flunet_weight(START_DATE + timedelta(days=14))  # semaine ~10 mars 2026
    flu_mult     = flu_season_multiplier(START_DATE + timedelta(days=14))
    print(f"\n🦠 FluNet Maroc — semaine simulation (mars 2026) :")
    print(f"   Taux positivité : {week_2026_10:.1%}")
    print(f"   Multiplicateur grippe_IRA : ×{flu_mult:.2f}")
    print(f"   (pic hiver 2025-52 : 44% → ×{0.446/0.085:.1f}x / creux été : ×0.05x)")

    # ── Étape 4 : Génération ──────────────────────────────────
    print(f"\n🔄 Génération du dataset...")
    all_records = []

    normal = generate_normal_passages(N_NORMAL, groupe_weights, synthea_data, start_index=0)
    all_records.extend(normal)
    print(f"   ✅ {len(normal)} passages normaux générés")

    current_index = N_NORMAL
    for cluster in CLUSTERS:
        cluster_records = generate_cluster(cluster, start_index=current_index)
        all_records.extend(cluster_records)
        current_index += len(cluster_records)
        print(f"   ✅ Cluster '{cluster['nom']}' — {len(cluster_records)} patients")

    # Tri chronologique (important pour ARIMA et détection temporelle)
    all_records.sort(key=lambda r: r["timestamp"])

    # ── Étape 5 : Export ──────────────────────────────────────
    os.makedirs("data", exist_ok=True)

    fieldnames = [
        "patient_id", "timestamp", "salle", "service",
        "symptomes", "symptom_onset_date", "exposure_date",
        "duree_passage_min", "is_anomaly", "cluster_id"
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    # ── Stats finales ─────────────────────────────────────────
    total     = len(all_records)
    anomalies = sum(1 for r in all_records if r["is_anomaly"] == 1)
    normaux   = total - anomalies

    print(f"\n{'='*60}")
    print(f"✅ Dataset généré : {OUTPUT_FILE}")
    print(f"   Total     : {total}")
    print(f"   Normaux   : {normaux} ({normaux/total*100:.1f}%)")
    print(f"   Anomalies : {anomalies} ({anomalies/total*100:.1f}%)")
    print(f"\n   Clusters :")
    for c in CLUSTERS:
        print(f"     • {c['nom']}")
        print(f"       {c['fenetre_debut'].date()} → {c['fenetre_fin'].date()}")

    print(f"\n   Calibrations actives :")
    print(f"     ✅ MIMIC-IV   : pic 14h-20h, Urgences=42%, distribution ICD")
    if synthea_data.get("synthea_loaded"):
        print(f"     ✅ Synthea    : {synthea_data.get('files_parsed')} patients FHIR, pathologies + durées réelles")
    else:
        print(f"     ⚠️  Synthea    : non chargé (placer les fichiers dans {SYNTHEA_DIRS})")
    print(f"     ✅ FluNet OMS : saisonnalité grippe Maroc (×{flu_mult:.2f} en mars 2026)")
    print(f"{'='*60}")


if __name__ == "__main__":
    generate_dataset()
