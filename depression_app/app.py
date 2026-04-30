"""
app.py  –  Depression Risk Prediction System
Single-page  |  Flask + Jinja2 + MySQL + Random Forest (18 features)
"""

from flask import Flask, render_template, request, jsonify
import mysql.connector
import joblib
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "deprisk-secret-2024"

DB_CONFIG = {
    "host":     os.getenv("DB_HOST",     "localhost"),
    "user":     os.getenv("DB_USER",     "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME",     "depression_db"),
}

MODEL_PATH  = os.path.join("model", "depression_model.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")

model, scaler = None, None
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)


def get_db():
    return mysql.connector.connect(**DB_CONFIG)


def init_db():
    try:
        conn = get_db()
        cur  = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                patient_id  INT AUTO_INCREMENT PRIMARY KEY,
                age         INT         NOT NULL,
                gender      VARCHAR(10) NOT NULL,
                created_at  TIMESTAMP   DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id  INT AUTO_INCREMENT PRIMARY KEY,
                patient_id     INT         NOT NULL,
                sleep_quality  INT,
                sleep_duration FLOAT,
                appetite       VARCHAR(5),
                interest       INT,
                fatigue        INT,
                mood           INT,
                concentration  INT,
                worthlessness  INT,
                crying         VARCHAR(5),
                physical_aches VARCHAR(5),
                hopelessness   INT,
                social         VARCHAR(5),
                stress         INT,
                substance_use  VARCHAR(5),
                physical_act   INT,
                family_hist    VARCHAR(5),
                risk_level     VARCHAR(20),
                probability    FLOAT,
                predicted_at   TIMESTAMP  DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
            )
        """)
        conn.commit()
        cur.close(); conn.close()
    except Exception as e:
        print(f"[DB init warning] {e}")


@app.route("/")
def index():
    init_db()
    try:
        conn = get_db()
        cur  = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT pr.risk_level, pr.probability, pr.predicted_at, p.age, p.gender
            FROM predictions pr
            JOIN patients p ON p.patient_id = pr.patient_id
            ORDER BY pr.predicted_at DESC LIMIT 20
        """)
        history = cur.fetchall()
        cur.execute("SELECT COUNT(*) AS c FROM patients")
        total_patients = cur.fetchone()["c"]
        cur.execute("SELECT COUNT(*) AS c FROM predictions")
        total_preds = cur.fetchone()["c"]
        cur.execute("SELECT risk_level, COUNT(*) AS c FROM predictions GROUP BY risk_level")
        risk_counts = {r["risk_level"]: r["c"] for r in cur.fetchall()}
        cur.close(); conn.close()
    except:
        history, total_patients, total_preds, risk_counts = [], 0, 0, {}

    return render_template("index.html",
        history=history, total_patients=total_patients,
        total_preds=total_preds, risk_counts=risk_counts)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json()

        age            = int(d["age"])
        gender         = d["gender"]
        sleep_quality  = int(d["sleep_quality"])
        sleep_duration = float(d["sleep_duration"])
        appetite       = d["appetite"]
        interest       = int(d["interest"])
        fatigue        = int(d["fatigue"])
        mood           = int(d["mood"])
        concentration  = int(d["concentration"])
        worthlessness  = int(d["worthlessness"])
        crying         = d["crying"]
        physical_aches = d["physical_aches"]
        hopelessness   = int(d["hopelessness"])
        social         = d["social"]
        stress         = int(d["stress"])
        substance_use  = d["substance_use"]
        physical_act   = int(d["physical_act"])
        family_hist    = d["family_hist"]

        if model and scaler:
            features = np.array([[
                age,
                1 if gender == "Male" else 0,
                sleep_quality, sleep_duration,
                1 if appetite       == "Yes" else 0,
                interest, fatigue, mood, concentration, worthlessness,
                1 if crying         == "Yes" else 0,
                1 if physical_aches == "Yes" else 0,
                social_val := (1 if social == "Yes" else 0),
                stress,
                1 if substance_use  == "Yes" else 0,
                physical_act, family_hist_val := (1 if family_hist == "Yes" else 0),
                hopelessness,
            ]])
            # Fix: walrus operator not supported in array literal in older Python
            features = np.array([[
                age,
                1 if gender == "Male" else 0,
                sleep_quality, sleep_duration,
                1 if appetite       == "Yes" else 0,
                interest, fatigue, mood, concentration, worthlessness,
                1 if crying         == "Yes" else 0,
                1 if physical_aches == "Yes" else 0,
                1 if social         == "Yes" else 0,
                stress,
                1 if substance_use  == "Yes" else 0,
                physical_act,
                1 if family_hist    == "Yes" else 0,
                hopelessness,
            ]])
            features_s = scaler.transform(features)
            pred_label = int(model.predict(features_s)[0])
            proba      = float(model.predict_proba(features_s)[0][pred_label])
            risk_map   = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}
            risk_level = risk_map[pred_label]
        else:
            risk_level, proba, pred_label = "Low Risk", 0.5, 0

        conn = get_db()
        cur  = conn.cursor()
        cur.execute("INSERT INTO patients (age, gender) VALUES (%s, %s)", (age, gender))
        pid = cur.lastrowid
        cur.execute("""
            INSERT INTO predictions
            (patient_id, sleep_quality, sleep_duration, appetite, interest,
             fatigue, mood, concentration, worthlessness, crying,
             physical_aches, hopelessness, social, stress, substance_use,
             physical_act, family_hist, risk_level, probability)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (pid, sleep_quality, sleep_duration, appetite, interest,
              fatigue, mood, concentration, worthlessness, crying,
              physical_aches, hopelessness, social, stress, substance_use,
              physical_act, family_hist, risk_level, round(proba, 4)))
        conn.commit()
        cur.close(); conn.close()

        return jsonify({"success": True, "risk_level": risk_level,
                        "probability": round(proba * 100, 1), "label": pred_label})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
