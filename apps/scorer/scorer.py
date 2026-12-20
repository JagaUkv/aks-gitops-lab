"""Online scoring service.

* Serves the model registered as  models:/iot-anomaly@champion
* Hot-reloads when the alias moves (checked every 60 s) - promotion in
  the registry IS the deployment, no redeploy needed.
* Background loop scores new telemetry rows and writes anomalies.
"""
import logging
import os
import threading
import time

import mlflow.sklearn
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("scorer")
NAME = "iot-anomaly"
COLS = ["temperature", "pressure", "vibration", "flow", "device_type"]
DB_URI = os.environ["DB_RW_URI"]
state = {"model": None, "version": None, "scored": 0, "anomalies": 0}


def refresh_model() -> None:
    mv = MlflowClient().get_model_version_by_alias(NAME, "champion")
    if mv.version != state["version"]:
        state["model"] = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
        log.info("loaded champion version %s (was %s)", mv.version, state["version"])
        state["version"] = mv.version


def model_watcher() -> None:
    while True:
        try:
            refresh_model()
        except Exception as ex:                       # no champion yet, MLflow down...
            log.warning("model refresh: %s", ex)
        time.sleep(60)


def batch_scorer() -> None:
    last_id = None
    while True:
        try:
            with psycopg.connect(DB_URI) as conn:
                if last_id is None:                   # start ~2000 rows back
                    last_id = conn.execute(
                        "SELECT coalesce(max(id), 0) - 2000 FROM telemetry").fetchone()[0]
                rows = conn.execute(
                    """SELECT id, device_id, ts, temperature, pressure, vibration,
                              flow, device_type
                         FROM telemetry WHERE id > %s ORDER BY id LIMIT 5000""",
                    (last_id,)).fetchall()
                model = state["model"]
                if rows and model is not None:
                    df = pd.DataFrame(rows, columns=["id", "device_id", "ts"] + COLS)
                    pred = model.predict(df[COLS])
                    score = -model.decision_function(df[COLS])   # higher = more anomalous
                    hits = [(int(r.id), r.device_id, r.ts, float(s), str(state["version"]))
                            for r, p, s in zip(df.itertuples(), pred, score) if p == -1]
                    with conn.cursor() as cur:
                        cur.executemany(
                            """INSERT INTO anomalies (telemetry_id, device_id, ts, score,
                                                      model_version)
                               VALUES (%s, %s, %s, %s, %s)
                               ON CONFLICT (telemetry_id) DO NOTHING""", hits)
                    state["scored"] += len(df)
                    state["anomalies"] += len(hits)
                    last_id = int(df.id.max())
                    log.info("scored %d rows, %d anomalies (model v%s)",
                             len(df), len(hits), state["version"])
        except Exception as ex:
            log.error("batch scorer: %s", ex)
        time.sleep(15)


threading.Thread(target=model_watcher, daemon=True).start()
threading.Thread(target=batch_scorer, daemon=True).start()
app = FastAPI(title="iot-anomaly scorer")


class Reading(BaseModel):
    device_type: str
    temperature: float
    pressure: float
    vibration: float
    flow: float


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/model")
def model_info():
    return {k: state[k] for k in ("version", "scored", "anomalies")}


@app.post("/score")
def score(readings: list[Reading]):
    model = state["model"]
    if model is None:
        raise HTTPException(503, "no champion model yet - run training")
    df = pd.DataFrame([r.model_dump() for r in readings])[COLS]
    pred = model.predict(df)
    s = -model.decision_function(df)
    return {"model_version": state["version"],
            "results": [{"anomaly": bool(p == -1), "score": round(float(x), 4)}
                        for p, x in zip(pred, s)]}
