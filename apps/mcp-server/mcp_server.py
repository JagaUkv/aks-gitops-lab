"""plant-db MCP server: the Connected Plant Postgres database as MCP tools.

Transport : Streamable HTTP at  http://<host>:8000/mcp  (stateless, JSON)
Guard-rails (defence in depth):
  1. connects as role mcp_reader  -> SELECT-only grants
  2. role default_transaction_read_only = on, statement_timeout = 5s
  3. connects to plantdb-ro       -> a streaming REPLICA, never the primary
  4. query_sql accepts a single SELECT/WITH and wraps it in LIMIT 200
  5. Istio AuthorizationPolicy demands x-api-key from outside the namespace
Embeddings: Azure OpenAI with an Entra ID token (Workload Identity id-ai) -
no API keys. LLM_PROVIDER=ollama switches to the in-cluster fallback.
"""
import json
import math
import os
import re

import httpx
import psycopg
from openai import AzureOpenAI, OpenAI
from mcp.server.fastmcp import FastMCP
from psycopg.rows import dict_row

DB_URI = os.environ["DB_URI"]
SCORER_URL = os.getenv("SCORER_URL", "http://scorer.mlops.svc.cluster.local:8080")
EMBED_MODEL = os.getenv("EMBED_MODEL", "embed")
_llm = None


def llm():
    """OpenAI-compatible client: Azure OpenAI via Entra ID, or Ollama."""
    global _llm
    if _llm is None:
        if os.getenv("LLM_PROVIDER", "azure") == "azure":
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            token = get_bearer_token_provider(
                DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
            _llm = AzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                               api_version=os.getenv("OPENAI_API_VERSION", "2024-10-21"),
                               azure_ad_token_provider=token)
        else:
            _llm = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key="ollama")
    return _llm

_sec = {}
try:  # newer SDKs ship DNS-rebinding protection; behind Istio we rely on authz instead
    from mcp.server.transport_security import TransportSecuritySettings
    _sec = {"transport_security": TransportSecuritySettings(
        enable_dns_rebinding_protection=False)}
except ImportError:
    pass

mcp = FastMCP(
    "plant-db",
    instructions=("Read-only access to a plant's IoT telemetry (pumps, compressors), "
                  "ML anomaly detections and equipment manuals. Units: temperature "
                  "degC, pressure bar, vibration mm/s RMS, flow m3/h. Times are UTC."),
    host="0.0.0.0", port=8000, stateless_http=True, json_response=True, **_sec)


def q(sql: str, params=None) -> list[dict]:
    with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
        rows = conn.execute(sql, params).fetchall()
    return json.loads(json.dumps(rows, default=str))     # datetimes/decimals -> str


@mcp.tool()
def list_devices() -> list[dict]:
    """List all devices with type, site and install date."""
    return q("SELECT * FROM devices ORDER BY device_id")


@mcp.tool()
def device_health() -> list[dict]:
    """Last-hour health per device: readings, avg temperature, max vibration,
    avg flow, anomaly count and last-seen time."""
    return q("SELECT * FROM v_device_health ORDER BY anomalies_1h DESC")


@mcp.tool()
def device_summary(device_id: str, hours: int = 1) -> dict:
    """Min/avg/max of every sensor for one device over the last N hours (max 72)."""
    hours = max(1, min(int(hours), 72))
    rows = q("""SELECT count(*) AS readings,
                  round(min(temperature)::numeric, 2) AS min_temp,
                  round(avg(temperature)::numeric, 2) AS avg_temp,
                  round(max(temperature)::numeric, 2) AS max_temp,
                  round(avg(pressure)::numeric, 2)    AS avg_pressure,
                  round(avg(vibration)::numeric, 2)   AS avg_vibration,
                  round(max(vibration)::numeric, 2)   AS max_vibration,
                  round(avg(flow)::numeric, 1)        AS avg_flow,
                  min(ts) AS first_ts, max(ts) AS last_ts
                FROM telemetry
               WHERE device_id = %s AND ts > now() - make_interval(hours => %s)""",
             (device_id, hours))
    anomalies = q("""SELECT count(*) AS n FROM anomalies
                     WHERE device_id = %s AND ts > now() - make_interval(hours => %s)""",
                  (device_id, hours))[0]["n"]
    return {"device_id": device_id, "hours": hours, **rows[0], "anomalies": anomalies}


@mcp.tool()
def recent_anomalies(limit: int = 20, device_id: str | None = None) -> list[dict]:
    """Most recent anomalies detected by the ML model, with the sensor values."""
    limit = max(1, min(int(limit), 100))
    return q("""SELECT a.ts, a.device_id, round(a.score::numeric, 3) AS score,
                       a.model_version, t.temperature, t.pressure, t.vibration, t.flow
                  FROM anomalies a JOIN telemetry t ON t.id = a.telemetry_id
                 WHERE (%(d)s::text IS NULL OR a.device_id = %(d)s)
                 ORDER BY a.ts DESC LIMIT %(n)s""", {"d": device_id, "n": limit})


@mcp.tool()
def get_schema() -> list[dict]:
    """Tables, views and columns you can query with query_sql."""
    return q("""SELECT table_name, column_name, data_type FROM information_schema.columns
                 WHERE table_schema = 'public' AND table_name <> 'manuals'
                 ORDER BY table_name, ordinal_position""")


@mcp.tool()
def query_sql(sql: str) -> list[dict]:
    """Run ONE read-only SELECT (or WITH ... SELECT). Max 200 rows, 5 s timeout.
    Call get_schema first."""
    s = sql.strip().rstrip(";")
    if ";" in s or not re.match(r"(?is)^\s*(select|with)\b", s):
        raise ValueError("Only a single SELECT/WITH statement is allowed.")
    return q(f"SELECT * FROM ({s}) AS sub LIMIT 200")


def _embed(text: str) -> list[float]:
    return llm().embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


@mcp.tool()
def search_manuals(question: str, k: int = 3) -> list[dict]:
    """Semantic search over equipment O&M manuals (thresholds, causes, actions)."""
    docs = q("SELECT id, device_type, title, chunk, embedding FROM manuals")
    qv = None
    try:
        qv = _embed(question)
    except Exception:
        pass
    if qv and all(d["embedding"] for d in docs):
        ranked = sorted(docs, key=lambda d: _cos(qv, d["embedding"]), reverse=True)
    else:                                             # keyword fallback
        words = set(re.findall(r"\w{4,}", question.lower()))
        ranked = sorted(docs, key=lambda d: -sum(w in d["chunk"].lower() for w in words))
    return [{k_: d[k_] for k_ in ("device_type", "title", "chunk")} for d in ranked[:k]]


@mcp.tool()
def score_reading(device_type: str, temperature: float, pressure: float,
                  vibration: float, flow: float) -> dict:
    """Ask the champion ML model whether a (hypothetical) reading is anomalous."""
    r = httpx.post(f"{SCORER_URL}/score", timeout=10, json=[{
        "device_type": device_type, "temperature": temperature, "pressure": pressure,
        "vibration": vibration, "flow": flow}])
    r.raise_for_status()
    return r.json()


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
