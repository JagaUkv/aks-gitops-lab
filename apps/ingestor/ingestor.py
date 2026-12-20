"""Event Hubs -> Postgres ingestor.

* Competing consumers: every replica joins consumer group "ingestor";
  partitions are balanced between replicas via the blob checkpoint store.
* At-least-once: checkpoint only AFTER the DB commit; duplicates are
  absorbed by UNIQUE(device_id, ts) + ON CONFLICT DO NOTHING (idempotent).
* No connection strings: Workload Identity -> DefaultAzureCredential.
"""
import logging
import os
import threading

import psycopg
from azure.eventhub import EventHubConsumerClient
from azure.eventhub.extensions.checkpointstoreblob import BlobCheckpointStore
from azure.identity import DefaultAzureCredential

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("ingestor")
logging.getLogger("azure").setLevel(logging.WARNING)

SQL = """INSERT INTO telemetry (device_id, device_type, ts, temperature, pressure,
                                vibration, flow, label_fault, enqueued_at)
         VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
         ON CONFLICT (device_id, ts) DO NOTHING"""
lock = threading.Lock()          # one DB connection shared by partition threads
conn = None


def db():
    global conn
    if conn is None or conn.closed:
        conn = psycopg.connect(os.environ["DB_URI"])
    return conn


def on_batch(ctx, events):
    global conn
    if not events:
        return
    rows = []
    for e in events:
        try:
            b = e.body_as_json()
            rows.append((b["device_id"], b.get("device_type"), b["ts"],
                         b["temperature"], b["pressure"], b["vibration"], b["flow"],
                         bool(b.get("label_fault", False)), e.enqueued_time))
        except Exception as ex:                       # poison message: skip it
            log.warning("skip malformed event: %s", ex)
    with lock:
        try:
            c = db()
            with c.cursor() as cur:
                cur.executemany(SQL, rows)
            c.commit()
        except psycopg.Error as ex:                   # e.g. Postgres failover
            log.error("DB error, will retry batch: %s", ex)
            conn = None
            raise                                     # no checkpoint -> redelivery
    ctx.update_checkpoint(events[-1])
    log.info("partition %s: stored %d rows", ctx.partition_id, len(rows))


cred = DefaultAzureCredential()          # picks up the projected federated token
store = BlobCheckpointStore(os.environ["STORAGE_ACCOUNT_URL"], "checkpoints",
                            credential=cred)
client = EventHubConsumerClient(
    fully_qualified_namespace=os.environ["EVENTHUB_FQDN"],
    eventhub_name=os.environ["EVENTHUB_NAME"],
    consumer_group="ingestor", credential=cred, checkpoint_store=store)
log.info("ingestor started")
with client:
    client.receive_batch(on_event_batch=on_batch, max_batch_size=200,
                         max_wait_time=5, starting_position="-1")
