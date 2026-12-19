"""Run a throwaway local PostgreSQL (no Docker/root needed). Needs `pip install pixeltable-pgserver`.

    python scripts/dev_db.py   # prints a DATABASE_URL; leave running, Ctrl+C to stop
"""
import time

import pixeltable_pgserver as pgserver

db = pgserver.get_server("data/pgdata", cleanup_mode="stop")
uri = db.get_uri().replace("postgresql://", "postgresql+asyncpg://", 1)
print(f"DATABASE_URL={uri}", flush=True)
print("Leave this running. The app and Alembic find this database automatically; no .env change needed.", flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    db.cleanup()
