import sys
from pathlib import Path

import psycopg

from src.db import PG

if __name__ == "__main__":
    with psycopg.connect(**PG, autocommit=True) as conn:
        for f in sys.argv[1:]:
            conn.execute(Path(f).read_text())
            print("ran", f)