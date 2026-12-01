import os

from sqlalchemy import create_engine

PG = dict(
    host=os.getenv("PGHOST", "localhost"),
    port=int(os.getenv("PGPORT", "5433")),
    dbname="churn",
    user="churn",
    password="churn",
)
URL = f"postgresql+psycopg://{PG['user']}:{PG['password']}@{PG['host']}:{PG['port']}/{PG['dbname']}"


def get_engine():
    return create_engine(URL, connect_args={"connect_timeout": 5})