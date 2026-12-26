"""Load cleaned data into SQLite and run the queries in sql/analysis_queries.sql."""
import re
import sqlite3

import pandas as pd

from data_preprocessing import CLEAN_PATH, PROCESSED, ROOT

DB_PATH = PROCESSED / "churn.db"
SQL_PATH = ROOT / "sql" / "analysis_queries.sql"


def load_queries():
    parts = re.split(r"^-- name: (\w+)\s*$", SQL_PATH.read_text(), flags=re.M)
    return dict(zip(parts[1::2], (q.strip() for q in parts[2::2])))


def run():
    conn = sqlite3.connect(DB_PATH)
    try:
        pd.read_csv(CLEAN_PATH).to_sql("customers", conn, if_exists="replace", index=False)
        return {name: pd.read_sql_query(q, conn) for name, q in load_queries().items()}
    finally:
        conn.close()


def main():
    for name, result in run().items():
        print(f"\n== {name} ==\n{result.to_string(index=False)}")


if __name__ == "__main__":
    main()
