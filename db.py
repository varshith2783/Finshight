# db.py (rectified)
import sqlite3
import pandas as pd
import os

DB = "finsight.db"

def init_db():
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute(
        """CREATE TABLE IF NOT EXISTS TRANSACTIONS (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            amount REAL,
            description TEXT,
            vendor_norm TEXT,
            category TEXT,
            source TEXT
        )"""
    )
    con.commit()
    con.close()

def insert_transactions(df: pd.DataFrame):
    if df is None or df.empty:
        return
    cols = ["date", "amount", "description", "vendor_norm", "category"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    try:
        from sqlalchemy import create_engine
        engine = create_engine(f"sqlite:///{DB}")
        df[cols].to_sql("TRANSACTIONS", engine, if_exists="append", index=False)
        return
    except Exception:
        pass
    con = sqlite3.connect(DB)
    try:
        df[cols].to_sql("TRANSACTIONS", con, if_exists="append", index=False)
    finally:
        con.close()

def fetch_uncertain(limit=200):
    con = sqlite3.connect(DB)
    q = "SELECT * FROM TRANSACTIONS WHERE category IS NULL OR category='Uncategorized' LIMIT ?"
    df = pd.read_sql_query(q, con, params=(limit,))
    con.close()
    return df
