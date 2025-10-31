# utils.py (rectified)
import pandas as pd
import json
import os

def load_categories():
    with open("config/categories.json", encoding="utf-8") as f:
        return json.load(f)

def save_df_csv(df, path):
    df.to_csv(path, index=False)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
