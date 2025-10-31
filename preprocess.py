# preprocess.py (rectified)
import pandas as pd
import re
from merchant_extractor import normalize_for_matching, extract_merchant

ABBREV = {
    "atm wdl": "atm withdrawal",
    "atmwdl": "atm withdrawal",
    "pos": "point of sale",
}

def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = s.strip()
    s = re.sub(r"[^a-z0-9 &\.\-]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    for k, v in ABBREV.items():
        if k in s:
            s = s.replace(k, v)
    return s

def add_vendor_norm(df: pd.DataFrame) -> pd.DataFrame:
    if "description" not in df.columns:
        df["description"] = df.get("description", "").astype(str)
    def compute(row):
        desc = str(row.get("vendor_norm") or row.get("description") or "")
        if not desc:
            return pd.Series({"vendor_norm": "", "vendor_confidence": 0.0})
        n = normalize_text(desc)
        key = normalize_for_matching(n)[:200] if n else ""
        conf = 0.6 if key else 0.0
        # if key looks date-like, try extract_merchant on raw_line
        if key and re.fullmatch(r"^\d{1,4}[-/ ]?\d{1,4}.*", key):
            raw = str(row.get("raw_line") or row.get("description") or "")
            try:
                m, c, info = extract_merchant(raw)
                if m:
                    key = normalize_for_matching(m)[:200]
                    conf = float(c or 0.0)
            except Exception:
                pass
        return pd.Series({"vendor_norm": key, "vendor_confidence": conf})
    res = df.apply(compute, axis=1)
    df["vendor_norm"] = res["vendor_norm"]
    df["vendor_confidence"] = res["vendor_confidence"]
    return df

def infer_type(df: pd.DataFrame) -> pd.DataFrame:
    if "amount_signed" in df.columns:
        df["type"] = df["amount_signed"].apply(lambda x: "credit" if pd.notna(x) and x > 0 else ("debit" if pd.notna(x) else None))
    elif "amount" in df.columns:
        df["type"] = df["amount"].apply(lambda x: "credit" if pd.notna(x) and x > 0 else ("debit" if pd.notna(x) else None))
    return df
