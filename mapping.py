# mapping.py
import json
import os
from typing import Optional, Tuple, Dict, List

try:
    from rapidfuzz import process, fuzz
except Exception:
    process = None
    fuzz = None

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except Exception:
    SentenceTransformer = None
    np = None

try:
    import joblib
except Exception:
    joblib = None

CONFIG_DIR = "config"
MODELS_DIR = "models"

MERCHANT_DICT = {}
CATEGORIES = {}
try:
    with open(os.path.join(CONFIG_DIR, "merchant_dict.json"), "r", encoding="utf-8") as f:
        MERCHANT_DICT = json.load(f)
except Exception:
    MERCHANT_DICT = {}

try:
    with open(os.path.join(CONFIG_DIR, "categories.json"), "r", encoding="utf-8") as f:
        CATEGORIES = json.load(f)
except Exception:
    CATEGORIES = {}

EMB_MODEL = None
EMB_INDEX = None
EMB_SENTENCES = None

def _normalize_key(s: str) -> str:
    if not s:
        return ""
    return str(s).strip().upper()

def tier1_lookup(vendor: str) -> Tuple[Optional[str], float]:
    v = _normalize_key(vendor)
    if not v:
        return None, 0.0
    if v in MERCHANT_DICT:
        return MERCHANT_DICT[v], 0.99
    choices = list(MERCHANT_DICT.keys())
    if choices and process is not None:
        try:
            match = process.extractOne(v, choices, scorer=fuzz.WRatio)
            if match:
                mkey, score, _ = match
                if score > 85:
                    return MERCHANT_DICT[mkey], score / 100.0
        except Exception:
            pass
    for key, val in MERCHANT_DICT.items():
        if key in v:
            return val, 0.85
    return None, 0.0

def init_embeddings():
    global EMB_MODEL, EMB_INDEX, EMB_SENTENCES
    if SentenceTransformer is None or np is None:
        return
    if EMB_MODEL is not None and EMB_INDEX is not None:
        return
    try:
        EMB_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        EMB_MODEL = None
        return

    EMB_SENTENCES = []
    mapping = []
    for cat, kws in CATEGORIES.items():
        if isinstance(kws, (list, tuple)):
            for kw in kws:
                EMB_SENTENCES.append(str(kw))
                mapping.append(cat)
        else:
            EMB_SENTENCES.append(str(kws))
            mapping.append(cat)

    if not EMB_SENTENCES:
        return
    try:
        embs = EMB_MODEL.encode(EMB_SENTENCES, convert_to_numpy=True)
    except Exception:
        return
    try:
        import faiss
        faiss.normalize_L2(embs)
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        EMB_INDEX = (index, mapping)
    except Exception:
        EMB_INDEX = None

def tier2_lookup(vendor: str) -> Tuple[Optional[str], float]:
    if SentenceTransformer is None:
        return None, 0.0
    if EMB_MODEL is None or EMB_INDEX is None:
        init_embeddings()
    if EMB_MODEL is None or EMB_INDEX is None:
        return None, 0.0
    try:
        q = EMB_MODEL.encode([vendor], convert_to_numpy=True)
        import faiss
        index, mapping = EMB_INDEX
        faiss.normalize_L2(q)
        D, I = index.search(q, k=3)
        if D.shape[0] and D[0].max() > 0.45:
            best_idx = int(I[0][D[0].argmax()])
            return mapping[best_idx], float(D[0].max())
    except Exception:
        return None, 0.0
    return None, 0.0

CLASSIFIER = None
VECTORIZER = None
if joblib is not None:
    try:
        CLASSIFIER = joblib.load(os.path.join(MODELS_DIR, "classifier.joblib"))
        VECTORIZER = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    except Exception:
        CLASSIFIER = None
        VECTORIZER = None

def tier3_predict(vendor: str) -> Tuple[Optional[str], float, str]:
    if CLASSIFIER is None or VECTORIZER is None:
        return None, 0.0, "none"
    try:
        X = VECTORIZER.transform([vendor])
        if hasattr(CLASSIFIER, "predict_proba"):
            proba = CLASSIFIER.predict_proba(X)[0]
            idx = int(proba.argmax())
            label = CLASSIFIER.classes_[idx]
            return label, float(proba[idx]), "model"
        else:
            label = CLASSIFIER.predict(X)[0]
            return label, 1.0, "model"
    except Exception:
        return None, 0.0, "error"

# Fallback keyword-driven category map (used when config/categories.json is missing or low confidence)
KEYWORD_CATEGORIES: Dict[str, List[str]] = {
    "FOOD": ["restaurant", "cafe", "swiggy", "zomato", "dominos", "food", "biryani", "canteen", "dine", "catering"],
    "GROCERY": ["bigbasket", "grocery", "store", "mart", "supermarket", "grocerydelivery", "fresh"],
    "TRAVEL": ["flight", "air", "indigo", "goair", "spicejet", "uber", "ola", "taxi", "train", "rail", "bus", "travel", "booking", "rsrv"],
    "RECHARGE_BILLS": ["recharge", "electricity", "bill", "paytm", "phonepe", "mobile", "airtel", "jio", "vodafone"],
    "EDUCATION": ["school", "college", "university", "course", "tuition", "udemy", "coursera", "education"],
    "HEALTH": ["hospital", "clinic", "pharmacy", "dr", "med", "medicine", "practo"],
    "ENTERTAINMENT": ["movie", "netflix", "prime", "hotstar", "cinema", "theatre", "music"],
    "TRANSFER": ["transfer", "upi", "neft", "imps", "rtgs", "transfer to", "transfer from"],
    "HOME": ["rent", "landlord", "maintenance", "apartment", "flat", "broker"],
    "OTHERS": []
}

def keyword_lookup(text: str) -> Tuple[Optional[str], float]:
    if not text or not isinstance(text, str):
        return None, 0.0
    t = text.lower()
    best = None
    best_score = 0.0
    for cat, kws in KEYWORD_CATEGORIES.items():
        if not kws:
            continue
        count = 0
        for kw in kws:
            if kw in t:
                count += 1
        if count > 0:
            # score = count / number_of_keywords * 0.6 (cap)
            score = min(0.85, 0.6 * (count / len(kws)) + 0.1 * min(3, count))
            if score > best_score:
                best_score = score
                best = cat
    if best:
        return best, float(best_score)
    # fallback: try to see if any category names themselves appear
    for cat in (CATEGORIES.keys() if isinstance(CATEGORIES, dict) else []):
        if str(cat).lower() in t:
            return cat, 0.5
    return None, 0.0

def _merge_scores(primary_cat, primary_score, primary_method, fallback_cat, fallback_score):
    if primary_cat:
        return primary_cat, primary_score, primary_method
    if fallback_cat:
        return fallback_cat, fallback_score, "keyword"
    return None, 0.0, "none"

def categorize_row(vendor_or_text: str, description: Optional[str] = None) -> Tuple[Optional[str], float, str]:
    v = str(vendor_or_text or "")
    d = str(description or "")
    # try tier1 on vendor
    cat1, s1 = tier1_lookup(v)
    if cat1 and s1 >= 0.6:
        return cat1, s1, "tier1"
    # tier2
    cat2, s2 = tier2_lookup(v)
    if cat2 and s2 >= 0.5:
        return cat2, s2, "tier2"
    # tier3 (model)
    cat3, s3, method3 = tier3_predict(v)
    if cat3 and s3 >= 0.5:
        return cat3, s3, method3
    # keyword on vendor
    kcat_v, kscore_v = keyword_lookup(v) if v else (None, 0.0)
    if kcat_v and kscore_v >= 0.45:
        return kcat_v, kscore_v, "keyword_vendor"
    # keyword on description
    kcat_d, kscore_d = keyword_lookup(d) if d else (None, 0.0)
    if kcat_d and kscore_d >= 0.3:
        return kcat_d, kscore_d, "keyword_description"
    # last attempt: combine vendor+description text
    combined = (v + " " + d).strip()
    kcat_all, kscore_all = keyword_lookup(combined)
    if kcat_all and kscore_all > 0.0:
        return kcat_all, kscore_all, "keyword_combined"
    return None, 0.0, "none"

def categorize_dataframe(df, vendor_col: str = "vendor_norm", desc_col: str = "description"):
    if df is None or df.empty:
        return df
    df = df.copy()
    if vendor_col not in df.columns:
        df[vendor_col] = ""
    if desc_col not in df.columns:
        df[desc_col] = ""
    cats = []
    scores = []
    methods = []
    for _, r in df.iterrows():
        v = str(r.get(vendor_col) or "")
        d = str(r.get(desc_col) or "")
        cat, score, method = categorize_row(v, d)
        # fallback to UPPERCASE or friendly label if needed
        if isinstance(cat, str):
            cat_label = cat
        else:
            cat_label = None
        cats.append(cat_label)
        scores.append(float(score or 0.0))
        methods.append(method or "none")
    df["category"] = cats
    df["category_score"] = scores
    df["category_method"] = methods
    return df
