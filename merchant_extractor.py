# merchant_extractor.py (rectified)
import re
import json
from typing import Optional, Tuple, List, Dict

try:
    import tldextract
except Exception:
    tldextract = None

try:
    from rapidfuzz import fuzz, process
except Exception:
    fuzz = None
    process = None

try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = None
except Exception:
    nlp = None

NOISE_KEYWORDS = {
    "ref", "txn", "trn", "utr", "ifsc", "ae", "mr", "mrs", "credited", "debited",
    "cr", "dr", "pos", "atm", "upi", "neft", "imps", "rtgs", "bank", "online",
    "purchase", "payment", "pmt", "ipay", "paid", "autopay", "cess", "gst", "bill",
    "paidfrom", "paidto"
}
COMMON_MERCHANT_KEYWORDS = {
    "AMAZON", "PAYTM", "FLIPKART", "SWIGGY", "ZOMATO", "GOOGLE", "APPLE", "PHONEPE",
    "MRP", "BIGBASKET", "AJIO", "WALMART"
}
SEPARATORS = r"[,\|\-\:\;/\(\)]"

_AMT_RE = re.compile(r"([+\-]?\d{1,3}(?:[,\d]{3})*(?:\.\d{1,2})?)")

def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\x00-\x7F]+", " ", s)
    return s

def normalize_for_matching(s: str) -> str:
    s = normalize_text(s).upper()
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def extract_domain_candidate(text: str) -> Optional[str]:
    if not text:
        return None
    if tldextract:
        for token in re.split(r"\s+", text):
            if "." in token:
                try:
                    ext = tldextract.extract(token)
                    if ext.domain and ext.suffix:
                        return f"{ext.domain}.{ext.suffix}".upper()
                except Exception:
                    pass
    m = re.search(r"([A-Za-z0-9\-_]+\.(?:com|in|net|org|co|io|shop|store|biz|ru|uk))", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None

def remove_noise_tokens(tokens: List[str]) -> List[str]:
    out = []
    for t in tokens:
        tok = t.strip()
        if not tok:
            continue
        if re.fullmatch(r"[\d\W_]+", tok):
            continue
        up = tok.upper()
        if up.lower() in NOISE_KEYWORDS and up not in COMMON_MERCHANT_KEYWORDS:
            continue
        if len(tok) <= 2 and not any(ch.isalpha() for ch in tok):
            continue
        out.append(tok)
    return out

def spaCy_orgs(text: str) -> List[str]:
    if not nlp:
        return []
    out = []
    try:
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ in ("ORG", "PRODUCT", "PERSON"):
                out.append(ent.text.strip())
    except Exception:
        return []
    return out

def fuzzy_match_known(best_token: str, known_list: Optional[List[str]] = None) -> Tuple[Optional[str], int]:
    if not best_token or not known_list:
        return None, 0
    if process is None:
        bt = best_token.upper()
        for k in known_list:
            if k.upper() in bt or bt in k.upper():
                return k, 90
        return None, 0
    choices = [k.upper() for k in known_list]
    try:
        match = process.extractOne(best_token.upper(), choices)
        if match:
            return match[0], int(match[1])
    except Exception:
        pass
    return None, 0

def extract_merchant(description: str, known_merchants: Optional[List[str]] = None
                     ) -> Tuple[Optional[str], float, Dict]:
    info: Dict = {"original": description}
    if not description or not isinstance(description, str):
        return None, 0.0, info
    text = normalize_text(description)
    info["normalized"] = text

    domain = extract_domain_candidate(text)
    info["domain_candidate"] = domain
    if domain:
        merchant = domain.split(".")[0]
        info["method"] = "domain"
        return merchant.upper(), 0.96, info

    orgs = spaCy_orgs(text)
    info["spacy_orgs"] = orgs
    if orgs:
        choice = sorted(orgs, key=lambda x: (-len(x), x))[0]
        info["method"] = "spacy"
        return normalize_for_matching(choice), 0.82, info

    tokens = re.split(SEPARATORS + r"|\s+", text)
    tokens = [t.strip() for t in tokens if t and t.strip()]
    info["tokens"] = tokens
    tokens = remove_noise_tokens(tokens)
    info["tokens_clean"] = tokens

    for t in tokens:
        if t.upper() in COMMON_MERCHANT_KEYWORDS:
            info["method"] = "keyword_exact"
            return t.upper(), 0.93, info

    best = None
    best_score = -999.0
    for t in tokens:
        s = t.strip()
        if not s:
            continue
        if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", s, flags=re.IGNORECASE):
            continue
        alpha = len(re.findall(r"[A-Za-z]", s))
        digits = len(re.findall(r"\d", s))
        score = alpha * 1.2 + min(3, len(s)/5.0)
        if digits > 0:
            score -= digits * 0.2
        if re.search(r"\.(com|in|net|org|co|io|shop|store|biz)", s, flags=re.IGNORECASE):
            score += 6
        if s.upper() in NOISE_KEYWORDS:
            score -= 4
        if score > best_score:
            best_score = score
            best = s

    info["heuristic_best_token"] = best
    if best and best_score > 0.5:
        if known_merchants:
            match, score = fuzzy_match_known(best, known_merchants)
            info["fuzzy_match"] = {"match": match, "score": score}
            if match and score >= 85:
                info["method"] = "fuzzy_known_high"
                return match, 0.90, info
            if match and score >= 65:
                info["method"] = "fuzzy_known_med"
                return match, 0.72, info
        info["method"] = "heuristic"
        return normalize_for_matching(best), min(0.85, 0.35 + min(0.5, best_score/6.0)), info

    tail = re.findall(r"([A-Za-z][A-Za-z0-9 &\.\-]{2,50})$", text)
    if tail:
        cand = tail[-1].strip()
        info["method"] = "tail_phrase"
        return normalize_for_matching(cand), 0.45, info

    info["method"] = "none"
    return None, 0.0, info

def merchant_debug_to_json(debug: dict) -> str:
    try:
        return json.dumps(debug, default=str, ensure_ascii=False)
    except Exception:
        return str(debug)
