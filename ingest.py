# ingest.py (updated for Details column & pdfplumber cell normalization)
import io
import os
import re
from typing import Optional, Union, List, Tuple, Dict

import pandas as pd
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytesseract

try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    from pdf2image import convert_from_bytes, convert_from_path
except Exception:
    convert_from_bytes = None
    convert_from_path = None

try:
    from merchant_extractor import extract_merchant, merchant_debug_to_json, normalize_for_matching
except Exception:
    extract_merchant = None
    merchant_debug_to_json = None
    normalize_for_matching = None

try:
    import mapping
    KNOWN_MERCHANTS = list(mapping.MERCHANT_DICT.keys()) if hasattr(mapping, "MERCHANT_DICT") else None
except Exception:
    KNOWN_MERCHANTS = None

POPPLER_PATH = r"C:\Users\varsh\tools\poppler\Library\bin"
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# helpers
def _to_bytes(file_or_bytes: Union[io.BytesIO, bytes, bytearray, str, object]) -> Optional[bytes]:
    if hasattr(file_or_bytes, "read"):
        try:
            return file_or_bytes.read()
        except Exception:
            return None
    if isinstance(file_or_bytes, (bytes, bytearray)):
        return bytes(file_or_bytes)
    if isinstance(file_or_bytes, str):
        try:
            with open(file_or_bytes, "rb") as f:
                return f.read()
        except Exception:
            return None
    return None

def read_csv(file_or_bytes) -> pd.DataFrame:
    b = _to_bytes(file_or_bytes)
    if b is None:
        raise ValueError("Could not read CSV bytes")
    try:
        return pd.read_csv(io.BytesIO(b))
    except Exception:
        return pd.read_csv(io.BytesIO(b), encoding="latin1")

def read_excel(file_or_bytes) -> pd.DataFrame:
    b = _to_bytes(file_or_bytes)
    if b is None:
        raise ValueError("Could not read Excel bytes")
    return pd.read_excel(io.BytesIO(b))


# pdfplumber extraction: we normalize cells (join lists / strip spaces)
def _normalize_pdfplumber_table(table):
    rows = []
    for r in table:
        norm = []
        for c in r:
            if c is None:
                norm.append("")
            elif isinstance(c, (list, tuple)):
                # join multiple pieces present in a cell
                norm.append(" ".join([str(x).strip() for x in c if x and str(x).strip()]))
            else:
                norm.append(str(c).strip())
        rows.append(norm)
    return rows

def extract_tables_from_pdf(file_or_bytes) -> pd.DataFrame:
    b = _to_bytes(file_or_bytes)
    if b is None or pdfplumber is None:
        return pd.DataFrame()
    try:
        with pdfplumber.open(io.BytesIO(b)) as pdf:
            tables: List[pd.DataFrame] = []
            for page in pdf.pages:
                raw_tables = page.extract_tables()
                if raw_tables:
                    for t in raw_tables:
                        try:
                            norm = _normalize_pdfplumber_table(t)
                            header = norm[0] if len(norm) > 0 else []
                            data = norm[1:] if len(norm) > 1 else []
                            # choose header length that matches data
                            if header and all(len(row) == len(header) for row in data):
                                df = pd.DataFrame(data, columns=header)
                            else:
                                df = pd.DataFrame(norm)
                        except Exception:
                            df = pd.DataFrame(t)
                        # ensure strings and strip whitespace
                        for c in df.columns:
                            df[c] = df[c].astype(str).str.replace("\n", " ").str.strip()
                        tables.append(df)
            if tables:
                return pd.concat(tables, ignore_index=True)
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame()

def extract_text_from_pdf_pdfplumber(file_or_bytes) -> str:
    b = _to_bytes(file_or_bytes)
    if b is None or pdfplumber is None:
        return ""
    texts = []
    try:
        with pdfplumber.open(io.BytesIO(b)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
    except Exception:
        return ""
    return "\n\n".join(texts).strip()


# OCR helpers (unchanged)
def preprocess_image_for_ocr(image: Image.Image, upscale_min: int = 1400) -> Image.Image:
    img = image.convert("L")
    w, h = img.size
    max_dim = max(w, h)
    if max_dim < upscale_min:
        scale = int(np.ceil(upscale_min / max_dim))
        img = img.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(1.6)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    arr = np.array(img).astype(np.uint8)
    mean = arr.mean()
    offset = 10
    thresh = int(max(0, min(255, mean - offset)))
    bin_arr = (arr < thresh).astype(np.uint8) * 255
    bin_img = Image.fromarray(bin_arr).convert("L")
    bin_img = ImageOps.autocontrast(bin_img)
    return bin_img

def detect_rotation(image: Image.Image) -> int:
    try:
        osd = pytesseract.image_to_osd(image)
        m = re.search(r"Rotate: (\d+)", osd)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0

_AMOUNT_RE = re.compile(r"(\(?[+\-]?\s*[₹Rs\.]?\s*\d{1,3}(?:[,\s]\d{3})*(?:\.\d{1,2})\)?|\(?[+\-]?\s*[₹Rs\.]?\s*\d+(?:\.\d{1,2})\)?)")
_DATE_RE = re.compile(
    r"(\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b|\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}\b)",
    flags=re.IGNORECASE
)

def ocr_image_with_modes(img: Image.Image, modes: List[str] = None) -> Tuple[str, int]:
    if modes is None:
        modes = ["--oem 3 --psm 6", "--oem 3 --psm 4", "--oem 3 --psm 3"]
    best_text = ""
    best_score = -1
    for cfg in modes:
        try:
            txt = pytesseract.image_to_string(img, config=cfg)
        except Exception:
            txt = ""
        score = len(_AMOUNT_RE.findall(txt)) + len(_DATE_RE.findall(txt)) * 2
        if score > best_score:
            best_score = score
            best_text = txt
    return best_text, best_score

def ocr_pdf_or_image(file_or_bytes) -> str:
    b = _to_bytes(file_or_bytes)
    if b is None:
        return ""
    try:
        text_pdf = extract_text_from_pdf_pdfplumber(b)
        if text_pdf and len(text_pdf.strip()) > 80:
            return text_pdf
    except Exception:
        pass

    if convert_from_bytes is not None:
        try:
            images = convert_from_bytes(b, poppler_path=POPPLER_PATH)
            page_texts = []
            for img in images:
                angle = detect_rotation(img)
                if angle and angle % 360 != 0:
                    img = img.rotate(360 - angle, expand=True)
                proc = preprocess_image_for_ocr(img)
                text, score = ocr_image_with_modes(proc)
                if score < 2:
                    mild = img.convert("L")
                    text2, score2 = ocr_image_with_modes(mild)
                    if score2 > score:
                        text, score = text2, score2
                page_texts.append(text.strip())
            combined = "\n\n".join([p for p in page_texts if p])
            if combined.strip():
                return combined
        except Exception:
            pass

    try:
        image = Image.open(io.BytesIO(b))
        angle = detect_rotation(image)
        if angle and angle % 360 != 0:
            image = image.rotate(360 - angle, expand=True)
        proc = preprocess_image_for_ocr(image)
        text, _ = ocr_image_with_modes(proc)
        return text.strip()
    except Exception:
        return ""


# cleaning & parsing helpers (kept largely same, but final pass uses merchant_extractor aggressively)
def clean_ocr_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = raw_text
    corrections = {
        "IBy": "By", " Sey": " Sep", "|": " ", "O0": "00", " ,": ",",
        "₹": "", "Rs.": "", "0O": "00", "\u2013": "-", "\u2014": "-"
    }
    for k, v in corrections.items():
        text = text.replace(k, v)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = "".join(ch for ch in text if (31 < ord(ch) < 127) or ch == "\n")
    return text.strip()


# ---- parsing and extraction (kept core logic) ----
_CRDR_RE = re.compile(r"\b(CR|DR|cr|dr|credit(ed)?|debit(ed)?)\b", flags=re.IGNORECASE)
_BALANCE_RE = re.compile(r"\b(balance|bal|closing balance|avail|available)\b", flags=re.IGNORECASE)

def _clean_amount_token(tok: str) -> Optional[float]:
    if tok is None:
        return None
    s = str(tok)
    negative = False
    if "(" in s and ")" in s:
        negative = True
    s = re.sub(r"[₹Rs\.\s,]", "", s, flags=re.IGNORECASE)
    s = s.replace("\xa0", "")
    s = s.replace(")", "").replace("(", "")
    s = s.replace("+", "")
    if s.strip() == "":
        return None
    try:
        val = float(s)
    except Exception:
        try:
            val = float(s.replace(",", "."))
        except Exception:
            return None
    return -val if negative else val

def _choose_amount_match(amount_matches: List[re.Match], line: str) -> Optional[re.Match]:
    if not amount_matches:
        return None
    chosen = amount_matches[-1]
    rest = line[chosen.end():].lower()
    if _BALANCE_RE.search(rest) and len(amount_matches) >= 2:
        chosen = amount_matches[-2]
    tok = chosen.group(0)
    digits = re.sub(r"\D", "", tok)
    if len(digits) >= 10 and len(amount_matches) >= 2:
        chosen = amount_matches[-2]
    return chosen

def _find_cr_dr_marker_around(idx_start: int, idx_end: int, line: str) -> Optional[str]:
    window = 25
    a = max(0, idx_start - window)
    b = min(len(line), idx_end + window)
    snippet = line[a:b]
    m = _CRDR_RE.search(snippet)
    if m:
        tok = m.group(0).lower()
        if "cr" in tok or "credit" in tok:
            return "CR"
        if "dr" in tok or "debit" in tok:
            return "DR"
    return None

def _is_date_like(s: str) -> bool:
    if not s or not isinstance(s, str):
        return False
    s = s.strip()
    if not s:
        return False
    if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|may|june|july|august|september|october|november|december)\b", s, flags=re.IGNORECASE):
        return True
    if re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", s):
        return True
    if re.match(r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}$", s):
        return True
    digits = len(re.sub(r"\D", "", s))
    if digits >= 4 and len(s) <= digits + 3:
        return True
    return False

# reuse the merchant extraction helpers from previous file (no changes)
def _normalize_merchant_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"\b(utr|ref|txn|trx|a/c|acct|account|id|mcc|ifsc)\b[:\s\d\-]*", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[_\(\)\[\]\{\}\|:;\"\'\*#@]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.lower()
    s = re.sub(r"^(debited|credited|payment to|payment from|pymt to|pymt from|paid to|received from)\s+", "", s)
    s = re.sub(r"(\s+\d{4,})$", "", s)
    s = s.strip(" -,:;")
    if not s or _is_date_like(s):
        return ""
    return s

def _extract_candidate_fragments(text: str) -> List[str]:
    if not text or not isinstance(text, str):
        return []
    frags = [p.strip() for p in re.split(r"[\/\-\|,]{1,}|\s{2,}|\s\|\s|(?:\s+by\s+)|(?:\s+to\s+)|(?:\s+via\s+)|[:;]", text) if p and p.strip()]
    more = []
    for f in frags:
        parts = [p.strip() for p in re.split(r"\s-\s|\s:\s", f) if p and p.strip()]
        more.extend(parts)
    frags = [f for f in (frags + more) if f]
    return frags

def _score_candidate_fragment(s: str) -> float:
    if not s or not isinstance(s, str):
        return 0.0
    s = s.strip()
    if not s:
        return 0.0
    if re.fullmatch(r"[\d\-\s\./:]+", s):
        return 0.0
    if _is_date_like(s):
        return 0.0
    score = 0.0
    alpha_count = len(re.findall(r"[A-Za-z]", s))
    score += alpha_count * 1.2
    words = s.split()
    score += min(5, len(words)) * 0.6
    if re.search(r"[A-Za-z0-9\-\_]+\.(com|in|net|org|co|io|ru|uk|shop|store)\b", s, flags=re.IGNORECASE):
        score += 5.0
    if len(s) < 3:
        score *= 0.2
    nums = len(re.findall(r"\d", s))
    if alpha_count == 0 and nums > 0:
        score *= 0.1
    if len(s) > 120:
        score *= 0.6
    return float(score)

def _best_merchant_candidate(before_text: str, after_text: str, full_line: str, known_merchants: list = None) -> Tuple[str, float, dict]:
    debug = {"before": before_text, "after": after_text, "full": full_line}
    text_candidate = (before_text + " " + after_text).strip()
    if extract_merchant:
        try:
            merchant, conf, info = extract_merchant(text_candidate or full_line, known_merchants)
            debug.update(info or {})
            return (merchant or _normalize_merchant_text(text_candidate), float(conf or 0.0), debug)
        except Exception:
            pass

    candidates = []
    candidates += _extract_candidate_fragments(before_text)
    candidates += _extract_candidate_fragments(after_text)
    candidates += _extract_candidate_fragments(re.sub(_AMOUNT_RE, " ", full_line))
    scored = []
    for c in candidates:
        n = _normalize_merchant_text(c)
        if not n:
            continue
        sc = _score_candidate_fragment(n)
        if sc > 0:
            scored.append((n, sc))
    if scored:
        scored.sort(key=lambda x: x[1], reverse=True)
        debug["heuristic_scored"] = scored[:5]
        return (scored[0][0], float(min(0.85, 0.3 + scored[0][1] / 12.0)), debug)
    all_frags = _extract_candidate_fragments(full_line)
    best = ""
    for f in all_frags:
        if _is_date_like(f):
            continue
        if len(re.sub(r"[^A-Za-z]", "", f)) >= 2 and len(f) > len(best):
            best = f
    if best:
        return (_normalize_merchant_text(best), 0.4, debug)
    return ("", 0.0, debug)


def extract_transactions_from_text(cleaned_text: str, known_merchants: list = None) -> pd.DataFrame:
    if not cleaned_text:
        return pd.DataFrame()
    lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
    rows = []

    # column-like attempt
    split_rows = []
    for ln in lines:
        parts = re.split(r"\s{2,}|\t+|\s\|\s", ln)
        parts = [p.strip() for p in parts if p.strip()]
        split_rows.append(parts)

    counts = {}
    for cols in split_rows:
        counts[len(cols)] = counts.get(len(cols), 0) + 1
    common_cols = max(counts.items(), key=lambda x: x[1])[0] if counts else 0

    if common_cols >= 3:
        candidate_rows = [r for r in split_rows if len(r) == common_cols]
        col_scores = []
        for i in range(common_cols):
            score = 0
            for r in candidate_rows[: min(200, len(candidate_rows))]:
                tok = r[i]
                if _DATE_RE.search(tok):
                    score += 3
                if _AMOUNT_RE.search(tok):
                    score += 2
                if re.search(r"\b(cr|dr|credit|debit)\b", tok, flags=re.IGNORECASE):
                    score += 2
            col_scores.append((i, score))
        amount_col_idx = max(col_scores, key=lambda x: x[1])[0]
        date_col_idx = max([(i, sum(1 for r in candidate_rows[: min(200, len(candidate_rows))] if _DATE_RE.search(r[i]))) for i in range(common_cols)], key=lambda x: x[1])[0]
        for cols in split_rows:
            if len(cols) == common_cols:
                date_token = cols[date_col_idx] if date_col_idx < len(cols) else None
                amount_token = cols[amount_col_idx] if amount_col_idx < len(cols) else None
                desc_tokens = [c for idx, c in enumerate(cols) if idx not in (date_col_idx, amount_col_idx)]
                desc = " ".join(desc_tokens).strip()
                raw_amt = amount_token
                amt_val = None
                try:
                    amt_val = float(str(raw_amt).replace(",", "").replace("₹", "").replace("Rs.", "").strip())
                except Exception:
                    try:
                        amt_val = float(re.sub(r"[^\d\.]", "", str(raw_amt) or ""))
                    except Exception:
                        amt_val = None
                before = ""
                after = ""
                if amount_token and amount_token in desc:
                    parts = desc.split(amount_token, 1)
                    before, after = parts[0], parts[1]
                else:
                    before = desc
                    after = ""
                merchant_key, conf, debug = _best_merchant_candidate(before, after, " ".join(cols), known_merchants or KNOWN_MERCHANTS)
                if normalize_for_matching and merchant_key:
                    try:
                        merchant_key = normalize_for_matching(merchant_key)[:200]
                    except Exception:
                        pass
                rows.append({
                    "date": date_token,
                    "date_parsed": pd.to_datetime(date_token, errors="coerce"),
                    "merchant": merchant_key,
                    "vendor_norm": merchant_key,
                    "description": desc,
                    "amount": amt_val,
                    "amount_signed": amt_val,
                    "amount_raw": raw_amt,
                    "crdr": None,
                    "merchant_confidence": float(conf or 0.0),
                    "merchant_debug": merchant_debug_to_json(debug) if merchant_debug_to_json else str(debug),
                    "raw_line": " || ".join(cols),
                })
        df = pd.DataFrame(rows)
    else:
        for line in lines:
            if len(line) < 6:
                continue
            date_match = _DATE_RE.search(line)
            amounts = list(_AMOUNT_RE.finditer(line))
            if not amounts:
                continue
            chosen = _choose_amount_match(amounts, line)
            if not chosen:
                continue
            amount_raw = chosen.group(0)
            amount_val = None
            try:
                amount_val = _clean_amount_token(amount_raw)
            except Exception:
                amount_val = None
            crdr = _find_cr_dr_marker_around(chosen.start(), chosen.end(), line)
            before = line[: chosen.start()]
            after = line[chosen.end():]
            desc_candidate = (before + " " + after).strip()
            desc_candidate = re.sub(r'^\s*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})\s*', '', desc_candidate)
            desc_candidate = re.sub(_AMOUNT_RE, " ", desc_candidate)
            desc_candidate = re.sub(r"(closing balance|available balance|balance|bal)\b.*", "", desc_candidate, flags=re.IGNORECASE)
            desc_candidate = re.sub(r"\s{2,}", " ", desc_candidate).strip()
            merchant_key, conf, debug = _best_merchant_candidate(before, after, line, known_merchants or KNOWN_MERCHANTS)
            if normalize_for_matching and merchant_key:
                try:
                    merchant_key = normalize_for_matching(merchant_key)[:200]
                except Exception:
                    pass
            date_str = date_match.group(0) if date_match else None
            date_parsed = pd.to_datetime(date_str, errors="coerce") if date_str else None
            signed = None
            if amount_val is not None:
                if crdr == "CR":
                    signed = amount_val
                elif crdr == "DR":
                    signed = -amount_val
                else:
                    if re.search(r"\b(debit|debited|withdrawn|paid|purchased|spent)\b", line, flags=re.IGNORECASE):
                        signed = -abs(amount_val)
                    elif re.search(r"\b(credit|credited|deposit|received|refund)\b", line, flags=re.IGNORECASE):
                        signed = abs(amount_val)
                    else:
                        signed = amount_val
            rows.append({
                "date": date_str,
                "date_parsed": date_parsed,
                "merchant": merchant_key,
                "vendor_norm": merchant_key,
                "description": desc_candidate,
                "amount": amount_val,
                "amount_signed": signed,
                "amount_raw": amount_raw,
                "crdr": crdr,
                "merchant_confidence": float(conf or 0.0),
                "merchant_debug": merchant_debug_to_json(debug) if merchant_debug_to_json else str(debug),
                "raw_line": line,
            })
        df = pd.DataFrame(rows)

    if df.empty:
        return df

    for c in ["date", "date_parsed", "merchant", "vendor_norm", "description", "amount", "amount_signed", "amount_raw", "crdr", "merchant_confidence", "merchant_debug", "raw_line"]:
        if c not in df.columns:
            df[c] = None

    df["date_parsed"] = pd.to_datetime(df["date_parsed"], errors="coerce", dayfirst=False)

    # Final cleaning pass:
    for idx, r in df.iterrows():
        desc = str(r.get("description") or "")
        desc = re.sub(_DATE_RE, " ", desc)
        desc = re.sub(_AMOUNT_RE, " ", desc)
        desc = re.sub(r"\s{2,}", " ", desc).strip()
        if not desc or _is_date_like(desc) or len(re.sub(r"[^\w]", "", desc)) < 3:
            source_text = str(r.get("raw_line") or "")
            if extract_merchant:
                try:
                    m, conf, info = extract_merchant(source_text, KNOWN_MERCHANTS)
                    if m:
                        df.at[idx, "merchant"] = m
                        df.at[idx, "vendor_norm"] = (normalize_for_matching(m)[:200] if normalize_for_matching else m)
                        df.at[idx, "merchant_confidence"] = float(conf or 0.0)
                        df.at[idx, "merchant_debug"] = merchant_debug_to_json(info) if merchant_debug_to_json else str(info)
                        if not desc:
                            df.at[idx, "description"] = source_text
                        else:
                            df.at[idx, "description"] = desc
                        continue
                except Exception:
                    pass
            try:
                amt_matches = list(_AMOUNT_RE.finditer(str(r.get("raw_line") or "")))
                before = ""
                after = ""
                if amt_matches:
                    ch = amt_matches[-1]
                    raw = str(r.get("raw_line") or "")
                    before = raw[: ch.start()]
                    after = raw[ch.end():]
                candidate, conf2, dbg2 = _best_merchant_candidate(before, after, str(r.get("raw_line") or ""), KNOWN_MERCHANTS)
                if candidate:
                    df.at[idx, "merchant"] = candidate
                    df.at[idx, "vendor_norm"] = (normalize_for_matching(candidate)[:200] if normalize_for_matching else candidate)
                    df.at[idx, "merchant_confidence"] = float(conf2 or 0.0)
                    df.at[idx, "merchant_debug"] = merchant_debug_to_json(dbg2) if merchant_debug_to_json else str(dbg2)
                    if not desc:
                        df.at[idx, "description"] = str(r.get("raw_line") or "")
                    else:
                        df.at[idx, "description"] = desc
                    continue
            except Exception:
                pass
        df.at[idx, "description"] = desc

    df["vendor_norm"] = df.apply(lambda r: r["vendor_norm"] if r.get("vendor_norm") else (normalize_for_matching(r.get("merchant") or r.get("description") or "")[:200] if normalize_for_matching else (r.get("merchant") or r.get("description") or "")), axis=1)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["amount_signed"] = pd.to_numeric(df["amount_signed"], errors="coerce")
    if df["date_parsed"].notna().any():
        df["date_parsed"] = df["date_parsed"].ffill().bfill()
    return df[["date", "date_parsed", "merchant", "vendor_norm", "description", "amount", "amount_signed", "amount_raw", "crdr", "merchant_confidence", "merchant_debug", "raw_line"]]


# unify_dataframe: improved detection for "Details" and variants
def unify_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    date_col = None
    amount_col = None
    desc_col = None
    debit_col = None
    credit_col = None
    balance_col = None

    desc_keywords = ("desc", "description", "narration", "merchant", "particulars", "details", "detail", "remarks", "transaction", "txn")

    for c in df.columns:
        if any(k in c for k in ("date", "txn", "posted", "value", "trans")) and date_col is None:
            date_col = c
        if any(k in c for k in ("amount", "amt")) and amount_col is None:
            amount_col = c
        if any(k in c for k in ("debit", "dr", "withdrawal")) and debit_col is None:
            debit_col = c
        if any(k in c for k in ("credit", "cr", "deposit")) and credit_col is None:
            credit_col = c
        if any(k in c for k in desc_keywords) and desc_col is None:
            desc_col = c
        if any(k in c for k in ("balance", "bal")) and balance_col is None:
            balance_col = c

    out = pd.DataFrame()
    if date_col:
        out["date_parsed"] = pd.to_datetime(df[date_col], errors="coerce")
    if debit_col or credit_col:
        if debit_col:
            out["debit"] = df[debit_col].astype(str).str.replace(r"[^0-9\.-]", "", regex=True)
            out["debit"] = pd.to_numeric(out["debit"], errors="coerce")
        if credit_col:
            out["credit"] = df[credit_col].astype(str).str.replace(r"[^0-9\.-]", "", regex=True)
            out["credit"] = pd.to_numeric(out["credit"], errors="coerce")
        out["amount_signed"] = out.get("credit", 0).fillna(0) - out.get("debit", 0).fillna(0)
        out["amount"] = out["amount_signed"].abs()
    elif amount_col:
        out["amount"] = df[amount_col].astype(str).str.replace(r"[^0-9\.,\-]", "", regex=True)
        out["amount"] = pd.to_numeric(out["amount"].str.replace(",", ""), errors="coerce")
        crdr_marker = None
        for c in df.columns:
            if any(k in c for k in ("dr", "cr", "type", "txn type", "txn_type")):
                crdr_marker = c
                break
        if crdr_marker:
            out["crdr"] = df[crdr_marker].astype(str)
            def apply_signed(row):
                a = row["amount"]
                if pd.isna(a):
                    return None
                if str(row.get("crdr", "")).strip().lower().startswith("c"):
                    return a
                return -a
            out["amount_signed"] = out.apply(apply_signed, axis=1)
        else:
            out["amount_signed"] = out["amount"]
    else:
        numeric_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]
        if numeric_cols:
            numeric_counts = [(c, pd.to_numeric(df[c], errors="coerce").notna().sum()) for c in numeric_cols]
            amount_col_guess = max(numeric_counts, key=lambda x: x[1])[0]
            out["amount"] = pd.to_numeric(df[amount_col_guess], errors="coerce")
            out["amount_signed"] = out["amount"]
        else:
            out["amount"] = None
            out["amount_signed"] = None

    if desc_col:
        out["description"] = df[desc_col].astype(str).str.replace("\n", " ").str.strip()
    else:
        text_cols = [c for c in df.columns if df[c].dtype == object]
        if text_cols:
            # pick the most-likely descriptive text column: prefer columns with words, not dates
            best = text_cols[0]
            best_score = 0
            for c in text_cols:
                sample = " ".join(df[c].astype(str).head(10).fillna("").tolist())
                words = len(re.findall(r"[A-Za-z]{2,}", sample))
                dates = len(_DATE_RE.findall(sample))
                score = words - dates
                if score > best_score:
                    best_score = score
                    best = c
            out["description"] = df[best].astype(str).str.replace("\n", " ").str.strip()
        else:
            out["description"] = ""

    if balance_col:
        out["balance"] = pd.to_numeric(df[balance_col].astype(str).str.replace(r"[^0-9\.-]", "", regex=True).str.replace(",", ""), errors="coerce")

    if "balance" not in out.columns and "amount_signed" in out.columns:
        try:
            out = out.sort_values(by=["date_parsed"]).reset_index(drop=True)
            out["running_balance"] = out["amount_signed"].cumsum()
        except Exception:
            pass

    # final cleanup
    out["description"] = out["description"].astype(str).apply(lambda x: re.sub(_DATE_RE, " ", x) if isinstance(x, str) else x).str.strip()
    cols_to_keep = [c for c in ["date_parsed", "description", "amount", "amount_signed", "debit", "credit", "balance", "running_balance"] if c in out.columns]
    return out[cols_to_keep]


# pdf decrypt helpers and QA helpers follow (unchanged)...
def is_pdf_encrypted(file_bytes: bytes) -> bool:
    try:
        from PyPDF2 import PdfReader
    except Exception:
        return False
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        return getattr(reader, "is_encrypted", False)
    except Exception:
        return True

def decrypt_pdf_with_pypdf2(file_bytes: bytes, password: str) -> Optional[bytes]:
    try:
        from PyPDF2 import PdfReader, PdfWriter
    except Exception:
        return None
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if not getattr(reader, "is_encrypted", False):
            return file_bytes
        try:
            reader.decrypt(password)
        except Exception:
            try:
                reader.decrypt(str(password))
            except Exception:
                return None
        writer = PdfWriter()
        for p in reader.pages:
            writer.add_page(p)
        out = io.BytesIO()
        writer.write(out)
        return out.getvalue()
    except Exception:
        return None

def decrypt_pdf_with_pikepdf(file_bytes: bytes, password: str) -> Optional[bytes]:
    try:
        import pikepdf
    except Exception:
        return None
    try:
        with pikepdf.open(io.BytesIO(file_bytes), password=password) as pdf:
            out = io.BytesIO()
            pdf.save(out)
            return out.getvalue()
    except Exception:
        return None

def try_decrypt_pdf(file_bytes: bytes, password: str) -> Optional[bytes]:
    if not file_bytes:
        return None
    dec = decrypt_pdf_with_pypdf2(file_bytes, password)
    if dec:
        return dec
    dec = decrypt_pdf_with_pikepdf(file_bytes, password)
    if dec:
        return dec
    return None

def summarize_transactions(df: pd.DataFrame) -> Dict[str, float]:
    if df is None or df.empty:
        return {}
    res = {}
    if "amount_signed" in df.columns:
        res["net"] = float(df["amount_signed"].sum(skipna=True))
        res["total_credits"] = float(df.loc[df["amount_signed"] > 0, "amount_signed"].sum(skipna=True))
        res["total_debits"] = float((-df.loc[df["amount_signed"] < 0, "amount_signed"].sum(skipna=True)))
        res["count_txn"] = int(len(df))
    elif "amount" in df.columns:
        res["sum_amounts"] = float(df["amount"].sum(skipna=True))
        res["count_txn"] = int(len(df))
    return res

def detect_duplicate_transactions(df: pd.DataFrame, subset: List[str] = None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    subset = subset or ["date_parsed", "amount", "description"]
    dup = df[df.duplicated(subset=subset, keep=False)].sort_values(subset)
    return dup

def detect_account_in_text(raw_text: str) -> Optional[str]:
    if not raw_text:
        return None
    patterns = [
        r"A\/?c(?:ount)?\s*No[:\-\s]*([A-Za-z0-9\*\#\-\s]{4,})",
        r"Account\s*(?:Number|No|:)[:\-\s]*([A-Za-z0-9\*\#\-\s]{4,})",
        r"Acct\.?\s*No[:\-\s]*([A-Za-z0-9\*\#\-\s]{4,})",
        r"Customer\s*ID[:\-\s]*([A-Za-z0-9\-\s]{4,})"
    ]
    for p in patterns:
        m = re.search(p, raw_text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None

if __name__ == "__main__":
    print("ingest.py loaded. Update POPPLER_PATH / TESSERACT_CMD if needed.")

