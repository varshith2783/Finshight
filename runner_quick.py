# runner_quick.py
# Run: python runner_quick.py --file sample_transactions.csv
import csv, argparse, re, os
from collections import Counter

# Try to use your merchant_extractor if available
use_merchant_extractor = False
try:
    from merchant_extractor import normalize_for_matching, extract_merchant
    use_merchant_extractor = True
except Exception:
    normalize_for_matching = None
    extract_merchant = None

_AMOUNT_RE = re.compile(r"\(?[+\-]?\s*[₹Rs\.\s]*([0-9]{1,3}(?:[,\s][0-9]{3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)\)?", flags=re.IGNORECASE)
_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b", flags=re.IGNORECASE)

def parse_amount_token(tok):
    if not tok:
        return None
    s = str(tok)
    neg = "(" in s and ")" in s
    s2 = re.sub(r"[₹Rs\.\s,]", "", s, flags=re.IGNORECASE)
    s2 = s2.replace(")","").replace("(","").replace("+","")
    try:
        val = float(s2)
    except Exception:
        m = _AMOUNT_RE.search(s)
        if not m:
            return None
        try:
            val = float(m.group(1).replace(",", "").replace(" ", ""))
        except Exception:
            return None
    return -val if neg else val

def choose_amount_from_row(row):
    # exact match
    for k in row:
        if k.strip().lower() == "amount":
            return parse_amount_token(row[k])
    # debit/credit
    debit = None; credit = None
    for k in row:
        kl = k.lower()
        if "debit" in kl or "dr" == kl:
            debit = parse_amount_token(row[k])
        if "credit" in kl or "cr" == kl:
            credit = parse_amount_token(row[k])
    if credit is not None and credit != 0:
        return credit
    if debit is not None and debit != 0:
        return -abs(debit)
    # last-resort: search all fields and take last amount-like token
    text = " ".join(row.values())
    matches = list(_AMOUNT_RE.finditer(text))
    if not matches:
        return None
    return parse_amount_token(matches[-1].group(0))

def best_merchant_candidate(description):
    if not description:
        return ""
    txt = str(description)
    # try official extractor if present
    if use_merchant_extractor:
        try:
            m, conf, info = extract_merchant(txt, None)
            if m:
                if normalize_for_matching:
                    try:
                        return normalize_for_matching(m)[:200]
                    except Exception:
                        return str(m)
                return str(m)
        except Exception:
            pass
    # fallback heuristic
    s = re.sub(r"(ref|txn|utr|ifsc|a/c|acct|account|paid|payment|debit|credit|cr|dr|via|on)\b[:\s0-9\-]*", " ", txt, flags=re.IGNORECASE)
    s = _AMOUNT_RE.sub(" ", s)
    s = _DATE_RE.sub(" ", s)
    parts = re.split(r"[,\|\-\:\;/\(\)]+|\s{2,}", s)
    best = ""
    for p in parts:
        p2 = p.strip()
        if not p2: continue
        letters = sum(1 for ch in p2 if ch.isalpha())
        if letters >= 2 and len(p2) > len(best):
            best = p2
    if not best:
        for p in re.split(r"\s+", s):
            if any(ch.isalpha() for ch in p):
                best = p
                break
    return best.strip()

def read_csv_simple(path):
    rows=[]
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = { (k or "").strip(): (v or "").strip() for k,v in raw.items() }
            rows.append(row)
    return rows

def compute_analytics(rows):
    out=[]
    spend=Counter(); counts=Counter()
    net=0.0; tc=0.0; td=0.0; cnt=0
    for r in rows:
        desc=""
        for k in r:
            kl = k.lower()
            if any(x in kl for x in ("desc","narr","partic","merchant","remarks","details")):
                desc = r[k]; break
        if not desc:
            for k in r:
                if any(ch.isalpha() for ch in r[k]):
                    desc = r[k]; break
        amt = choose_amount_from_row(r)
        if amt is not None:
            amt = float(amt)
            net += amt
            if amt>0: tc += amt
            if amt<0: td += -amt
            cnt += 1
        merchant = best_merchant_candidate(desc)
        out.append({"date": r.get("date",""), "description": desc, "vendor_norm": merchant, "amount_signed": amt})
        if amt is not None:
            spend_amt = -amt if amt<0 else 0.0
            if spend_amt>0: spend[merchant or "(unknown)"] += spend_amt
            counts[merchant or "(unknown)"] += 1
    totals={"net": round(net,2), "total_credits": round(tc,2), "total_debits": round(td,2), "count_txn": cnt}
    return out, totals, spend.most_common(10), counts.most_common(10)

def print_and_save(out, totals, top_spend, top_count, outfn="extracted_output.csv"):
    print("\n--- Preview (first 10) ---")
    for r in out[:10]:
        print(r)
    print("\n--- Totals ---")
    for k,v in totals.items(): print(f"{k}: {v}")
    print("\n--- Top by spend ---")
    for m,v in top_spend: print(f"{m}: {v:.2f}")
    print("\n--- Top by count ---")
    for m,c in top_count: print(f"{m}: {c}")
    # save csv
    with open(outfn,"w",newline='',encoding='utf-8') as f:
        import csv
        w=csv.DictWriter(f, fieldnames=["date","description","vendor_norm","amount_signed"])
        w.writeheader()
        for r in out: w.writerow(r)
    print("\nSaved:", outfn)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--file","-f",required=True)
    args=p.parse_args()
    if not os.path.exists(args.file):
        print("File not found:", args.file); return
    rows=read_csv_simple(args.file)
    if not rows:
        print("No rows read from:", args.file); return
    out, totals, top_spend, top_count = compute_analytics(rows)
    print_and_save(out, totals, top_spend, top_count)

if __name__=="__main__":
    main()
