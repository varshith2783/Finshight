# app.py - Streamlit UI for FinSight (complete, ready-to-paste)
import io
import re
import streamlit as st
import pandas as pd
import numpy as np

from ingest import (
    read_csv,
    read_excel,
    extract_tables_from_pdf,
    ocr_pdf_or_image,
    clean_ocr_text,
    extract_transactions_from_text,
    unify_dataframe,
    is_pdf_encrypted,
    try_decrypt_pdf,
    detect_account_in_text,
    summarize_transactions,
    detect_duplicate_transactions,
)
from preprocess import add_vendor_norm, infer_type
from mapping import categorize_row, categorize_dataframe

st.set_page_config(page_title="FinSight - Bank Statement Analyzer", layout="wide")
st.title("FinSight - Bank Statement Analyzer")

st.markdown(
    "Upload a bank statement (CSV / XLSX / PDF / PNG / JPG). "
    "The app will try structured extraction first (CSV/XLSX/pdfplumber). "
    "If that fails it will OCR (pdf2image + tesseract) and attempt to parse transactions."
)

_DOMAIN_RE = re.compile(r"(?:https?://)?(?:www\.)?([A-Za-z0-9\-\_\.]+\.[A-Za-z]{2,})(?:/|[:\s]|$)")

def _ensure_dates(df: pd.DataFrame) -> pd.DataFrame:
    if "date_parsed" not in df.columns:
        df = df.copy()
        df["date_parsed"] = pd.to_datetime(df.get("date"), errors="coerce")
    return df

def compute_totals(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {}
    if "amount_signed" in df.columns:
        net = float(df["amount_signed"].sum(skipna=True))
        total_credits = float(df.loc[df["amount_signed"] > 0, "amount_signed"].sum(skipna=True))
        total_debits = float((-df.loc[df["amount_signed"] < 0, "amount_signed"].sum(skipna=True)))
        count_txn = int(len(df))
        return {"net": net, "total_credits": total_credits, "total_debits": total_debits, "count_txn": count_txn}
    if "amount" in df.columns:
        s = float(df["amount"].sum(skipna=True))
        return {"sum_amounts": s, "count_txn": int(len(df))}
    return {}

def top_merchants_by_spend(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df2 = df.copy()
    key = "vendor_norm" if "vendor_norm" in df2.columns else "description"
    df2[key] = df2[key].fillna("").astype(str)
    if "amount_signed" not in df2.columns and "amount" in df2.columns:
        df2["amount_signed"] = df2["amount"]
    df2 = df2[df2["amount_signed"].notna()]
    df2["spend"] = df2["amount_signed"].apply(lambda x: -x if x < 0 else 0.0)
    agg = df2.groupby(key).agg(spend_sum=("spend", "sum"), count=("spend", "count"), spend_mean=("spend","mean"))
    agg = agg.sort_values("spend_sum", ascending=False).reset_index()
    return agg.head(n)

def top_items_by_count(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df2 = df.copy()
    key = "vendor_norm" if "vendor_norm" in df2.columns else "description"
    df2[key] = df2[key].fillna("").astype(str)
    counts = df2.groupby(key).size().reset_index(name="count").sort_values("count", ascending=False).head(n)
    return counts

def avg_spend_per_day(df: pd.DataFrame) -> float:
    df = _ensure_dates(df).copy()
    if "amount_signed" not in df.columns and "amount" in df.columns:
        df["amount_signed"] = df["amount"]
    df = df[df["amount_signed"].notna()]
    if df.empty:
        return 0.0
    df["date_only"] = df["date_parsed"].dt.date
    df["spend"] = df["amount_signed"].apply(lambda x: -x if x < 0 else 0.0)
    daily = df.groupby("date_only")["spend"].sum()
    return float(daily.mean()) if not daily.empty else 0.0

def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_dates(df).copy()
    if "amount_signed" not in df.columns and "amount" in df.columns:
        df["amount_signed"] = df["amount"]
    if df.empty:
        return pd.DataFrame()
    df["spend"] = df["amount_signed"].apply(lambda x: -x if x < 0 else 0.0)
    df = df[df["date_parsed"].notna()]
    if df.empty:
        return pd.DataFrame()
    df["month"] = df["date_parsed"].dt.to_period("M").astype(str)
    agg = df.groupby("month")["spend"].sum().reset_index().sort_values("month")
    return agg

def extract_domains(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    text_col = "description" if "description" in df.columns else ("vendor_norm" if "vendor_norm" in df.columns else None)
    if text_col is None:
        return pd.DataFrame()
    domains = []
    for t in df[text_col].fillna("").astype(str):
        m = _DOMAIN_RE.search(t)
        if m:
            domains.append(m.group(1).lower())
    if not domains:
        return pd.DataFrame()
    series = pd.Series(domains)
    top = series.value_counts().head(n).reset_index()
    top.columns = ["domain", "count"]
    return top

def top_merchants_and_stats(df: pd.DataFrame, n: int = 10) -> dict:
    return {
        "top_spend": top_merchants_by_spend(df, n),
        "top_count": top_items_by_count(df, n),
        "domains": extract_domains(df, n),
        "monthly_trend": monthly_trend(df),
    }

uploaded_file = st.file_uploader(
    "Upload your bank statement",
    type=["csv", "xls", "xlsx", "pdf", "png", "jpg", "jpeg"],
    accept_multiple_files=False,
)

if uploaded_file is None:
    st.info("No file uploaded yet. Try uploading `data/sample_transactions.csv` (if provided).")
    st.stop()

file_bytes = uploaded_file.read()
filename = uploaded_file.name.lower()

with st.spinner("Processing file..."):
    df_result = pd.DataFrame()
    source = "unknown"
    raw_text_for_debug = ""

    if filename.endswith(".csv"):
        try:
            df_raw = read_csv(io.BytesIO(file_bytes))
            df_result = unify_dataframe(df_raw)
            source = "csv"
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            source = "csv_failed"

    elif filename.endswith((".xls", ".xlsx")):
        try:
            df_raw = read_excel(io.BytesIO(file_bytes))
            df_result = unify_dataframe(df_raw)
            source = "excel"
        except Exception as e:
            st.error(f"Failed to read Excel: {e}")
            source = "excel_failed"

    elif filename.endswith(".pdf"):
        try:
            encrypted = False
            try:
                encrypted = is_pdf_encrypted(file_bytes)
            except Exception:
                encrypted = False

            if encrypted:
                st.info("This PDF appears to be password-protected.")
                pdf_password = st.text_input("Enter PDF password to unlock", type="password")
                if not pdf_password:
                    st.warning("Please enter the password above to proceed.")
                    st.stop()
                else:
                    decrypted = try_decrypt_pdf(file_bytes, pdf_password)
                    if decrypted is None:
                        st.error("Failed to decrypt PDF with that password. Check and try again.")
                        st.stop()
                    else:
                        st.success("PDF decrypted successfully.")
                        file_bytes = decrypted

            df_tables = extract_tables_from_pdf(io.BytesIO(file_bytes))
            if isinstance(df_tables, pd.DataFrame) and not df_tables.empty:
                st.write("PDF tables detected — columns:", list(df_tables.columns))
                st.dataframe(df_tables.head(5))
                df_result = unify_dataframe(df_tables)
                source = "pdf_tables"
            else:
                raw_text_for_debug = ocr_pdf_or_image(io.BytesIO(file_bytes))
                cleaned = clean_ocr_text(raw_text_for_debug)
                df_result = extract_transactions_from_text(cleaned)
                source = "pdf_ocr"
        except Exception as e:
            st.error(f"PDF processing failed: {e}")
            source = "pdf_error"

    elif any(filename.endswith(ext) for ext in (".png", ".jpg", ".jpeg")):
        try:
            raw_text_for_debug = ocr_pdf_or_image(io.BytesIO(file_bytes))
            cleaned = clean_ocr_text(raw_text_for_debug)
            df_result = extract_transactions_from_text(cleaned)
            source = "image_ocr"
        except Exception as e:
            st.error(f"Image OCR failed: {e}")
            source = "image_error"
    else:
        st.error("Unsupported file type")
        source = "unsupported"

st.success(f"Processing method used: {source}")

if df_result is None or (isinstance(df_result, pd.DataFrame) and df_result.empty):
    st.warning("No structured data was extracted. Below is raw OCR output (if available).")
    if not raw_text_for_debug:
        try:
            raw_text_for_debug = ocr_pdf_or_image(io.BytesIO(file_bytes))
        except Exception:
            raw_text_for_debug = ""
    if raw_text_for_debug:
        st.subheader("Raw OCR text")
        st.text_area("OCR text", raw_text_for_debug, height=500)
        if st.button("Copy 20 sample OCR lines to clipboard (for debugging)"):
            st.write("Select & copy the text from the box above and paste it here for tuning.")
    else:
        st.info("No OCR text available.")
else:
    st.subheader("Extracted / Normalized Transactions (preview)")
    st.dataframe(df_result.head(200))

    detected_account = None
    try:
        if source in ("pdf_ocr", "image_ocr", "pdf_tables", "pdf_error"):
            if not raw_text_for_debug:
                try:
                    raw_text_for_debug = ocr_pdf_or_image(io.BytesIO(file_bytes))
                except Exception:
                    raw_text_for_debug = ""
            detected_account = detect_account_in_text(raw_text_for_debug)
        if detected_account is None and isinstance(df_result, pd.DataFrame):
            for c in df_result.columns:
                if any(k in c for k in ("account", "a/c", "acct", "customer")):
                    try:
                        detected_account = str(df_result[c].dropna().iloc[0])
                        break
                    except Exception:
                        pass
    except Exception:
        detected_account = None

    st.markdown(f"**Detected account:** `{detected_account or '(not found)'}`")

    if "amount_signed" not in df_result.columns:
        if "debit" in df_result.columns or "credit" in df_result.columns:
            df_result["amount_signed"] = df_result.get("credit", 0).fillna(0) - df_result.get("debit", 0).fillna(0)
        elif "amount" in df_result.columns:
            df_result["amount_signed"] = df_result["amount"]
        else:
            df_result["amount_signed"] = None

    try:
        df_result = add_vendor_norm(df_result)
    except Exception:
        df_result["vendor_norm"] = df_result.get("vendor_norm", df_result.get("description", "")).astype(str)

    try:
        df_result = infer_type(df_result)
    except Exception:
        pass

    # categorize using batch helper, fallback to per-row if needed
    try:
        df_result = categorize_dataframe(df_result, vendor_col="vendor_norm", desc_col="description")
    except Exception:
        try:
            def _apply_categorize(row):
                try:
                    cat, score, method = categorize_row(str(row.get("vendor_norm", "") or ""), str(row.get("description", "") or ""))
                    return pd.Series([cat, score, method])
                except Exception:
                    return pd.Series([None, 0.0, "err"])
            df_result[["category", "category_score", "category_method"]] = df_result.apply(_apply_categorize, axis=1)
        except Exception:
            for c in ("category", "category_score", "category_method"):
                if c not in df_result.columns:
                    df_result[c] = None

    st.subheader("Quick Summary")
    try:
        summary = summarize_transactions(df_result)
        if summary:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Net (credits - debits)", f"{summary.get('net', 0):.2f}")
            col2.metric("Total credits", f"{summary.get('total_credits', 0):.2f}")
            col3.metric("Total debits", f"{summary.get('total_debits', 0):.2f}")
            col4.metric("Number of txns", f"{summary.get('count_txn', 0)}")
        if "date_parsed" in df_result.columns:
            st.write("Date range:", df_result["date_parsed"].min(), "→", df_result["date_parsed"].max())
    except Exception:
        pass

    dups = detect_duplicate_transactions(df_result)
    if not dups.empty:
        st.warning(f"Found {len(dups)} potentially duplicated rows (based on date, amount, description).")
        st.dataframe(dups.head(200))

    st.subheader("Expense insights")
    try:
        totals = compute_totals(df_result)
        avg_day = avg_spend_per_day(df_result)
        top = top_merchants_and_stats(df_result, n=20)

        try:
            col1, col2, col3 = st.columns([1,1,1])
            col1.metric("Total spent (debits)", f"{totals.get('total_debits', 0):.2f}")
            col2.metric("Total credited", f"{totals.get('total_credits', 0):.2f}")
            col3.metric("Avg spend / day", f"{avg_day:.2f}")
        except Exception:
            pass

        st.markdown("#### Top merchants by spend")
        if not top["top_spend"].empty:
            st.dataframe(top["top_spend"].head(50))
        else:
            st.info("No merchant spend data found.")

        st.markdown("#### Top merchants by count")
        if not top["top_count"].empty:
            st.dataframe(top["top_count"].head(50))
        else:
            st.info("No merchant frequency data found.")

        if not top["monthly_trend"].empty:
            st.markdown("#### Monthly spend trend")
            mt = top["monthly_trend"].set_index("month")
            st.line_chart(mt["spend"])
        else:
            st.info("No monthly trend data available.")

        if not top["domains"].empty:
            st.markdown("#### Domains detected (from descriptions)")
            st.dataframe(top["domains"])
    except Exception as e:
        st.info(f"Analytics error: {e}")

    st.subheader("Extraction diagnostics (low-confidence rows)")
    try:
        low_conf = df_result[df_result["merchant_confidence"].fillna(0) < 0.6].copy()
        if not low_conf.empty:
            st.markdown("Rows with merchant_confidence < 0.6 (inspect merchant_debug to understand why):")
            st.dataframe(low_conf[["date_parsed","raw_line","merchant","vendor_norm","merchant_confidence"]].head(200))
            csv_low = low_conf.to_csv(index=False).encode("utf-8")
            st.download_button("Download low-confidence CSV", csv_low, file_name="low_confidence_merchants.csv", mime="text/csv")
        else:
            st.info("No low-confidence merchant rows detected.")
    except Exception:
        pass

    try:
        if "merchant" not in df_result.columns:
            df_result["merchant"] = df_result.get("vendor_norm", df_result.get("description", "")).astype(str)
        if "description" not in df_result.columns:
            df_result["description"] = df_result.get("raw_line", "").astype(str)

        export_cols = []
        for c in ["date_parsed", "date", "merchant", "vendor_norm", "description", "amount", "amount_signed", "category", "merchant_confidence"]:
            if c in df_result.columns and c not in export_cols:
                export_cols.append(c)
        for c in df_result.columns:
            if c not in export_cols:
                export_cols.append(c)

        csv_bytes = df_result[export_cols].to_csv(index=False).encode("utf-8")
        st.download_button("Download extracted CSV (with vendor/category)", data=csv_bytes, file_name="finsight_extracted_with_meta.csv", mime="text/csv")
        if st.button("Save to local file (extracted.csv)"):
            with open("extracted.csv", "wb") as f:
                f.write(csv_bytes)
            st.success("Saved as extracted.csv in project folder")
    except Exception as e:
        st.info(f"Could not prepare CSV for download: {e}")

    try:
        if "running_balance" in df_result.columns and "date_parsed" in df_result.columns:
            chart_df = df_result.dropna(subset=["date_parsed", "running_balance"]).set_index("date_parsed")
            if not chart_df.empty:
                st.subheader("Running balance")
                st.line_chart(chart_df["running_balance"])
        elif "amount_signed" in df_result.columns and "date_parsed" in df_result.columns:
            chart_df = df_result.dropna(subset=["date_parsed", "amount_signed"]).set_index("date_parsed")
            if not chart_df.empty:
                st.subheader("Cumulative net over time")
                st.line_chart(chart_df["amount_signed"].cumsum())
    except Exception:
        pass

st.info("If output looks wrong, copy 8–20 lines from the 'Raw OCR text' area and paste them here — I'll tune the parser to your statement format.")
