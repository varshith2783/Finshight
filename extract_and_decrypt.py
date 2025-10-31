# extract_and_decrypt.py
# Usage examples:
# 1) Try open normally:
#    python extract_and_decrypt.py --pdf "Vedant bank statement.pdf" --out vedant.csv
# 2) Provide password if known:
#    python extract_and_decrypt.py --pdf "Vedant bank statement.pdf" --out vedant.csv --password "thepassword"

import argparse, os, sys, io
import csv

def try_import(name, friendly=None):
    try:
        return __import__(name)
    except Exception:
        print(f"[WARN] Missing library: {friendly or name}. Some features may be unavailable.")
        return None

pdfplumber = try_import("pdfplumber", "pdfplumber")
PyPDF2 = try_import("PyPDF2", "PyPDF2")
pikepdf = try_import("pikepdf", "pikepdf")
pytesseract = try_import("pytesseract", "pytesseract")
pdf2image = try_import("pdf2image", "pdf2image")
PIL = try_import("PIL", "Pillow")

def save_rows_to_csv(rows, out_csv):
    if not rows:
        print("No rows to write to CSV.")
        return
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(rows)
    print("Saved CSV:", out_csv)

def extract_with_pdfplumber(path):
    rows = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                table = page.extract_table()
                if table:
                    for r in table:
                        rows.append([ (cell or "").strip() for cell in r ])
    except Exception as e:
        raise
    return rows

def try_pypdf2_decrypt(path, password):
    if PyPDF2 is None:
        return None
    try:
        from PyPDF2 import PdfReader, PdfWriter
        with open(path, "rb") as f:
            reader = PdfReader(f)
            if not getattr(reader, "is_encrypted", False):
                print("[INFO] PDF is not encrypted according to PyPDF2.")
                return None
            ok = False
            if password is not None:
                try:
                    ok = reader.decrypt(password) or reader.decrypt(str(password))
                except Exception:
                    ok = False
            if not ok:
                # try empty password
                try:
                    ok = reader.decrypt("") or reader.decrypt(" ")
                except Exception:
                    ok = False
            if ok:
                writer = PdfWriter()
                for p in reader.pages:
                    writer.add_page(p)
                outbytes = io.BytesIO()
                writer.write(outbytes)
                return outbytes.getvalue()
            else:
                print("[INFO] PyPDF2 failed to decrypt with provided attempts.")
                return None
    except Exception as e:
        print("[WARN] PyPDF2 exception:", e)
        return None

def try_pikepdf_decrypt(path, password):
    if pikepdf is None:
        return None
    try:
        import pikepdf
        try:
            if password is not None:
                pdf = pikepdf.open(path, password=password)
            else:
                pdf = pikepdf.open(path)
            out = io.BytesIO()
            pdf.save(out)
            return out.getvalue()
        except pikepdf._qpdf.PasswordError:
            print("[INFO] pikepdf: password incorrect.")
            return None
        except Exception as e:
            print("[WARN] pikepdf exception:", e)
            return None
    except Exception as e:
        print("[WARN] pikepdf import failed:", e)
        return None

def ocr_pdf_to_text(path):
    if pdf2image is None or pytesseract is None or PIL is None:
        print("[ERROR] OCR fallback requires pdf2image, pytesseract and Pillow installed and Tesseract binary on PATH.")
        return None
    try:
        from pdf2image import convert_from_path, convert_from_bytes
        images = None
        try:
            images = convert_from_path(path)
        except Exception:
            # try convert_from_bytes
            with open(path, "rb") as f:
                b = f.read()
            images = convert_from_bytes(b)
        texts = []
        for img in images:
            txt = pytesseract.image_to_string(img)
            texts.append(txt)
        combined = "\n".join(texts)
        return combined
    except Exception as e:
        print("[ERROR] OCR failed:", e)
        return None

def write_ocr_outputs(text, out_txt, out_csv):
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(text)
    # also create simple CSV with each non-empty line as a row
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if ln:
            rows.append([ln])
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["raw_line"])
            w.writerows(rows)
        print("Saved OCR CSV:", out_csv)
    print("Saved OCR text:", out_txt)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", required=True)
    p.add_argument("--out", default="output.csv")
    p.add_argument("--password", default=None)
    args = p.parse_args()

    pdf_path = args.pdf
    out_csv = args.out
    password = args.password

    if not os.path.exists(pdf_path):
        print("PDF not found:", pdf_path)
        return

    # Try quick table extraction
    if pdfplumber is not None:
        try:
            rows = extract_with_pdfplumber(pdf_path)
            if rows:
                save_rows_to_csv(rows, out_csv)
                return
            else:
                print("[INFO] No tables found (pdfplumber). Maybe PDF is scanned or tables are not rectangular.")
        except Exception as e:
            # Check if it's a password error
            errtxt = str(e)
            if "PDFPasswordIncorrect" in errtxt or "password" in errtxt.lower():
                print("[INFO] PDF appears password-protected (pdfplumber/pdfminer). Will try to decrypt.")
            else:
                print("[WARN] pdfplumber extraction error:", e)

    # Attempt decryption using PyPDF2 then pikepdf
    decrypted_bytes = None
    print("[INFO] Trying PyPDF2 decryption (if available).")
    decrypted_bytes = try_pypdf2_decrypt(pdf_path, password)
    if decrypted_bytes:
        dec_path = os.path.splitext(pdf_path)[0] + "_decrypted.pdf"
        with open(dec_path, "wb") as f:
            f.write(decrypted_bytes)
        print("[OK] Decrypted PDF saved to:", dec_path)
        # try extract from decrypted
        if pdfplumber is not None:
            try:
                rows = extract_with_pdfplumber(dec_path)
                if rows:
                    save_rows_to_csv(rows, out_csv)
                    return
            except Exception as e:
                print("[WARN] pdfplumber failed on decrypted file:", e)

    if decrypted_bytes is None:
        print("[INFO] Trying pikepdf decryption (if available).")
        decrypted_bytes = try_pikepdf_decrypt(pdf_path, password)
        if decrypted_bytes:
            dec_path = os.path.splitext(pdf_path)[0] + "_decrypted.pdf"
            with open(dec_path, "wb") as f:
                f.write(decrypted_bytes)
            print("[OK] Decrypted PDF saved to:", dec_path)
            if pdfplumber is not None:
                try:
                    rows = extract_with_pdfplumber(dec_path)
                    if rows:
                        save_rows_to_csv(rows, out_csv)
                        return
                except Exception as e:
                    print("[WARN] pdfplumber failed on decrypted file:", e)

    # Last resort: OCR
    print("[INFO] Attempting OCR fallback (this requires pytesseract + pdf2image + poppler + tesseract).")
    text = ocr_pdf_to_text(pdf_path)
    if text:
        out_txt = os.path.splitext(out_csv)[0] + "_ocr.txt"
        out_csv2 = os.path.splitext(out_csv)[0] + "_ocr.csv"
        write_ocr_outputs(text, out_txt, out_csv2)
        print("[DONE] OCR outputs saved. Run runner_quick.py against the *_ocr.csv file.")
        return

    print("[FAIL] Could not extract tables or OCR the PDF. If the PDF is password-protected, provide --password PASSWORD or install pikepdf for stronger decryption support.")

if __name__ == "__main__":
    import argparse
    main()
