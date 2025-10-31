# extract_pdf_to_csv.py
# Usage:
#   python extract_pdf_to_csv.py --pdf "Vedant bank statement.pdf" --out vedant.csv

import pdfplumber, csv, argparse, os

def extract(pdf_path, out_csv):
    if not os.path.exists(pdf_path):
        print("PDF not found:", pdf_path)
        return

    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            table = page.extract_table()
            if table:
                for row in table:
                    # Remove None and trim spaces
                    rows.append([ (cell or "").strip() for cell in row ])

    if not rows:
        print("No tables detected. This PDF may be scanned / image-based.")
        print("Then we will switch to OCR. Tell me if needed.")
        return

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"\n✅ Extracted and saved as: {out_csv}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", required=True)
    p.add_argument("--out", default="output.csv")
    args = p.parse_args()
    extract(args.pdf, args.out)

if __name__ == "__main__":
    main()

