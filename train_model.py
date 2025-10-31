# train_models.py (rectified)
import pandas as pd
import argparse
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import os

def train_and_save(data_path: str, outdir: str = "models"):
    os.makedirs(outdir, exist_ok=True)
    DF = pd.read_csv(data_path)
    DF = DF.dropna(subset=["vendor_norm", "category"])
    X = DF["vendor_norm"].astype(str).values
    y = DF["category"].astype(str).values
    pipe = Pipeline(
        [
            ("vect", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(X, y)
    joblib.dump(pipe, os.path.join(outdir, "pipeline.joblib"))
    joblib.dump(pipe.named_steps["clf"], os.path.join(outdir, "classifier.joblib"))
    joblib.dump(pipe.named_steps["vect"], os.path.join(outdir, "vectorizer.joblib"))
    print("Saved pipeline and components to", outdir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train vendor->category classifier")
    parser.add_argument("--data", required=True, help="Path to CSV with vendor_norm and category columns")
    parser.add_argument("--outdir", default="models", help="Output directory for saved models")
    args = parser.parse_args()
    train_and_save(args.data, args.outdir)
