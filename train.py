#!/usr/bin/env python
"""Train the final fraud model and save it, with its decision thresholds, to model.bin.

The steps are the same as in notebook.ipynb: map each IP to a country, build the
time features and the past-only repeat counts, split the purchases by time, and
train XGBoost on train + validation. The model is then checked once on the test set.
"""

import pickle

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

DATA_DIR = "data"
OUTPUT_FILE = "model.bin"

# The 8 features a guest checkout knows when the buyer clicks Pay
FEATURES = [
    "purchase_value",
    "source",
    "browser",
    "country",
    "purchase_hour",
    "purchase_weekday",
    "device_purchases_before",
    "ip_purchases_before",
]

# Parameters and thresholds chosen on validation in the notebook
XGB_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_child_weight": 1,
    "random_state": 1,
}
T_REVIEW = 0.13  # from this score up, the purchase goes to manual review
T_BLOCK = 0.19  # from this score up, the purchase is blocked


def load_data():
    purchases = pd.read_csv(f"{DATA_DIR}/Fraud_Data.csv", parse_dates=["signup_time", "purchase_time"])
    ip_ranges = pd.read_csv(f"{DATA_DIR}/IpAddress_to_Country.csv")
    return purchases, ip_ranges


def prepare(purchases, ip_ranges):
    # Country of each IP: the range that starts at or before the IP, if the IP is also below its end
    df = pd.merge_asof(
        purchases.sort_values("ip_address"),
        ip_ranges.sort_values("lower_bound_ip_address"),
        left_on="ip_address",
        right_on="lower_bound_ip_address",
    )
    df["country"] = df["country"].where(df["ip_address"] <= df["upper_bound_ip_address"], "Unknown")

    # Time order, then the time features and the repeat counts (earlier purchases only)
    df = df.sort_values("purchase_time").reset_index(drop=True)
    df["purchase_hour"] = df["purchase_time"].dt.hour
    df["purchase_weekday"] = df["purchase_time"].dt.day_of_week
    df["device_purchases_before"] = df.groupby("device_id").cumcount()
    df["ip_purchases_before"] = df.groupby("ip_address").cumcount()
    return df


def split_by_time(df):
    # The oldest 80% (train + validation) to train, the most recent 20% to test
    cut = int(len(df) * 0.8)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def train(df_full_train):
    # sparse=False: XGBoost reads the zeros of a sparse matrix as missing values
    pipeline = make_pipeline(DictVectorizer(sparse=False), XGBClassifier(**XGB_PARAMS))
    pipeline.fit(df_full_train[FEATURES].to_dict(orient="records"), df_full_train["class"].values)
    return pipeline


def evaluate(pipeline, df_test):
    y_test = df_test["class"].values
    scores = pipeline.predict_proba(df_test[FEATURES].to_dict(orient="records"))[:, 1]
    print(f"Test PR-AUC: {average_precision_score(y_test, scores):.4f} (random model: {y_test.mean():.3f})")
    print(f"Test ROC AUC: {roc_auc_score(y_test, scores):.4f}")
    print(f"Sent to review: {((scores >= T_REVIEW) & (scores < T_BLOCK)).mean():.2%}, blocked: {(scores >= T_BLOCK).mean():.2%}")


def save(pipeline, output_file):
    model = {"pipeline": pipeline, "features": FEATURES, "t_review": T_REVIEW, "t_block": T_BLOCK}
    with open(output_file, "wb") as f_out:
        pickle.dump(model, f_out)


if __name__ == "__main__":
    purchases, ip_ranges = load_data()
    df = prepare(purchases, ip_ranges)
    df_full_train, df_test = split_by_time(df)
    print(f"Training on {len(df_full_train):,} purchases, testing on {len(df_test):,}")

    pipeline = train(df_full_train)
    evaluate(pipeline, df_test)
    save(pipeline, OUTPUT_FILE)
    print(f"Model saved to {OUTPUT_FILE}")
