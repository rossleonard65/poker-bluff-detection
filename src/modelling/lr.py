import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


DATASET_PATH = r"\data\tabular\hv_final.parquet"
RESULTS_PATH = r"\models\lr"


# Metadata columns to exclude 
METADATA_COLS = [
    "source", "source_file", "hand", "table",
    "time", "day", "month", "year",
    "hero_id", "villain_id"
]

# Leakage — information not available at prediction time
LEAKAGE_COLS = [
    "villain_action_showdown", "hero_action_showdown",
    "pot_at_showdown", "pot_showdown_bb",
    "bet_type"
]

# Raw strings — not yet encoded
RAW_STRING_COLS = [
    "cards_flop", "cards_turn", "cards_river",
    "villain_action_preflop", "villain_action_flop",
    "villain_action_turn", "villain_action_river",
    "hero_action_preflop", "hero_action_flop",
    "hero_action_turn", "hero_action_river",
]

# Redundant columns with numeric versions already present
REDUNDANT_COLS = [
    "hero_starting_stack", "villain_starting_stack",
    "pot_at_preflop", "pot_at_flop",
    "pot_at_turn", "pot_at_river",
    "river_bet_amount",
    "rule_name", "flop_rule_name", "turn_rule_name",
    "bet_bucket",
    "hero_starting_stack_float", "villain_starting_stack_float",
    "first_action_preflop", "first_action_flop", "first_action_turn"
]

ALL_EXCLUDE = METADATA_COLS + LEAKAGE_COLS + RAW_STRING_COLS + REDUNDANT_COLS



def load_data(path: str):
    print("Loading dataset...")
    df = pd.read_parquet(path)
    print(f"Raw shape: {df.shape}")

    # Apply villain hands filter
    df = df[df["villain_total_hands"] >= 50].copy()
    print(f"After villain hands filter (>=50): {df.shape}")

    return df


#### Feature selection ####

def select_features(df: pd.DataFrame):

    target = "is_bluff"
    y = df[target]

    # Drop excluded columns and the target
    cols_to_drop = [c for c in ALL_EXCLUDE if c in df.columns] + [target]
    X = df.drop(columns=cols_to_drop)

    print(f"\nFeature set: {X.shape[1]} features, {X.shape[0]} rows")
    print(f"Target distribution:\n{y.value_counts(normalize=True).round(3)}")

    return X, y



#### Preprocessing ####

def preprocess(X_train, X_test):
    # Fill any nulls with column median
    for col in X_train.columns:
        if X_train[col].isnull().any():
            median = X_train[col].median()
            X_train[col] = X_train[col].fillna(median)
            X_test[col] = X_test[col].fillna(median)

    # Scale features — important for logistic regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled



#### Evaluation ####

def evaluate(model, X_test, y_test, feature_names):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Value", "Bluff"]))

    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {auc:.4f}")

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Value", "Bluff"],
        ax=ax,
        colorbar=False
    )
    ax.set_title("Confusion Matrix - Logistic Regression Baseline")
    plt.tight_layout()
    os.makedirs(RESULTS_PATH, exist_ok=True)
    plt.savefig(f"{RESULTS_PATH}\confusion_matrix.png", dpi=150)
    plt.show()
    print(f"Saved: {RESULTS_PATH}\confusion_matrix.png")

    # Top feature coefficients
    coefs = pd.Series(
        np.abs(model.coef_[0]),
        index=feature_names
    ).sort_values(ascending=False)

    print("\nTop 20 Most Influential Features (by absolute coefficient):")
    print(coefs.head(20).round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 6))
    coefs.head(20).sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Top 20 Feature Importances - Logistic Regression")
    ax.set_xlabel("Absolute Coefficient")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}\feature_importance.png", dpi=150)
    plt.show()
    print(f"Saved: {RESULTS_PATH}\feature_importance.png")








def main():

    df = load_data(DATASET_PATH)
    X, y = select_features(df)

    # Train-test split - stratified to preserve class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    X_train_scaled, X_test_scaled = preprocess(X_train, X_test)


    print("\nTraining Logistic Regression...")
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    print("Done.")

    evaluate(model, X_test_scaled, y_test, feature_names=X.columns.tolist())


if __name__ == "__main__":
    main()