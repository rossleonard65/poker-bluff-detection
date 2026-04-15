import os
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


DATASET_PATH = r"\data\tabular\hv_final.parquet"
RESULTS_PATH = r"\models\xgb"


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

    for col in X_train.columns:
        if X_train[col].isnull().any():
            median = X_train[col].median()
            X_train[col] = X_train[col].fillna(median)
            X_test[col] = X_test[col].fillna(median)

    return X_train, X_test



#### Evaluation ####

def evaluate(model, X_test, y_test):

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
    ax.set_title("Confusion Matrix - XGBoost")
    plt.tight_layout()
    os.makedirs(RESULTS_PATH, exist_ok=True)
    plt.savefig(f"{RESULTS_PATH}\confusion_matrix.png", dpi=150)
    plt.show()
    print(f"Saved: {RESULTS_PATH}\confusion_matrix_xgb.png")

    # Feature importance
    importance = pd.Series(
        model.feature_importances_,
        index=X_test.columns
    ).sort_values(ascending=False)

    print("\nTop 20 Most Important Features:")
    print(importance.head(20).round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 6))
    importance.head(20).sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Top 20 Feature Importances - XGBoost")
    ax.set_xlabel("Feature Importance Score")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}\feature_importance_xgb.png", dpi=150)
    plt.show()
    print(f"Saved: {RESULTS_PATH}\feature_importance_xgb.png")

    return auc





def main():

    df = load_data(DATASET_PATH)
    X, y = select_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    X_train, X_test = preprocess(X_train, X_test)

    # Class weight to handle 72-28 imbalance
    # scale_pos_weight = number of negative samples / number of positive samples
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"\nClass weight (scale_pos_weight): {scale_pos_weight:.3f}")

    print("\nTraining XGBoost...")
    model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50   # print progress every 50 trees
    )

    print(f"\n  Best iteration: {model.best_iteration}")
    print("Done.")

    auc = evaluate(model, X_test, y_test)

    print(f"XGBoost ROC-AUC: {auc:.4f}")



if __name__ == "__main__":
    main()