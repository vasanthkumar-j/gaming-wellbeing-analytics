from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[Note] xgboost not installed. Run 'pip install xgboost' to include XGBoost.")

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

PROJECT_PATH = Path(__file__).resolve().parent
RESULT_PATH = PROJECT_PATH / "RESULT_GRAPHS"
RESULT_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# HELPER FUNCTIONS FOR BEHAVIOURAL PATTERNS
# ==========================================

def merge_sessions(session_frame):
    ordered = session_frame[["start", "end"]].sort_values("start")
    merged = []
    for start, end in ordered.itertuples(index=False, name=None):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def compute_pattern_features(merged_intervals):
    """
    Compute exact late-night (23:00-05:00 UTC), weekend (Sat/Sun),
    and binge (>=180 min) session metrics from merged intervals.
    """
    total_minutes = 0.0
    late_night_minutes = 0.0
    weekend_minutes = 0.0
    binge_sessions = 0

    for start, end in merged_intervals:
        dur_min = (end - start).total_seconds() / 60.0
        total_minutes += dur_min
        if dur_min >= 180.0:
            binge_sessions += 1

        # Step across exact hour boundaries for accurate late-night & weekend durations
        cur = start
        while cur < end:
            next_hour = cur.floor("h") + pd.Timedelta(hours=1)
            seg_end = min(end, next_hour)
            seg_min = (seg_end - cur).total_seconds() / 60.0

            if cur.hour >= 23 or cur.hour < 5:
                late_night_minutes += seg_min
            if cur.dayofweek >= 5:  # 5 = Saturday, 6 = Sunday
                weekend_minutes += seg_min

            cur = seg_end

    late_night_ratio = late_night_minutes / total_minutes if total_minutes > 0 else 0.0
    weekend_ratio = weekend_minutes / total_minutes if total_minutes > 0 else 0.0

    return late_night_minutes, late_night_ratio, binge_sessions, weekend_ratio


# ==========================================
# 1. LOAD BASE DATASET & EXTRACT NEW FEATURES
# ==========================================

print("\n=== STEP 1: Loading Data & Extracting Behavioural Pattern Features ===")

dataset_candidates = [
    RESULT_PATH / "FINAL_VALIDATED_MODELLING_DATASET.csv",
    RESULT_PATH / "Corrected_Prediction_Dataset.csv",
]
base_dataset_path = next((p for p in dataset_candidates if p.exists()), None)
if base_dataset_path is None:
    raise FileNotFoundError("Validated modelling dataset not found in RESULT_GRAPHS.")

model_df = pd.read_csv(base_dataset_path)
print(f"Loaded base modelling dataset: {base_dataset_path.name} -> {model_df.shape}")

search_root = PROJECT_PATH / "EXTRACTED_DATA"
survey_file = next(search_root.glob("**/survey_biweekly.csv.gz"), None)
steam_file = next(search_root.glob("**/steam.csv.gz"), None)

if survey_file is None or steam_file is None:
    raise FileNotFoundError("Could not locate survey_biweekly.csv.gz and steam.csv.gz in EXTRACTED_DATA.")

survey_df = pd.read_csv(survey_file, usecols=["pid", "wave", "date"] + [f"promis_{i}" for i in range(1, 9)])
steam_df = pd.read_csv(steam_file, usecols=["pid", "approximate_session_start", "approximate_session_end"])

survey_df["date"] = pd.to_datetime(survey_df["date"], utc=True, errors="coerce")
steam_df["start"] = pd.to_datetime(steam_df["approximate_session_start"], utc=True, errors="coerce")
steam_df["end"] = pd.to_datetime(steam_df["approximate_session_end"], utc=True, errors="coerce")

promis_cols = [f"promis_{i}" for i in range(1, 9)]
survey_work = survey_df[survey_df["wave"].isin([1, 2, 3, 4, 5, 6])].dropna(subset=["pid", "date"] + promis_cols)
survey_work = survey_work.sort_values(["pid", "wave", "date"]).copy()
survey_work["previous_survey_time"] = survey_work.groupby("pid")["date"].shift(1)
survey_work["previous_wave"] = survey_work.groupby("pid")["wave"].shift(1)

intervals = survey_work[
    survey_work["previous_wave"].notna() & (survey_work["wave"] == survey_work["previous_wave"] + 1)
].copy()
intervals["target_wave"] = intervals["wave"].astype(int)
intervals["previous_wave"] = intervals["previous_wave"].astype(int)

# Match exact rows from validated modelling dataset
key_df = model_df[["pid", "previous_wave", "target_wave"]].merge(
    intervals[["pid", "previous_wave", "target_wave", "previous_survey_time", "date"]],
    on=["pid", "previous_wave", "target_wave"],
    how="left"
)

valid_pids = set(model_df["pid"].unique())
steam_clean = steam_df.dropna(subset=["pid", "start", "end"])
steam_clean = steam_clean[(steam_clean["end"] > steam_clean["start"]) & (steam_clean["pid"].isin(valid_pids))]
steam_by_pid = {pid: grp.sort_values("start") for pid, grp in steam_clean.groupby("pid")}

pattern_rows = []
for row in key_df.itertuples(index=False):
    pid = row.pid
    start_time = row.previous_survey_time
    end_time = row.date
    p_sessions = steam_by_pid.get(pid)

    if p_sessions is not None and pd.notna(start_time) and pd.notna(end_time):
        sel = p_sessions[(p_sessions["end"] > start_time) & (p_sessions["start"] < end_time)].copy()
        if not sel.empty:
            sel["start"] = sel["start"].clip(lower=start_time)
            sel["end"] = sel["end"].clip(upper=end_time)
            sel = sel[sel["end"] > sel["start"]]
            merged = merge_sessions(sel)
            ln_min, ln_ratio, binge_cnt, wknd_ratio = compute_pattern_features(merged)
        else:
            ln_min, ln_ratio, binge_cnt, wknd_ratio = 0.0, 0.0, 0, 0.0
    else:
        ln_min, ln_ratio, binge_cnt, wknd_ratio = 0.0, 0.0, 0, 0.0

    pattern_rows.append({
        "pid": pid,
        "target_wave": row.target_wave,
        "late_night_minutes": ln_min,
        "late_night_ratio": ln_ratio,
        "binge_sessions": binge_cnt,
        "weekend_ratio": wknd_ratio,
    })

pattern_df = pd.DataFrame(pattern_rows)
ext_df = model_df.merge(pattern_df, on=["pid", "target_wave"], how="inner", validate="one_to_one")
ext_path = RESULT_PATH / "IEEE_Extended_Dataset.csv"
ext_df.to_csv(ext_path, index=False)

print(f"Extended dataset saved: {ext_path.name} -> {ext_df.shape}")
print("\nNew Behavioural Pattern Features Summary:")
print(ext_df[["late_night_minutes", "late_night_ratio", "binge_sessions", "weekend_ratio"]].describe().round(3))


# ==========================================
# DEFINE FEATURE SETS & MODELS
# ==========================================

prev_only = ["previous_promis_t_score"]
basic_gaming = [
    "interval_days", "gaming_minutes", "gaming_sessions",
    "active_days", "unique_games", "avg_session_minutes", "no_gaming_activity"
]
pattern_gaming = ["late_night_minutes", "late_night_ratio", "binge_sessions", "weekend_ratio"]
extended_gaming = basic_gaming + pattern_gaming
combined_basic = prev_only + basic_gaming
combined_extended = prev_only + extended_gaming

feature_sets = {
    "Previous PROMIS Only": prev_only,
    "Basic Gaming Only": basic_gaming,
    "Extended Gaming Only": extended_gaming,
    "Previous PROMIS + Basic Gaming": combined_basic,
    "Previous PROMIS + Extended Gaming": combined_extended,
}

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random Forest": RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
    "Neural Network (MLP)": make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=RANDOM_STATE)
    ),
}

if HAS_XGB:
    models["XGBoost"] = XGBRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1
    )


# ==========================================
# 2. DATA LEAKAGE ABLATION (RANDOM VS GROUP KFOLD)
# ==========================================

print("\n=== STEP 2: Running Data Leakage Ablation (Random KFold vs GroupKFold) ===")

ablation_feature_sets = {
    "Extended Gaming Only": extended_gaming,
    "Previous PROMIS + Extended Gaming": combined_extended,
    "Previous PROMIS Only": prev_only,
}

kf_random = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
kf_group = GroupKFold(n_splits=5)

ablation_rows = []
for f_name, cols in ablation_feature_sets.items():
    X = ext_df[cols]
    y = ext_df["promis_t_score"]
    groups = ext_df["pid"]

    for m_name, template in models.items():
        for split_name, splitter in [("Random KFold (Leaky)", kf_random), ("GroupKFold (Leakage-Free)", kf_group)]:
            maes, rmses, r2s = [], [], []
            splits = splitter.split(X, y) if "Random" in split_name else splitter.split(X, y, groups)
            for tr, va in splits:
                m = clone(template)
                m.fit(X.iloc[tr], y.iloc[tr])
                pred = m.predict(X.iloc[va])
                maes.append(mean_absolute_error(y.iloc[va], pred))
                rmses.append(np.sqrt(mean_squared_error(y.iloc[va], pred)))
                r2s.append(r2_score(y.iloc[va], pred))
            ablation_rows.append({
                "Feature Set": f_name,
                "Model": m_name,
                "Validation": split_name,
                "MAE Mean": np.mean(maes),
                "RMSE Mean": np.mean(rmses),
                "R2 Mean": np.mean(r2s),
            })

ablation_df = pd.DataFrame(ablation_rows)
ablation_path = RESULT_PATH / "IEEE_Leakage_Ablation.csv"
ablation_df.to_csv(ablation_path, index=False)
print(f"Saved leakage ablation: {ablation_path.name}")
print(ablation_df[ablation_df["Feature Set"] == "Extended Gaming Only"].round(4).to_string(index=False))


# ==========================================
# 3. EXTENDED MODEL BENCHMARK (HOLDOUT + CV)
# ==========================================

print("\n=== STEP 3: Running Participant-Level Holdout & Training-Only GroupKFold Benchmark ===")

gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
tr_idx, te_idx = next(gss.split(ext_df, groups=ext_df["pid"]))
train_df = ext_df.iloc[tr_idx].copy()
test_df = ext_df.iloc[te_idx].copy()

assert set(train_df["pid"]).isdisjoint(set(test_df["pid"])), "Participant leakage detected!"

holdout_rows = []
cv_rows = []

for f_name, cols in feature_sets.items():
    X_tr, y_tr = train_df[cols], train_df["promis_t_score"]
    X_te, y_te = test_df[cols], test_df["promis_t_score"]
    g_tr = train_df["pid"]

    for m_name, template in models.items():
        # Training-only 5-fold GroupKFold CV
        c_mae, c_rmse, c_r2 = [], [], []
        for f_tr, f_va in kf_group.split(X_tr, y_tr, g_tr):
            m_cv = clone(template)
            m_cv.fit(X_tr.iloc[f_tr], y_tr.iloc[f_tr])
            p_va = m_cv.predict(X_tr.iloc[f_va])
            c_mae.append(mean_absolute_error(y_tr.iloc[f_va], p_va))
            c_rmse.append(np.sqrt(mean_squared_error(y_tr.iloc[f_va], p_va)))
            c_r2.append(r2_score(y_tr.iloc[f_va], p_va))

        cv_rows.append({
            "Feature Set": f_name, "Model": m_name,
            "CV MAE Mean": np.mean(c_mae), "CV MAE Std": np.std(c_mae),
            "CV RMSE Mean": np.mean(c_rmse), "CV R2 Mean": np.mean(c_r2)
        })

        # Untouched Holdout Evaluation
        m_full = clone(template)
        m_full.fit(X_tr, y_tr)
        p_te = m_full.predict(X_te)
        holdout_rows.append({
            "Feature Set": f_name, "Model": m_name,
            "Holdout MAE": mean_absolute_error(y_te, p_te),
            "Holdout RMSE": np.sqrt(mean_squared_error(y_te, p_te)),
            "Holdout R2": r2_score(y_te, p_te)
        })

cv_df = pd.DataFrame(cv_rows).sort_values("CV MAE Mean").reset_index(drop=True)
holdout_df = pd.DataFrame(holdout_rows).sort_values("Holdout MAE").reset_index(drop=True)

cv_df.to_csv(RESULT_PATH / "IEEE_Model_Benchmark_CV.csv", index=False)
holdout_df.to_csv(RESULT_PATH / "IEEE_Model_Benchmark_Holdout.csv", index=False)

print("\nTop 10 Holdout Results (Sorted by MAE):")
print(holdout_df.head(10).round(4).to_string(index=False))


# ==========================================
# 4. GENERATE 300-DPI IEEE FIGURES
# ==========================================

# Figure A: Leakage Ablation on Extended Gaming Only
sub = ablation_df[ablation_df["Feature Set"] == "Extended Gaming Only"]
pivot_r2 = sub.pivot(index="Model", columns="Validation", values="R2 Mean")
ax = pivot_r2.plot(kind="bar", figsize=(8, 4.5), color=["#d95f02", "#1b9e77"])
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("Impact of Participant Data Leakage (Extended Gaming Only Features)")
ax.set_ylabel("5-Fold Cross-Validation R²")
ax.set_xlabel("")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig(RESULT_PATH / "IEEE_Leakage_Ablation_Chart.png", dpi=300)
plt.close()

# Figure B: Holdout MAE across Feature Sets & Models
pivot_mae = holdout_df.pivot(index="Model", columns="Feature Set", values="Holdout MAE")[
    ["Previous PROMIS Only", "Previous PROMIS + Basic Gaming", "Previous PROMIS + Extended Gaming", "Extended Gaming Only"]
]
ax = pivot_mae.plot(kind="bar", figsize=(10, 5))
ax.set_title("Held-Out Test MAE Across Models and Feature Configurations")
ax.set_ylabel("Holdout MAE (Lower is Better)")
ax.set_xlabel("")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Feature Set", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(RESULT_PATH / "IEEE_Model_Benchmark_Chart.png", dpi=300)
plt.close()

print("\nALL IEEE EXPERIMENTS COMPLETED SUCCESSFULLY!")
print("Files saved in RESULT_GRAPHS/:")
print(" - IEEE_Extended_Dataset.csv")
print(" - IEEE_Leakage_Ablation.csv")
print(" - IEEE_Model_Benchmark_CV.csv")
print(" - IEEE_Model_Benchmark_Holdout.csv")
print(" - IEEE_Leakage_Ablation_Chart.png")
print(" - IEEE_Model_Benchmark_Chart.png")