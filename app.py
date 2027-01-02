import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# PAGE CONFIGURATION AND STYLE
# ------------------------------------------------------------
st.set_page_config(
    page_title="Career Progression & Retention Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #C7D6E6 !important;
    }
    [data-testid="stSidebar"] { background-color: #172554; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    h1, h2, h3 { color: #172554; font-weight: 750; }
    [data-testid="stMetric"] {
        background: #FFFFFF; padding: 16px; border-radius: 12px;
        border: 1px solid #D7E0EA; box-shadow: 0 2px 8px rgba(15,23,42,.05);
    }
    [data-testid="stMetricValue"] { color: #1D4ED8; font-weight: 750; }
    .small-note { color: #334155; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_FILE = "Palo Alto Networks (1).csv"
REQUIRED_COLUMNS = [
    "Age", "Attrition", "Department", "JobRole", "JobSatisfaction",
    "EnvironmentSatisfaction", "RelationshipSatisfaction", "JobInvolvement",
    "WorkLifeBalance", "TrainingTimesLastYear", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]

# ------------------------------------------------------------
# DATA LOADING AND FEATURE ENGINEERING
# ------------------------------------------------------------
@st.cache_data(show_spinner="Loading employee dataset...")
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def normalise_attrition(series: pd.Series) -> pd.Series:
    """Return Attrition as 0=Stayed and 1=Left."""
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        return values.map({0: 0, 1: 1})
    mapping = {
        "yes": 1, "y": 1, "left": 1, "1": 1,
        "no": 0, "n": 0, "stayed": 0, "0": 0,
    }
    return series.astype(str).str.strip().str.lower().map(mapping)


def add_career_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create the four assignment-specified career progression features."""
    result = data.copy()
    numeric_columns = [
        "Age", "JobSatisfaction", "EnvironmentSatisfaction",
        "RelationshipSatisfaction", "JobInvolvement", "WorkLifeBalance",
        "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "YearsWithCurrManager",
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    tenure = result["YearsAtCompany"].replace(0, np.nan)
    result["PromotionGapRatio"] = result["YearsSinceLastPromotion"] / tenure
    result["RoleStagnationIndex"] = result["YearsInCurrentRole"] / tenure
    result["TrainingIntensityScore"] = result["TrainingTimesLastYear"] / tenure
    result["ManagerStabilityIndicator"] = result["YearsWithCurrManager"] / tenure
    # Complementary proxy: share of company tenure spent outside the current role.
    # This is not a count of role changes or a direct measure of career velocity.
    result["RoleMovementProxy"] = (1 - result["RoleStagnationIndex"]).clip(0, 1)

    engagement_columns = [
        "JobSatisfaction", "EnvironmentSatisfaction",
        "RelationshipSatisfaction", "JobInvolvement", "WorkLifeBalance",
    ]
    result["EngagementScore"] = result[engagement_columns].mean(axis=1)

    result["CareerStage"] = pd.cut(
        result["YearsAtCompany"],
        bins=[-np.inf, 2, 5, 10, np.inf],
        labels=["Early Career (0–2)", "Developing (3–5)",
                "Established (6–10)", "Long Tenure (11+)"],
    ).astype("object")
    return result


def percentile_rank(series: pd.Series, higher_is_worse: bool = True) -> pd.Series:
    ranks = series.rank(pct=True, method="average")
    if not higher_is_worse:
        ranks = 1 - ranks
    return ranks.fillna(0.5).clip(0, 1)


def add_promotion_and_training_scores(data: pd.DataFrame) -> pd.DataFrame:
    """Create transparent rule-based indicators, not attrition probabilities."""
    result = data.copy()
    pg = percentile_rank(result["PromotionGapRatio"])
    stagnation = percentile_rank(result["RoleStagnationIndex"])
    low_training = percentile_rank(result["TrainingIntensityScore"], higher_is_worse=False)
    manager_instability = percentile_rank(
        result["ManagerStabilityIndicator"], higher_is_worse=False
    )

    # Individual career-stagnation signal (0-100), before cluster adjustment.
    result["IndividualCareerStagnationScore"] = (
        0.35 * pg + 0.30 * stagnation + 0.20 * low_training
        + 0.15 * manager_instability
    ) * 100

    result["TrainingNeedScore"] = (
        0.50 * low_training + 0.25 * pg + 0.25 * stagnation
    ) * 100
    result["TrainingNeedIndicator"] = pd.cut(
        result["TrainingNeedScore"],
        bins=[-0.01, 33.33, 66.67, 100.01],
        labels=["Low", "Moderate", "High"],
    ).astype("object")
    return result


@st.cache_data(show_spinner="Preparing career features and clustering models...")
def build_analytics(raw_data: pd.DataFrame):
    """Encode roles/departments, cap extreme values, compare clustering methods."""
    data = add_career_features(raw_data)
    data = add_promotion_and_training_scores(data)

    numerical_features = [
        "PromotionGapRatio", "RoleStagnationIndex", "TrainingIntensityScore",
        "ManagerStabilityIndicator", "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "TrainingTimesLastYear", "YearsWithCurrManager",
    ]
    categorical_features = ["Department", "JobRole"]

    numeric = data[numerical_features].replace([np.inf, -np.inf], np.nan).copy()
    outlier_counts = {}
    outlier_rows = pd.Series(False, index=data.index)
    # The assignment describes late-career edge cases. Apply IQR detection only to
    # the four direct tenure/history fields, not bounded satisfaction or training-count data.
    outlier_check_features = [
        "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "YearsWithCurrManager",
    ]

    # IQR outliers are excluded from model fitting only. Their source records remain
    # in the dashboard and receive a K-Means assignment from the fitted model.
    for column in outlier_check_features:
        q1 = numeric[column].quantile(0.25)
        q3 = numeric[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            lower, upper = numeric[column].min(), numeric[column].max()
        else:
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = (numeric[column] < lower) | (numeric[column] > upper)
        outlier_counts[column] = int(flagged.sum())
        outlier_rows = outlier_rows | flagged.fillna(False)

    inlier_mask = ~outlier_rows
    if int(inlier_mask.sum()) < 10:
        # In small or unusually sparse data, avoid removing most records from training.
        inlier_mask[:] = True
        outlier_rows[:] = False

    numeric_imputer = SimpleImputer(strategy="median")
    numeric_train = numeric_imputer.fit_transform(numeric.loc[inlier_mask])
    numeric_all = numeric_imputer.transform(numeric)

    categorical = data[categorical_features].copy()
    for column in categorical_features:
        categorical[column] = categorical[column].fillna("Unknown").astype(str)
    categorical_encoded = pd.get_dummies(
        categorical, columns=categorical_features, prefix=categorical_features,
        dtype=float,
    )

    encoded_train = categorical_encoded.loc[inlier_mask]

    # Standardize numeric career features. Keep one-hot category flags at a
    # deliberately smaller weight so Department/JobRole inform, but do not
    # dominate, the career-trajectory clustering distances.
    scaler = StandardScaler()
    numeric_scaled_train = scaler.fit_transform(numeric_train)
    numeric_scaled_all = scaler.transform(numeric_all)
    category_weight = 0.35
    scaled_train = np.column_stack([
        numeric_scaled_train, encoded_train.to_numpy() * category_weight
    ])
    scaled_all = np.column_stack([
        numeric_scaled_all, categorical_encoded.to_numpy() * category_weight
    ])

    n_rows = len(data)
    n_train = int(inlier_mask.sum())
    if n_train < 3:
        raise ValueError("At least three inlier employee records are required for clustering.")

    # Compare K-Means cluster counts 2–5 (bounded by inlier sample size).
    candidate_ks = list(range(2, min(6, n_train)))
    kmeans_results = []
    best_k = 2
    best_score = -1
    for k in candidate_ks:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_train)
        if len(np.unique(labels)) > 1:
            score = silhouette_score(
                scaled_train, labels,
                sample_size=min(1000, n_train), random_state=42,
            )
        else:
            score = -1
        kmeans_results.append({
            "Clustering Method": "K-Means",
            "Clusters": k,
            "Silhouette Score": round(float(score), 4),
            "Inertia": round(float(model.inertia_), 2),
        })
        if score > best_score:
            best_score, best_k = score, k

    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    final_kmeans.fit(scaled_train)
    data["CareerCluster"] = final_kmeans.predict(scaled_all)

    # Hierarchical validation is performed on the same inlier training population.
    hierarchical = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    hierarchical_labels = hierarchical.fit_predict(scaled_train)
    hierarchical_score = silhouette_score(
        scaled_train, hierarchical_labels,
        sample_size=min(1000, n_train), random_state=42,
    )
    comparison = pd.DataFrame(kmeans_results)
    comparison = pd.concat([
        comparison,
        pd.DataFrame([{
            "Clustering Method": "Hierarchical validation",
            "Clusters": best_k,
            "Silhouette Score": round(float(hierarchical_score), 4),
            "Inertia": np.nan,
        }]),
    ], ignore_index=True)

    # Hierarchical labels are only available for model-fitting inliers; -1 marks
    # records excluded from hierarchical validation, not an employee category.
    data["HierarchicalCluster"] = -1
    data.loc[inlier_mask, "HierarchicalCluster"] = hierarchical_labels

    # Combine individual stagnation signal with the mean signal of the employee's K-Means cluster.
    cluster_mean_score = data.groupby("CareerCluster")[
        "IndividualCareerStagnationScore"
    ].transform("mean")
    data["PromotionGapScore"] = (
        0.80 * data["IndividualCareerStagnationScore"]
        + 0.20 * cluster_mean_score
    ).clip(0, 100)
    data["PromotionGapRisk"] = pd.cut(
        data["PromotionGapScore"],
        bins=[-0.01, 33.33, 66.67, 100.01],
        labels=["Low", "Medium", "High"],
    ).astype("object")

    # Career profile labels are descriptive rules based on cluster averages, not model targets.
    overall_gap = data["PromotionGapRatio"].median()
    overall_role = data["RoleStagnationIndex"].median()
    overall_training = data["TrainingIntensityScore"].median()
    overall_tenure = data["YearsAtCompany"].median()
    overall_manager = data["ManagerStabilityIndicator"].median()

    profiles = data.groupby("CareerCluster").agg(
        EmployeeCount=("CareerCluster", "size"),
        AvgYearsAtCompany=("YearsAtCompany", "mean"),
        AvgPromotionGapRatio=("PromotionGapRatio", "mean"),
        AvgRoleStagnation=("RoleStagnationIndex", "mean"),
        AvgTrainingIntensity=("TrainingIntensityScore", "mean"),
        AvgManagerStability=("ManagerStabilityIndicator", "mean"),
        AvgPromotionGapScore=("PromotionGapScore", "mean"),
        AttritionRate=("Attrition", "mean"),
    )
    profiles["AttritionRate"] *= 100

    profile_labels = {}
    early_tenure_cutoff = data["YearsAtCompany"].quantile(0.25)
    high_stagnation_cutoff = data["RoleStagnationIndex"].quantile(0.75)
    high_gap_cutoff = data["PromotionGapScore"].quantile(0.75)
    for cluster_id, row in profiles.iterrows():
        # Labels describe observed cluster averages; they are not model targets.
        if (row["AvgPromotionGapScore"] >= high_gap_cutoff
                and row["AvgRoleStagnation"] >= high_stagnation_cutoff
                and row["AvgTrainingIntensity"] <= overall_training):
            label = "High-Risk Stagnation Profile"
        elif (row["AvgYearsAtCompany"] <= early_tenure_cutoff
              and row["AvgRoleStagnation"] < overall_role
              and row["AvgTrainingIntensity"] >= data["TrainingIntensityScore"].quantile(0.75)):
            label = "Early-Career Explorers"
        elif (row["AvgYearsAtCompany"] >= data["YearsAtCompany"].quantile(0.75)
              and row["AvgManagerStability"] >= overall_manager
              and row["AvgPromotionGapRatio"] >= overall_gap):
            label = "Stable Long-Term Contributors (Promotion Review)"
        elif (row["AvgPromotionGapRatio"] >= overall_gap
              and row["AvgRoleStagnation"] >= overall_role):
            label = "Promotion-Stalled Employees"
        else:
            label = "Mixed Career Profile"
        profile_labels[cluster_id] = label

    data["CareerProfile"] = data["CareerCluster"].map(profile_labels)
    profiles["CareerProfile"] = profiles.index.map(profile_labels)
    profiles = profiles.reset_index()

    # Retention Opportunity Index: career-development priority for retained employees,
    # not an attrition probability. Satisfaction is used as an engagement proxy.
    engagement_median = data["EngagementScore"].median()
    engagement_percentile = percentile_rank(data["EngagementScore"])
    data["RetentionOpportunityIndex"] = (
        0.70 * data["PromotionGapScore"]
        + 0.30 * engagement_percentile * 100
    ).clip(0, 100)
    stagnation_cutoff = data["RetentionOpportunityIndex"].quantile(0.70)
    data["RetentionOpportunityCandidate"] = (
        (data["Attrition"] == 0)
        & (data["EngagementScore"] >= engagement_median)
        & (data["PromotionGapRisk"].isin(["Medium", "High"]))
        & (data["RetentionOpportunityIndex"] >= stagnation_cutoff)
    )

    # A retained employee with low recent training and above-median stagnation is flagged for review.
    training_cutoff = data["TrainingTimesLastYear"].median()
    data["TrainingNeedFlag"] = (
        (data["TrainingTimesLastYear"] < training_cutoff)
        & (
            (data["PromotionGapRatio"] >= overall_gap)
            | (data["RoleStagnationIndex"] >= overall_role)
        )
    )

    outlier_summary = pd.DataFrame({
        "Feature": list(outlier_counts.keys()) + ["Records excluded from model fitting"],
        "Outlier Values / Records": list(outlier_counts.values()) + [int(outlier_rows.sum())],
    })
    return data, profiles, comparison, outlier_summary, best_k, best_score, hierarchical_score


# ------------------------------------------------------------
# LOAD AND VALIDATE SOURCE DATA
# ------------------------------------------------------------
st.title("Career Progression & Promotion Gap Analysis for Retention Optimization")
st.caption("Palo Alto Networks | Career Path Intelligence | Workforce Retention Analytics")
st.write(
    "A workforce analytics application that explores promotion stagnation, role progression, "
    "training participation and managerial continuity to highlight potential career-development opportunities."
)
st.info("Dataset limitation: the source contains promotion recency and current-role tenure, but not full promotion counts or historical role-change events. Those topics are represented only by clearly labelled proxies, not direct measurements.")

try:
    raw_df = load_data(DATA_FILE)
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_FILE}. Keep the CSV file in the same folder as app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

missing_columns = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
if missing_columns:
    st.error("The dataset is missing required columns: " + ", ".join(missing_columns))
    st.stop()

raw_df["Attrition"] = normalise_attrition(raw_df["Attrition"])
raw_df = raw_df.dropna(subset=["Attrition"]).copy()
raw_df["Attrition"] = raw_df["Attrition"].astype(int)
# The supplied dataset has no EmployeeID. This row reference is only a traceable
# dataset-row number, not a real employee identifier or personally identifying field.
raw_df["DatasetRecord"] = np.arange(1, len(raw_df) + 1)

try:
    analysis_df, cluster_profiles, cluster_comparison, outlier_summary, best_k, best_score, hierarchical_score = build_analytics(raw_df)
except Exception as exc:
    st.error(f"The analysis could not be prepared: {exc}")
    st.exception(exc)
    st.stop()

# ------------------------------------------------------------
# SIDEBAR FILTERS — ALL FILTERS START UNSELECTED
# ------------------------------------------------------------
st.sidebar.title("Workforce Intelligence")
st.sidebar.caption(
    "Nothing is selected automatically. Choose each filter yourself to display results."
)

all_departments = sorted(analysis_df["Department"].dropna().astype(str).unique())
all_roles = sorted(analysis_df["JobRole"].dropna().astype(str).unique())
all_stages = [
    "Early Career (0–2)", "Developing (3–5)",
    "Established (6–10)", "Long Tenure (11+)",
]
all_career_profiles = sorted(analysis_df["CareerProfile"].dropna().astype(str).unique())

selected_departments = st.sidebar.multiselect(
    "Department",
    options=all_departments,
    default=[],
    key="manual_department_selection_v3",
    help="Select one or more departments. None are selected automatically.",
)
selected_roles = st.sidebar.multiselect(
    "Job Role",
    options=all_roles,
    default=[],
    key="manual_job_role_selection_v3",
    help="Select one or more job roles. None are selected automatically.",
)
selected_stages = st.sidebar.multiselect(
    "Career Stage",
    options=all_stages,
    default=[],
    key="manual_career_stage_selection_v3",
    help="Select one or more career stages. None are selected automatically.",
)
selected_career_profiles = st.sidebar.multiselect(
    "Career Cluster / Profile",
    options=all_career_profiles,
    default=[],
    key="manual_career_profile_selection_v3",
    help="Select the career profile(s) to explore. None are selected automatically.",
)
selected_statuses = st.sidebar.multiselect(
    "Employee Status",
    options=["Stayed", "Left"],
    default=[],
    key="manual_employee_status_selection_v3",
    help="Select Stayed, Left, or both. No status is preselected.",
)

apply_promotion_threshold = st.sidebar.checkbox(
    "Apply minimum promotion-gap threshold",
    value=False,
    key="enable_promotion_threshold_v3",
)
if apply_promotion_threshold:
    max_promotion_gap = int(max(1, np.nan_to_num(
        analysis_df["YearsSinceLastPromotion"].max(), nan=1
    )))
    promotion_threshold = st.sidebar.slider(
        "Minimum years since last promotion",
        min_value=0,
        max_value=min(max_promotion_gap, 40),
        value=0,
        step=1,
        key="manual_promotion_threshold_v3",
    )
else:
    promotion_threshold = None
    st.sidebar.caption("Promotion-gap threshold is inactive until you enable it.")

# Do not show combined KPIs or analyses until each required filter has been
# deliberately selected by the user. This prevents the app from silently
# displaying all departments, roles, stages, clusters, or employee statuses.
required_filter_selections = {
    "Department": selected_departments,
    "Job Role": selected_roles,
    "Career Stage": selected_stages,
    "Career Cluster / Profile": selected_career_profiles,
    "Employee Status": selected_statuses,
}
missing_filter_selections = [
    name for name, values in required_filter_selections.items() if not values
]
filters_complete = len(missing_filter_selections) == 0

if filters_complete:
    filtered_df = analysis_df[
        analysis_df["Department"].astype(str).isin(selected_departments)
        & analysis_df["JobRole"].astype(str).isin(selected_roles)
        & analysis_df["CareerStage"].isin(selected_stages)
        & analysis_df["CareerProfile"].isin(selected_career_profiles)
        & analysis_df["Attrition"].map({0: "Stayed", 1: "Left"}).isin(selected_statuses)
    ].copy()
    if promotion_threshold is not None:
        filtered_df = filtered_df[
            filtered_df["YearsSinceLastPromotion"] >= promotion_threshold
        ]
else:
    filtered_df = analysis_df.iloc[0:0].copy()

st.sidebar.divider()
st.sidebar.caption(
    "All filter groups above require manual selection. The promotion-gap slider is optional."
)
st.sidebar.caption(
    "Scoring indicators are rule-based development-priority signals, not predictions of resignation."
)

# ------------------------------------------------------------
# TOP-LEVEL KPIS
# ------------------------------------------------------------
st.subheader("Workforce Performance Overview")
if not filters_complete:
    st.info(
        "The dashboard starts with no filters selected. Please select at least one option "
        "for each required sidebar filter: " + ", ".join(missing_filter_selections) + ". "
        "KPIs and analysis will appear after all five filter groups have been selected."
    )
elif filtered_df.empty:
    st.warning("No employees match your selections. Adjust one or more sidebar filters.")
else:
    total = len(filtered_df)
    left = int(filtered_df["Attrition"].sum())
    retained = total - left
    attrition_rate = left / total * 100 if total else 0
    avg_age = filtered_df["Age"].mean()
    avg_promo_score = filtered_df["PromotionGapScore"].mean()
    retention_opportunities = int(filtered_df["RetentionOpportunityCandidate"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Employees", f"{total:,}")
    k2.metric("Employees Left", f"{left:,}")
    k3.metric("Attrition Rate", f"{attrition_rate:.2f}%")
    k4.metric("Average Age", f"{avg_age:.1f} years")
    k5.metric("Retention Opportunities", f"{retention_opportunities:,}")

st.divider()

# ------------------------------------------------------------
# PAGE NAVIGATION
# ------------------------------------------------------------
page = st.sidebar.radio(
    "Dashboard Modules",
    [
        "Overview", "Attrition Analysis", "Promotion Gap Monitor",
        "Career Growth Features", "Career Path Clustering",
        "Retention Opportunity", "Managerial Insights", "Department Analysis",
    ],
)

if page == "Overview":
    st.header("Workforce and Career Progression Overview")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters.")
    else:
        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Employee Attrition")
            attr_counts = filtered_df["Attrition"].map({0: "Stayed", 1: "Left"}).value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(attr_counts.index, attr_counts.values, color=["#2A9D8F" if x == "Stayed" else "#E76F51" for x in attr_counts.index])
            ax.set_ylabel("Employees")
            ax.set_title("Stayed vs Left")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with right_col:
            st.subheader("Career Profile Distribution")
            profile_counts = filtered_df["CareerProfile"].value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(profile_counts.index, profile_counts.values, color="#4776A8")
            ax.set_xlabel("Employees")
            ax.set_title("Employees by Career Profile")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.subheader("Dataset Quality and Preprocessing")
        q1, q2, q3 = st.columns(3)
        q1.metric("Rows", f"{len(raw_df):,}")
        q2.metric("Columns", f"{raw_df.shape[1]}")
        q3.metric("Duplicate Rows", f"{int(raw_df.duplicated().sum()):,}")
        st.caption("Numerical clustering inputs were median-imputed and standardised. Department and JobRole were one-hot encoded. Extreme tenure-history records identified with IQR bounds were excluded from model fitting but retained in the dashboard and assigned to the fitted K-Means model.")
        with st.expander("View outlier handling summary"):
            st.dataframe(outlier_summary, use_container_width=True)

        st.subheader("Assignment KPIs")
        manager_corr = analysis_df["ManagerStabilityIndicator"].corr(
            analysis_df["Attrition"], method="spearman"
        )
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Career Clusters", f"{filtered_df['CareerCluster'].nunique()}")
        a2.metric("Average Promotion Gap Score", f"{filtered_df['PromotionGapScore'].mean():.1f}/100")
        a3.metric("Average Retention Opportunity Index", f"{filtered_df['RetentionOpportunityIndex'].mean():.1f}/100")
        a4.metric("Training Review Flags", f"{int(filtered_df['TrainingNeedFlag'].sum()):,}")
        a5.metric("Manager Stability Association", f"{manager_corr:.2f}" if pd.notna(manager_corr) else "N/A")
        st.caption("The manager association is descriptive; it does not show causal manager impact. Promotion and retention scores are prioritisation heuristics, not probabilities.")

        st.subheader("Key Career Indicators")
        indicator_cols = [
            "PromotionGapRatio", "RoleStagnationIndex", "TrainingIntensityScore",
            "ManagerStabilityIndicator", "PromotionGapScore", "TrainingNeedScore",
        ]
        st.dataframe(filtered_df[indicator_cols].describe().round(2), use_container_width=True)

elif page == "Attrition Analysis":
    st.header("Employee Attrition Analysis")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters.")
    else:
        counts = filtered_df["Attrition"].value_counts().reindex([0, 1], fill_value=0)
        c1, c2 = st.columns(2)
        c1.metric("Stayed", f"{counts.loc[0]:,}")
        c2.metric("Left", f"{counts.loc[1]:,}")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(["Stayed", "Left"], counts.values, color=["#2A9D8F", "#E76F51"])
        ax.set_ylabel("Number of employees")
        ax.set_title("Employee Attrition Distribution")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.subheader("Attrition by Career Stage")
        stage_summary = filtered_df.groupby("CareerStage", observed=False).agg(
            Employees=("Attrition", "size"),
            Left=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean"),
        )
        stage_summary["AttritionRate"] *= 100
        st.dataframe(stage_summary.round(2), use_container_width=True)

        st.subheader("Attrition by Job Role")
        role_summary = filtered_df.groupby("JobRole").agg(
            Employees=("Attrition", "size"),
            Left=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean"),
        ).sort_values("AttritionRate", ascending=False)
        role_summary["AttritionRate"] *= 100
        st.dataframe(role_summary.round(2), use_container_width=True)

elif page == "Promotion Gap Monitor":
    st.header("Promotion Gap Monitor")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters.")
    else:
        st.markdown("Compare promotion history with employee attrition. These are associations, not proof of causation.")
        gap = filtered_df.groupby("Attrition").agg(
            Employees=("YearsSinceLastPromotion", "size"),
            AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
            MedianYearsSincePromotion=("YearsSinceLastPromotion", "median"),
            AvgPromotionGapRatio=("PromotionGapRatio", "mean"),
        )
        gap.index = ["Stayed" if i == 0 else "Left" for i in gap.index]
        st.dataframe(gap.round(2), use_container_width=True)

        gap_groups = filtered_df.copy()
        gap_groups["PromotionGapGroup"] = pd.cut(
            gap_groups["YearsSinceLastPromotion"],
            bins=[-1, 1, 3, 5, np.inf],
            labels=["0–1 years", "2–3 years", "4–5 years", "More than 5 years"],
        )
        summary = gap_groups.groupby("PromotionGapGroup", observed=False).agg(
            Employees=("Attrition", "size"),
            EmployeesLeft=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean"),
            AvgPromotionGapScore=("PromotionGapScore", "mean"),
        )
        summary["AttritionRate"] *= 100
        st.subheader("Attrition and Score by Promotion Gap")
        st.dataframe(summary.round(2), use_container_width=True)

        risk_summary = filtered_df.groupby("PromotionGapRisk", observed=False).agg(
            Employees=("Attrition", "size"),
            AvgScore=("PromotionGapScore", "mean"),
            AttritionRate=("Attrition", "mean"),
        )
        risk_summary["AttritionRate"] *= 100
        st.subheader("Rule-Based Promotion Gap Risk Bands")
        st.dataframe(risk_summary.round(2), use_container_width=True)
        st.caption("Low/Medium/High bands are percentile-based career stagnation indicators, not validated attrition probabilities.")

        st.subheader("High Promotion-Gap Records for Review")
        high_gap_records = filtered_df[filtered_df["PromotionGapRisk"] == "High"].copy()
        st.metric("Records in High Promotion-Gap Band", f"{len(high_gap_records):,}")
        if not high_gap_records.empty:
            high_gap_display = high_gap_records.sort_values("PromotionGapScore", ascending=False)[[
                "DatasetRecord", "Department", "JobRole", "CareerStage",
                "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
                "PromotionGapRatio", "RoleStagnationIndex", "PromotionGapScore",
                "CareerProfile", "Attrition",
            ]].rename(columns={"Attrition": "Historical Attrition (1=Left)"})
            st.dataframe(high_gap_display.head(100).round(2), use_container_width=True)
            st.caption("DatasetRecord is the row number in the supplied CSV, not an EmployeeID. Showing up to 100 records, ordered by the rule-based score.")
        else:
            st.info("No records are in the High promotion-gap band under the current filters.")

        st.subheader("Role-Level Stagnation Insights")
        role_stagnation = filtered_df.groupby(["Department", "JobRole"]).agg(
            Employees=("RoleStagnationIndex", "size"),
            AvgRoleStagnation=("RoleStagnationIndex", "mean"),
            AvgYearsInCurrentRole=("YearsInCurrentRole", "mean"),
            AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
            HighGapRecords=("PromotionGapRisk", lambda x: int((x == "High").sum())),
            AttritionRate=("Attrition", "mean"),
        )
        role_stagnation["AttritionRate"] *= 100
        st.dataframe(role_stagnation.sort_values("AvgRoleStagnation", ascending=False).round(2), use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(summary.index.astype(str), summary["AttritionRate"], color="#4776A8")
        ax.set_ylabel("Attrition rate (%)")
        ax.set_xlabel("Years since last promotion")
        ax.set_title("Attrition Rate Across Promotion Gap Groups")
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

elif page == "Career Growth Features":
    st.header("Career Growth Feature Engineering")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters.")
    else:
        definitions = pd.DataFrame([
            ["Promotion Gap Ratio", "YearsSinceLastPromotion / YearsAtCompany", "Relative time since last promotion"],
            ["Role Stagnation Index", "YearsInCurrentRole / YearsAtCompany", "Share of company tenure in current role"],
            ["Training Intensity Score", "TrainingTimesLastYear / YearsAtCompany", "Training count relative to tenure"],
            ["Manager Stability Indicator", "YearsWithCurrManager / YearsAtCompany", "Share of company tenure with current manager"],
            ["Role Movement Proxy", "1 − RoleStagnationIndex (bounded 0–1)", "Approximate share of tenure outside current role; not a count of role changes"],
        ], columns=["Feature", "Formula", "Interpretation"])
        st.subheader("Career Features and Supporting Proxy")
        st.dataframe(definitions, use_container_width=True)
        st.caption("For employees with zero years at the company, tenure-based ratios are undefined and are imputed only for clustering inputs. The source dataset does not contain total promotion counts or a full role-history timeline. Promotion frequency and role-change velocity therefore cannot be measured directly; the ratios shown are transparent proxies only.")

        feature_cols = ["PromotionGapRatio", "RoleStagnationIndex", "TrainingIntensityScore", "ManagerStabilityIndicator", "RoleMovementProxy"]
        st.subheader("Feature Summary")
        st.dataframe(filtered_df[feature_cols].describe().round(3), use_container_width=True)

        corr_cols = feature_cols + ["Attrition"]
        st.subheader("Career Features and Attrition Association")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(filtered_df[corr_cols].corr(numeric_only=True), annot=True, cmap="Blues", fmt=".2f", ax=ax)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Correlation describes association only; it does not establish that a career feature causes attrition.")

elif page == "Career Path Clustering":
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters. Adjust the filters in the sidebar.")
    else:
        st.header("Career Path Clustering and Validation")
        st.markdown("K-Means is the primary clustering method. Hierarchical (Agglomerative) clustering is used as a validation comparison.")
        st.metric("Selected K-Means cluster count", best_k)
        st.write(f"K-Means silhouette score: **{best_score:.3f}**  |  Hierarchical silhouette score: **{hierarchical_score:.3f}**")
        st.caption("Model selection and validation scores are calculated on records within the IQR bounds for YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion and YearsWithCurrManager. Outlier records remain visible in dashboard summaries and receive K-Means assignments.")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("K-Means Model Comparison")
            st.dataframe(cluster_comparison, use_container_width=True)
        with c2:
            st.subheader("Career Cluster Profiles")
            profile_display = cluster_profiles[
                cluster_profiles["CareerProfile"].isin(selected_career_profiles)
            ][[
                "CareerCluster", "CareerProfile", "EmployeeCount", "AvgYearsAtCompany",
                "AvgPromotionGapRatio", "AvgRoleStagnation", "AvgTrainingIntensity",
                "AvgManagerStability", "AvgPromotionGapScore", "AttritionRate",
            ]].copy()
            st.dataframe(profile_display.round(2), use_container_width=True)

        st.subheader("Cluster Distribution")
        cluster_counts = filtered_df["CareerProfile"].value_counts()
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(cluster_counts.index, cluster_counts.values, color="#4776A8")
        ax.set_xlabel("Employees")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.subheader("Cluster Explorer — Manually Selected Profiles")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            data=filtered_df, x="PromotionGapRatio", y="RoleStagnationIndex",
            hue="CareerProfile", style="CareerProfile", alpha=.7, ax=ax,
        )
        ax.set_title("Promotion Gap Ratio vs Role Stagnation")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Cluster names are descriptive labels generated from cluster averages. Cluster numbers are algorithm IDs, not employee performance rankings.")

elif page == "Retention Opportunity":
    st.header("Retention Opportunity and Development Planning")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters.")
    else:
        st.markdown("This panel highlights records for employees who stayed in the historical dataset, have engagement scores at or above the dataset median, and show medium/high career-stagnation signals. The index combines the Promotion Gap Score with an engagement percentile to indicate potential development-intervention priority.")
        candidates = filtered_df[filtered_df["RetentionOpportunityCandidate"]].copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Potential Opportunity Cases", f"{len(candidates):,}")
        c2.metric("Median Engagement Score", f"{analysis_df['EngagementScore'].median():.2f}")
        c3.metric("70th Percentile Priority Threshold", f"{analysis_df['RetentionOpportunityIndex'].quantile(.70):.1f}")

        if candidates.empty:
            st.info("No records meet the current retention-opportunity rules under these filters.")
        else:
            summary = candidates.groupby(["Department", "JobRole"]).agg(
                PotentialCases=("RetentionOpportunityCandidate", "size"),
                AvgOpportunityIndex=("RetentionOpportunityIndex", "mean"),
                AvgPromotionGapRatio=("PromotionGapRatio", "mean"),
                AvgRoleStagnation=("RoleStagnationIndex", "mean"),
                AvgTrainingIntensity=("TrainingIntensityScore", "mean"),
            ).sort_values("PotentialCases", ascending=False)
            st.subheader("Development Opportunity Summary by Department and Role")
            st.dataframe(summary.round(2), use_container_width=True)

            st.subheader("Retention Opportunity Records")
            candidate_display = candidates.sort_values("RetentionOpportunityIndex", ascending=False)[[
                "DatasetRecord", "Department", "JobRole", "CareerStage", "EngagementScore",
                "PromotionGapRisk", "PromotionGapScore", "RetentionOpportunityIndex",
                "TrainingNeedIndicator", "ManagerStabilityIndicator",
            ]]
            st.dataframe(candidate_display.head(100).round(2), use_container_width=True)
            st.caption("DatasetRecord is a source-row reference only. This historical dataset contains no employee names or employee IDs. These are retrospective development-opportunity candidates, not a live employee watchlist.")

            st.subheader("Training Need Indicator Distribution")
            training_distribution = filtered_df["TrainingNeedIndicator"].value_counts().reindex(
                ["Low", "Moderate", "High"], fill_value=0
            )
            st.dataframe(training_distribution.rename("Employees").to_frame(), use_container_width=True)

            st.subheader("Suggested Development Actions")
            st.markdown(
                "- **Career discussion:** review role expectations and employee career interests.\n"
                "- **Promotion review:** check whether promotion criteria and timelines are clear.\n"
                "- **Training plan:** discuss relevant learning opportunities where training need is flagged.\n"
                "- **Manager check-in:** review continuity of manager support and feedback."
            )
        st.warning("The Retention Opportunity Index is a rule-based development-priority indicator, not an attrition probability. 'Stayed' is the observed historical dataset label, not a forecast of future retention. Results are not a live list of current employees.")
elif page == "Managerial Insights":
    st.header("Managerial Continuity and Team Insights")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    else:
        st.markdown("Manager Stability Indicator = YearsWithCurrManager / YearsAtCompany. A higher value means a larger share of company tenure has been spent with the current manager. It does not measure manager quality.")
        valid_manager = filtered_df.dropna(subset=["ManagerStabilityIndicator"]).copy()
        if valid_manager.empty:
            st.info("No valid manager-tenure observations match these filters.")
        else:
            manager_band_count = min(4, len(valid_manager))
            if manager_band_count >= 2:
                manager_labels = ["Q1 - Lower continuity", "Q2", "Q3", "Q4 - Higher continuity"][:manager_band_count]
                valid_manager["ManagerStabilityBand"] = pd.qcut(
                    valid_manager["ManagerStabilityIndicator"].rank(method="first"),
                    q=manager_band_count,
                    labels=manager_labels,
                )
            else:
                valid_manager["ManagerStabilityBand"] = "Single observed band"
            manager_summary = valid_manager.groupby("ManagerStabilityBand", observed=False).agg(
                Employees=("Attrition", "size"),
                AvgManagerStability=("ManagerStabilityIndicator", "mean"),
                AvgYearsWithManager=("YearsWithCurrManager", "mean"),
                AttritionRate=("Attrition", "mean"),
                AvgPromotionGap=("YearsSinceLastPromotion", "mean"),
                AvgPromotionGapRatio=("PromotionGapRatio", "mean"),
                AvgRoleStagnation=("RoleStagnationIndex", "mean"),
            )
            manager_summary["AttritionRate"] *= 100
            st.subheader("Manager Continuity Bands")
            st.dataframe(manager_summary.round(2), use_container_width=True)

            st.subheader("Manager Stability by Department")
            dept_manager = valid_manager.groupby("Department").agg(
                Employees=("Attrition", "size"),
                AvgManagerStability=("ManagerStabilityIndicator", "mean"),
                AttritionRate=("Attrition", "mean"),
            )
            dept_manager["AttritionRate"] *= 100
            st.dataframe(dept_manager.sort_values("AvgManagerStability", ascending=False).round(2), use_container_width=True)

            st.subheader("Team-Level Managerial and Career Stagnation Signals")
            team_summary = valid_manager.groupby(["Department", "JobRole"]).agg(
                Employees=("Attrition", "size"),
                AvgManagerStability=("ManagerStabilityIndicator", "mean"),
                AvgPromotionGap=("PromotionGapRatio", "mean"),
                AvgRoleStagnation=("RoleStagnationIndex", "mean"),
                AttritionRate=("Attrition", "mean"),
            )
            team_summary["AttritionRate"] *= 100
            st.dataframe(team_summary.sort_values("AvgRoleStagnation", ascending=False).round(2), use_container_width=True)

            association = valid_manager["ManagerStabilityIndicator"].corr(valid_manager["Attrition"], method="spearman")
            st.metric("Spearman association: manager continuity vs attrition", f"{association:.3f}" if pd.notna(association) else "Not available")
            st.caption("This is an observational association, not evidence that manager continuity causes or prevents attrition.")
elif page == "Department Analysis":
    st.header("Department and Role-Level Analysis")
    if not filters_complete:
        st.info("Select an option in every required sidebar filter group to display this analysis.")
    elif filtered_df.empty:
        st.info("No data available under the current filters.")
    else:
        dept = filtered_df.groupby("Department").agg(
            Employees=("Attrition", "size"),
            EmployeesLeft=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean"),
            AvgPromotionGap=("PromotionGapRatio", "mean"),
            AvgRoleStagnation=("RoleStagnationIndex", "mean"),
            AvgManagerStability=("ManagerStabilityIndicator", "mean"),
            TrainingNeedCases=("TrainingNeedFlag", "sum"),
        )
        dept["AttritionRate"] *= 100
        st.subheader("Department Summary")
        st.dataframe(dept.sort_values("AttritionRate", ascending=False).round(2), use_container_width=True)

        role = filtered_df.groupby(["Department", "JobRole"]).agg(
            Employees=("Attrition", "size"),
            EmployeesLeft=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean"),
            AvgPromotionGapScore=("PromotionGapScore", "mean"),
            AvgRoleStagnation=("RoleStagnationIndex", "mean"),
            HighPromotionGapCases=("PromotionGapRisk", lambda x: int((x == "High").sum())),
        )
        role["AttritionRate"] *= 100
        st.subheader("Department and Job Role Summary")
        st.dataframe(role.sort_values("AvgPromotionGapScore", ascending=False).round(2), use_container_width=True)

# ------------------------------------------------------------
# FOOTER AND METHODOLOGY NOTE
# ------------------------------------------------------------
st.sidebar.divider()
st.sidebar.caption("Career Progression & Retention Optimization at Palo Alto Networks")
st.sidebar.caption("Python | Pandas | Scikit-learn | Streamlit")
st.markdown("---")
st.caption(
    "Developed for workforce analytics and career-development exploration. "
    "All scoring bands and opportunity indicators are transparent heuristics, "
    "not validated attrition predictions or causal conclusions."
)
