
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Employee Attrition & Career Growth",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #E8EEF7 !important;
}

[data-testid="stHeader"] {
    background-color: #E8EEF7 !important;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3 {
    color: #172554;
    font-weight: 700;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 10px rgba(0,0,0,0.05);
}

[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 700;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

st.title("Employee Attrition & Career Growth Dashboard")
st.caption("Workforce Analytics | Employee Retention | Career Development")
st.markdown(
    "Explore employee attrition, promotion gaps, "
    "career growth patterns and employee clusters."
)


@st.cache_data
def load_data():
    return pd.read_csv("Palo Alto Networks (1).csv")

df = load_data()

st.sidebar.title("Dashboard Filters")

departments = st.sidebar.multiselect(
    "Select Department",
    options=sorted(df["Department"].dropna().unique()),
    default=sorted(df["Department"].dropna().unique())
)

attrition_filter = st.sidebar.selectbox(
    "Employee Status",
    ["All", "Stayed", "Left"]
)

filtered_df = df[df["Department"].isin(departments)].copy()

if attrition_filter == "Stayed":
    filtered_df = filtered_df[filtered_df["Attrition"] == 0]
elif attrition_filter == "Left":
    filtered_df = filtered_df[filtered_df["Attrition"] == 1]


st.subheader("📊 Workforce Performance Overview")

total_employees = len(filtered_df)
employees_left = int(filtered_df["Attrition"].sum())

attrition_rate = (
    employees_left / total_employees * 100
    if total_employees > 0 else 0
)

average_age = (
    filtered_df["Age"].mean()
    if total_employees > 0 else 0
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Employees", f"{total_employees:,}")
c2.metric("Employees Left", f"{employees_left:,}")
c3.metric("Attrition Rate", f"{attrition_rate:.2f}%")
c4.metric("Average Age", f"{average_age:.1f} years")

st.divider()


page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Overview",
        "Attrition Analysis",
        "Promotion Gap Analysis",
        "Career Growth Features",
        "Career Clustering",
        "Department Analysis"
    ]
)


if page == "Overview":

    st.header("Employee Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Workforce Dataset Overview")
        st.dataframe(filtered_df.head(10), use_container_width=True)

    with col2:
        st.subheader("Dataset Information")
        st.write("Total Rows:", len(filtered_df))
        st.write("Total Columns:", filtered_df.shape[1])
        st.write("Missing Values:", int(filtered_df.isnull().sum().sum()))
        st.write("Duplicate Rows:", int(filtered_df.duplicated().sum()))

    st.subheader("Numerical Summary")
    st.dataframe(filtered_df.describe().round(2), use_container_width=True)


elif page == "Attrition Analysis":

    st.header("Employee Attrition Distribution")

    if len(filtered_df) == 0:
        st.warning("No employees match the selected filters.")
    else:
        counts = filtered_df["Attrition"].value_counts().reindex(
            [0, 1], fill_value=0
        )

        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.bar(
                ["Stayed", "Left"],
                counts.values,
                color=["#2A9D8F", "#E76F51"]
            )
            ax.set_title("Employee Attrition Distribution")
            ax.set_ylabel("Number of Employees")
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.subheader("Attrition Summary")
            st.write("Employees Stayed:", int(counts[0]))
            st.write("Employees Left:", int(counts[1]))
            st.write(
                "Attrition Rate:",
                f"{counts[1] / len(filtered_df) * 100:.2f}%"
            )

# --------------------------------------------------
# PROMOTION GAP ANALYSIS
# --------------------------------------------------

elif page == "Promotion Gap Analysis":

    st.header("Promotion Gap Analysis")

    if len(filtered_df) == 0:
        st.warning("No employees match the selected filters.")
    else:
        promotion_summary = filtered_df.groupby("Attrition")[
            "YearsSinceLastPromotion"
        ].agg(["count", "mean", "median"])

        promotion_summary.index = [
            "Stayed" if i == 0 else "Left"
            for i in promotion_summary.index
        ]

        st.subheader("Promotion Gap Summary")
        st.dataframe(promotion_summary.round(2))

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.boxplot(
            data=filtered_df,
            x="Attrition",
            y="YearsSinceLastPromotion",
            hue="Attrition",
            palette={0: "#2A9D8F", 1: "#E76F51"},
            legend=False,
            ax=ax
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Stayed", "Left"])
        ax.set_title("Years Since Last Promotion by Attrition")
        ax.set_xlabel("Employee Status")
        ax.set_ylabel("Years Since Last Promotion")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Attrition by Promotion Gap")

        gap_df = filtered_df.copy()

        gap_df["PromotionGapGroup"] = pd.cut(
            gap_df["YearsSinceLastPromotion"],
            bins=[-1, 1, 3, 5, float("inf")],
            labels=[
                "0–1 years",
                "2–3 years",
                "4–5 years",
                "More than 5 years"
            ]
        )

        promotion_analysis = gap_df.groupby(
            "PromotionGapGroup",
            observed=False
        ).agg(
            EmployeeCount=("Attrition", "size"),
            EmployeesLeft=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean")
        )

        promotion_analysis["AttritionRate"] *= 100

        st.dataframe(promotion_analysis.round(2))

        fig, ax = plt.subplots(figsize=(9, 5))
        rates = promotion_analysis["AttritionRate"]

        ax.bar(rates.index.astype(str), rates.values)
        ax.set_title("Attrition Rate by Time Since Last Promotion")
        ax.set_xlabel("Promotion Gap")
        ax.set_ylabel("Attrition Rate (%)")
        ax.tick_params(axis="x", rotation=15)

        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------
# CAREER GROWTH FEATURES
# --------------------------------------------------

elif page == "Career Growth Features":

    st.header("Career Growth Feature Engineering")

    career_df = df.copy()

    career_df["PromotionGapRatio"] = (
        career_df["YearsSinceLastPromotion"]
        / career_df["YearsAtCompany"].replace(0, np.nan)
    )

    career_df["RoleStagnationIndex"] = (
        career_df["YearsInCurrentRole"]
        / career_df["YearsAtCompany"].replace(0, np.nan)
    )

    career_df["TrainingIntensity"] = (
        career_df["TrainingTimesLastYear"]
        / career_df["YearsAtCompany"].replace(0, np.nan)
    )

    feature_cols = [
        "PromotionGapRatio",
        "RoleStagnationIndex",
        "TrainingIntensity"
    ]

    st.subheader("New Career Features")

    display_cols = [
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "YearsInCurrentRole",
        "TrainingTimesLastYear"
    ] + feature_cols

    st.dataframe(
        career_df[display_cols].head(10).round(2),
        use_container_width=True
    )

    st.subheader("Feature Summary Statistics")

    st.dataframe(
        career_df[feature_cols].describe().round(2),
        use_container_width=True
    )

    st.subheader("Missing Values in Career Features")

    st.dataframe(
        career_df[feature_cols].isnull().sum().to_frame(
            "Missing Values"
        )
    )

    st.write(
        "Employees with zero years at company:",
        int((career_df["YearsAtCompany"] == 0).sum())
    )

    st.write("Total employees:", len(career_df))

# --------------------------------------------------
# CAREER CLUSTERING
# --------------------------------------------------

elif page == "Career Clustering":

    st.header("Employee Career Clustering")

    cluster_df = df.copy()

    feature_cols = [
        "YearsSinceLastPromotion",
        "YearsInCurrentRole",
        "TrainingTimesLastYear"
    ]

    cluster_df["PromotionGapRatio"] = (
        cluster_df["YearsSinceLastPromotion"]
        / cluster_df["YearsAtCompany"].replace(0, np.nan)
    )

    cluster_df["RoleStagnationIndex"] = (
        cluster_df["YearsInCurrentRole"]
        / cluster_df["YearsAtCompany"].replace(0, np.nan)
    )

    cluster_df["TrainingIntensity"] = (
        cluster_df["TrainingTimesLastYear"]
        / cluster_df["YearsAtCompany"].replace(0, np.nan)
    )

    feature_cols = [
        "PromotionGapRatio",
        "RoleStagnationIndex",
        "TrainingIntensity"
    ]

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(cluster_df[feature_cols])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    st.subheader("Finding the Best Number of Clusters")

    k_values = range(2, 8)
    inertia_values = []
    silhouette_values = []

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        inertia_values.append(model.inertia_)
        silhouette_values.append(
            silhouette_score(X_scaled, labels)
        )

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(list(k_values), inertia_values, marker="o")
        ax.set_title("Elbow Method")
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("Inertia")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(list(k_values), silhouette_values, marker="o")
        ax.set_title("Silhouette Score")
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("Silhouette Score")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Silhouette Score Comparison")

    score_df = pd.DataFrame({
        "Number of Clusters": list(k_values),
        "Silhouette Score": np.round(silhouette_values, 3),
        "Inertia": np.round(inertia_values, 2)
    })

    st.dataframe(score_df, use_container_width=True)

    st.subheader("Career Profile Clusters")

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_df["CareerCluster"] = kmeans.fit_predict(X_scaled)

    cluster_profile = cluster_df.groupby("CareerCluster").agg(
        EmployeeCount=("CareerCluster", "size"),
        AvgYearsAtCompany=("YearsAtCompany", "mean"),
        AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
        AvgYearsInCurrentRole=("YearsInCurrentRole", "mean"),
        AvgTrainingLastYear=("TrainingTimesLastYear", "mean"),
        AttritionRate=("Attrition", "mean")
    ).round(2)

    cluster_profile["AttritionRate"] *= 100

    st.dataframe(cluster_profile, use_container_width=True)

    st.subheader("Employees in Each Cluster")

    cluster_counts = cluster_df["CareerCluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        cluster_counts.index.astype(str),
        cluster_counts.values
    )
    ax.set_xlabel("Career Cluster")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Employee Distribution Across Clusters")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Cluster numbers are algorithm-generated groups, "
        "not performance rankings."
    )

# --------------------------------------------------
# DEPARTMENT ANALYSIS
# --------------------------------------------------

elif page == "Department Analysis":

    st.header("Department-wise Attrition Analysis")

    if len(filtered_df) == 0:
        st.warning("No employees match the selected filters.")
    else:
        department_analysis = filtered_df.groupby("Department").agg(
            EmployeeCount=("Attrition", "size"),
            EmployeesLeft=("Attrition", "sum"),
            AttritionRate=("Attrition", "mean")
        )

        department_analysis["AttritionRate"] *= 100

        department_analysis = department_analysis.sort_values(
            "AttritionRate",
            ascending=False
        )

        st.subheader("Department Attrition Summary")

        st.dataframe(
            department_analysis.round(2),
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        department_analysis["AttritionRate"].sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_title("Attrition Rate by Department")
        ax.set_xlabel("Attrition Rate (%)")
        ax.set_ylabel("Department")

        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Employee Attrition & Career Growth Analysis")
st.sidebar.caption("Developed using Python and Streamlit")

st.markdown("""
<hr>
<div style="text-align:center; color:#64748B; padding:15px;">
    <p><b>Employee Attrition & Career Growth Dashboard</b></p>
    <p>Developed using Python, Pandas, Streamlit & Machine Learning</p>
    <p>Workforce Analytics | Employee Retention | Career Growth</p>
</div>
""", unsafe_allow_html=True)
