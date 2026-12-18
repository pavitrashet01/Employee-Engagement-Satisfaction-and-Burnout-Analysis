# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 19:37:00 2026

@author: pavitra
"""


# EMPLOYEE ENGAGEMENT, SATISFACTION AND BURNOUT ANALYSIS
# Unified Mentor Internship Project

import os
import pandas as pd
import streamlit as st
import plotly.express as px



# --------------------------------------------------
# 1. PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Employee Engagement Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Employee Engagement, Satisfaction and Burnout Analysis")
st.subheader("HR Early-Warning Dashboard")


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

DEFAULT_FILE = "Palo Alto Networks.csv"   # keep it in the same folder as this file

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload employee CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

elif os.path.exists(DEFAULT_FILE):
    df = pd.read_csv(DEFAULT_FILE)

else:
    st.warning("Please upload the employee CSV file using the sidebar.")
    st.stop()


# --------------------------------------------------
# 3. CHECK REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "Department", "JobRole", "JobLevel", "OverTime", "BusinessTravel",
    "DistanceFromHome", "EnvironmentSatisfaction", "JobInvolvement",
    "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "Attrition"
]

missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    st.error("Missing columns: " + ", ".join(missing_columns))
    st.stop()


# --------------------------------------------------
# 4. DATA CLEANING AND VALIDATION
# --------------------------------------------------

original_records = len(df)
df = df.drop_duplicates().copy()
duplicates_removed = original_records - len(df)

rating_columns = [
    "EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction",
    "RelationshipSatisfaction", "WorkLifeBalance"
]

for col in rating_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

    # Valid ratings are between 1 and 4
    df.loc[~df[col].between(1, 4), col] = float("nan")

    # Fill missing ratings using median
    if df[col].notna().any():
        df[col] = df[col].fillna(df[col].median())
    else:
        st.error("No valid ratings found in " + col)
        st.stop()

numeric_columns = [
    "YearsAtCompany", "DistanceFromHome", "JobLevel",
    "YearsInCurrentRole", "YearsSinceLastPromotion"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].fillna(df[col].median())

# Attrition: accepts 0/1 or No/Yes
df["Attrition"] = df["Attrition"].replace({"No": 0, "Yes": 1})
df["Attrition"] = pd.to_numeric(df["Attrition"], errors="coerce")

rows_before = len(df)
df = df[df["Attrition"].isin([0, 1])].copy()
invalid_attrition_removed = rows_before - len(df)

df["Attrition Status"] = df["Attrition"].map({0: "Stayed", 1: "Left"})

df["OverTime"] = df["OverTime"].astype(str).str.strip()

# Make travel labels consistent: "Travel Rarely" -> "Travel_Rarely"
df["BusinessTravel"] = (
    df["BusinessTravel"].astype(str).str.strip().str.replace(" ", "_")
)

if df.empty:
    st.error("No valid employee records are available.")
    st.stop()


# --------------------------------------------------
# 5. ENGAGEMENT INDEX
# --------------------------------------------------

engagement_columns = [
    "JobInvolvement", "JobSatisfaction",
    "EnvironmentSatisfaction", "RelationshipSatisfaction"
]

# Average rating converted into a 0-100 score
df["Engagement Index"] = (
    (df[engagement_columns].mean(axis=1) - 1) / 3
) * 100


# --------------------------------------------------
# 6. BURNOUT RISK SCORE
# --------------------------------------------------

# Warning condition 1: Overtime = Yes
# Warning condition 2: WorkLifeBalance <= 2
# Note: High risk needs BOTH conditions, so it only occurs with overtime.

df["Overtime Flag"] = (df["OverTime"].str.lower() == "yes").astype(int)
df["Low WorkLifeBalance Flag"] = (df["WorkLifeBalance"] <= 2).astype(int)

df["Burnout Risk Score"] = (
    df["Overtime Flag"] + df["Low WorkLifeBalance Flag"]
) * 50


def risk_level(score):
    if score == 100:
        return "High"
    elif score == 50:
        return "Medium"
    else:
        return "Low"


df["Burnout Risk"] = df["Burnout Risk Score"].apply(risk_level)


# --------------------------------------------------
# 7. WORK-LIFE BALANCE INDEX
# --------------------------------------------------

df["Work-Life Balance Index"] = ((df["WorkLifeBalance"] - 1) / 3) * 100


# --------------------------------------------------
# 8. SATISFACTION STABILITY SCORE
# --------------------------------------------------

# Higher score means less variation between the four ratings.
rating_std = df[engagement_columns].std(axis=1, ddof=0)

df["Satisfaction Stability Score"] = (1 - rating_std / 1.5) * 100
df["Satisfaction Stability Score"] = df["Satisfaction Stability Score"].clip(0, 100)


# --------------------------------------------------
# 9. WORKLOAD STRESS INDICATOR
# --------------------------------------------------

# Project-defined indicator:
# Overtime contributes 50 points.
# Frequent business travel contributes 50 points.

df["Frequent Travel Flag"] = (df["BusinessTravel"] == "Travel_Frequently").astype(int)

df["Workload Stress Indicator"] = (
    df["Overtime Flag"] + df["Frequent Travel Flag"]
) * 50


# --------------------------------------------------
# 10. GROUPS (CAREER STAGE, COMMUTE, PROMOTION GAP)
# --------------------------------------------------

def career_stage(years):
    if years <= 2:
        return "Early Career"
    elif years <= 10:
        return "Mid Career"
    else:
        return "Experienced"


df["Career Stage"] = df["YearsAtCompany"].apply(career_stage)

# Distance units are not specified, so these are bands, not kilometres.
df["Commute Group"] = pd.cut(
    df["DistanceFromHome"],
    bins=[-1, 10, 20, float("inf")],
    labels=["0-10", "11-20", "21+"]
)

# Stagnation: years since last promotion
df["Promotion Gap"] = pd.cut(
    df["YearsSinceLastPromotion"],
    bins=[-1, 1, 4, float("inf")],
    labels=["0-1 years", "2-4 years", "5+ years"]
)

df["Engagement Group"] = pd.cut(
    df["Engagement Index"],
    bins=[-1, 40, 70, 100],
    labels=["Low", "Medium", "High"]
)

RISK_ORDER = ["Low", "Medium", "High"]
STAGE_ORDER = ["Early Career", "Mid Career", "Experienced"]
TRAVEL_ORDER = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]


# --------------------------------------------------
# 11. CHART HELPER
# --------------------------------------------------

def show_bar(series, title, y_label="Engagement Index",
             order=None, horizontal=False):
    """Bar chart with value labels, in a sensible order."""
    s = series.copy()
    if order:
        s = s.reindex([i for i in order if i in s.index])
    d = s.reset_index()
    d.columns = ["Group", "Value"]
    d["Group"] = d["Group"].astype(str)

    if horizontal:
        fig = px.bar(d, x="Value", y="Group", orientation="h", text_auto=".1f")
        fig.update_xaxes(title_text=y_label)
        fig.update_yaxes(title_text=None)
    else:
        fig = px.bar(d, x="Group", y="Value", text_auto=".1f")
        fig.update_yaxes(title_text=y_label)
        fig.update_xaxes(title_text=None)

    fig.update_layout(title=title)
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# 12. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.header("Dashboard Filters")

departments = sorted(df["Department"].dropna().unique().tolist())

selected_departments = st.sidebar.multiselect(
    "Select Department", departments, default=departments
)

roles = sorted(
    df[df["Department"].isin(selected_departments)]["JobRole"]
    .dropna().unique().tolist()
)

selected_roles = st.sidebar.multiselect(
    "Select Job Role", roles, default=roles
)

overtime_option = st.sidebar.radio(
    "Overtime", ["All", "Yes", "No"], horizontal=True
)

alert_threshold = st.sidebar.slider(
    "Low-engagement alert threshold",
    0, 100, 40,
    help="Employees with an Engagement Index below this value are flagged "
         "in the Manager Action Panel. It does not hide anyone."
)

minimum_tenure = int(df["YearsAtCompany"].min())
maximum_tenure = int(df["YearsAtCompany"].max())

tenure_range = st.sidebar.slider(
    "Years at Company",
    min_value=minimum_tenure,
    max_value=maximum_tenure,
    value=(minimum_tenure, maximum_tenure)
)


# --------------------------------------------------
# 13. APPLY FILTERS
# --------------------------------------------------

filtered_df = df[
    (df["Department"].isin(selected_departments)) &
    (df["JobRole"].isin(selected_roles)) &
    (df["YearsAtCompany"] >= tenure_range[0]) &
    (df["YearsAtCompany"] <= tenure_range[1])
].copy()

if overtime_option != "All":
    filtered_df = filtered_df[
        filtered_df["OverTime"].str.lower() == overtime_option.lower()
    ]

if filtered_df.empty:
    st.warning("No employees match the selected filters.")
    st.stop()


# --------------------------------------------------
# 14. DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Engagement Health Overview",
    "Burnout Risk Dashboard",
    "Role & Career Stage Analysis",
    "Manager Action Panel"
])


# ==================================================
# MODULE 1: ENGAGEMENT HEALTH OVERVIEW
# ==================================================

with tab1:

    st.header("Engagement Health Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Employees", len(filtered_df))
    col2.metric("Engagement Index",
                f"{filtered_df['Engagement Index'].mean():.1f}/100")
    col3.metric("Burnout Risk Score",
                f"{filtered_df['Burnout Risk Score'].mean():.1f}/100")

    col4, col5, col6 = st.columns(3)
    col4.metric("Work-Life Balance Index",
                f"{filtered_df['Work-Life Balance Index'].mean():.1f}/100")
    col5.metric("Satisfaction Stability",
                f"{filtered_df['Satisfaction Stability Score'].mean():.1f}/100")
    col6.metric("Workload Stress Indicator",
                f"{filtered_df['Workload Stress Indicator'].mean():.1f}/100")

    st.divider()

    show_bar(
        filtered_df.groupby("Department")["Engagement Index"].mean(),
        "Average Engagement by Department"
    )

    # Satisfaction distribution: % of employees choosing each rating
    st.subheader("Satisfaction Distribution")

    distribution = pd.DataFrame({
        col: filtered_df[col].round().astype(int)
        .value_counts(normalize=True)
        .reindex([1, 2, 3, 4], fill_value=0) * 100
        for col in engagement_columns + ["WorkLifeBalance"]
    }).T

    distribution.columns = [
        "1 (Low)", "2", "3", "4 (High)"
    ]

    fig = px.bar(
        distribution.reset_index().melt(
            id_vars="index", var_name="Rating", value_name="% of employees"
        ),
        x="index", y="% of employees", color="Rating",
        barmode="stack", text_auto=".0f"
    )
    fig.update_layout(xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Engagement and Attrition (Context Only)")

    left, right = st.columns(2)

    with left:
        show_bar(
            filtered_df.groupby("Attrition Status")["Engagement Index"].mean(),
            "Average Engagement: Stayed vs Left",
            order=["Stayed", "Left"]
        )

    with right:
        show_bar(
            filtered_df.groupby(
                "Engagement Group", observed=False
            )["Attrition"].mean() * 100,
            "Attrition % by Engagement Group",
            y_label="Attrition %",
            order=RISK_ORDER
        )

    st.caption(
        "This comparison shows association in the dataset. "
        "It does not prove that engagement causes attrition."
    )


# ==================================================
# MODULE 2: BURNOUT RISK DASHBOARD
# ==================================================

with tab2:

    st.header("Burnout Risk Dashboard")

    show_bar(
        filtered_df["Burnout Risk"].value_counts(),
        "Employees by Burnout Risk Level",
        y_label="Employees", order=RISK_ORDER
    )

    st.subheader("Burnout Risk Summary")

    risk_summary = filtered_df.groupby("Burnout Risk").agg(
        Employee_Count=("Burnout Risk", "size"),
        Average_Engagement=("Engagement Index", "mean"),
        Average_WorkLifeBalance=("WorkLifeBalance", "mean"),
        Average_Workload_Stress=("Workload Stress Indicator", "mean")
    ).reindex(RISK_ORDER).dropna().round(2).reset_index()

    st.dataframe(risk_summary, use_container_width=True)

    st.subheader("Overtime and Work-Life Balance")

    overtime_summary = filtered_df.groupby("OverTime").agg(
        Employee_Count=("OverTime", "size"),
        Average_Engagement=("Engagement Index", "mean"),
        Average_WorkLifeBalance=("WorkLifeBalance", "mean"),
        High_Risk_Employees=("Burnout Risk", lambda x: (x == "High").sum())
    ).round(2).reset_index()

    st.dataframe(overtime_summary, use_container_width=True)

    ot_left, ot_right = st.columns(2)

    with ot_left:
        wlb_by_overtime = (
            filtered_df.assign(
                WLB_Rating=filtered_df["WorkLifeBalance"].round().astype(int)
            )
            .groupby(["OverTime", "WLB_Rating"]).size()
            .reset_index(name="Employees")
        )
        wlb_by_overtime["% of group"] = (
            wlb_by_overtime["Employees"]
            / wlb_by_overtime.groupby("OverTime")["Employees"].transform("sum")
            * 100
        )

        fig = px.bar(
            wlb_by_overtime, x="OverTime", y="% of group",
            color=wlb_by_overtime["WLB_Rating"].astype(str),
            barmode="stack", text_auto=".0f",
            labels={"color": "WLB rating (1 = Poor, 4 = Excellent)"}
        )
        fig.update_layout(title="Work-Life Balance Ratings: Overtime vs No Overtime")
        st.plotly_chart(fig, use_container_width=True)

    with ot_right:
        show_bar(
            filtered_df.groupby("OverTime")["Engagement Index"].mean(),
            "Engagement: Overtime vs No Overtime"
        )

    st.subheader("High-Risk Segments")

    filtered_df["High Risk Flag"] = (filtered_df["Burnout Risk"] == "High") * 100

    a, b = st.columns(2)
    with a:
        show_bar(
            filtered_df.groupby("Department")["High Risk Flag"].mean(),
            "High-Risk % by Department", y_label="% high risk"
        )
    with b:
        show_bar(
            filtered_df.groupby("JobRole")["High Risk Flag"].mean().sort_values(),
            "High-Risk % by Job Role", y_label="% high risk", horizontal=True
        )

    st.subheader("Workload and Stress Comparison")

    c, d = st.columns(2)
    with c:
        show_bar(
            filtered_df.groupby("BusinessTravel")["Engagement Index"].mean(),
            "Engagement by Business Travel", order=TRAVEL_ORDER
        )
    with d:
        show_bar(
            filtered_df.groupby(
                "Commute Group", observed=False
            )["Engagement Index"].mean(),
            "Engagement by Commute Distance Band"
        )

    show_bar(
        filtered_df.groupby("Department")["Workload Stress Indicator"].mean(),
        "Workload Stress by Department", y_label="Workload Stress (0-100)"
    )

    st.caption(
        "Distance units are not specified in the dataset, so commute groups "
        "are distance bands, not kilometres. Burnout risk is a "
        "project-defined warning indicator, not a medical diagnosis."
    )


# ==================================================
# MODULE 3: ROLE AND CAREER STAGE ANALYSIS
# ==================================================

with tab3:

    st.header("Role & Career Stage Analysis")

    show_bar(
        filtered_df.groupby("JobRole")["Engagement Index"].mean().sort_values(),
        "Engagement by Job Role", horizontal=True
    )

    a, b = st.columns(2)
    with a:
        show_bar(
            filtered_df.groupby("JobLevel")["Engagement Index"].mean(),
            "Engagement by Job Level (1 = Entry)"
        )
    with b:
        show_bar(
            filtered_df.groupby("Career Stage")["Engagement Index"].mean(),
            "Engagement by Career Stage", order=STAGE_ORDER
        )

    st.subheader("Tenure vs Engagement Trend")

    tenure_trend = filtered_df.groupby(
        "YearsAtCompany"
    )["Engagement Index"].mean().reset_index()

    fig = px.line(tenure_trend, x="YearsAtCompany", y="Engagement Index",
                  markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Stagnation Check")

    c, d = st.columns(2)
    with c:
        show_bar(
            filtered_df.groupby(
                "Promotion Gap", observed=False
            )["Engagement Index"].mean(),
            "Engagement by Years Since Last Promotion"
        )
    with d:
        role_trend = filtered_df.groupby(
            "YearsInCurrentRole"
        )["Engagement Index"].mean().reset_index()

        fig = px.line(role_trend, x="YearsInCurrentRole",
                      y="Engagement Index", markers=True,
                      title="Engagement by Years in Current Role")
        st.plotly_chart(fig, use_container_width=True)

    promotion_summary = filtered_df.groupby(
        "Promotion Gap", observed=False
    ).agg(
        Employees=("Promotion Gap", "size"),
        Average_Engagement=("Engagement Index", "mean"),
        High_Burnout_Risk=("Burnout Risk", lambda x: (x == "High").sum())
    ).round(2).reset_index()

    st.dataframe(promotion_summary, use_container_width=True)

    st.subheader("Department and Career Stage Analysis")

    career_summary = filtered_df.groupby(
        ["Department", "Career Stage"]
    ).agg(
        Employees=("Career Stage", "size"),
        Average_Engagement=("Engagement Index", "mean"),
        Average_WorkLifeBalance=("WorkLifeBalance", "mean"),
        High_Burnout_Risk=("Burnout Risk", lambda x: (x == "High").sum())
    ).round(2).reset_index()

    st.dataframe(career_summary, use_container_width=True)


# ==================================================
# MODULE 4: MANAGER ACTION PANEL
# ==================================================

with tab4:

    st.header("Manager Action Panel")

    st.write(
        f"Employees with an Engagement Index below "
        f"**{alert_threshold}** or a **High** burnout risk are flagged. "
        "Change the threshold in the sidebar."
    )

    low_engagement = filtered_df["Engagement Index"] < alert_threshold
    high_burnout = filtered_df["Burnout Risk"] == "High"

    m1, m2, m3 = st.columns(3)
    m1.metric("Low-engagement alerts", int(low_engagement.sum()))
    m2.metric("High burnout risk", int(high_burnout.sum()))
    m3.metric("Both", int((low_engagement & high_burnout).sum()))

    # ---- Priority intervention areas (department + role) ----
    action_data = filtered_df.assign(
        Low_Eng=low_engagement.astype(int),
        High_Risk=high_burnout.astype(int)
    ).groupby(["Department", "JobRole"]).agg(
        Employees=("JobRole", "size"),
        Average_Engagement=("Engagement Index", "mean"),
        Low_Engagement_Employees=("Low_Eng", "sum"),
        High_Risk_Employees=("High_Risk", "sum"),
    ).reset_index()

    action_data["Low_Engagement_%"] = (
        action_data["Low_Engagement_Employees"] / action_data["Employees"] * 100
    )
    action_data["High_Risk_%"] = (
        action_data["High_Risk_Employees"] / action_data["Employees"] * 100
    )

    # Priority is relative: groups are ranked by combined % flagged.
    action_data["Priority Score"] = (
        action_data["Low_Engagement_%"] + action_data["High_Risk_%"]
    )
    rank = action_data["Priority Score"].rank(pct=True)

    action_data["Priority"] = "Low"
    action_data.loc[rank >= 0.34, "Priority"] = "Medium"
    action_data.loc[rank >= 0.67, "Priority"] = "High"
    action_data.loc[action_data["Priority Score"] == 0, "Priority"] = "Low"

    st.subheader("Priority Intervention Areas")

    st.dataframe(
        action_data.sort_values("Priority Score", ascending=False).round(1),
        use_container_width=True
    )

    st.caption(
        "Priority is relative: groups are ranked by the combined percentage "
        "of low-engagement and high-burnout employees. It is a project "
        "rule, not an official HR standard."
    )

    # ---- Employee-level alert list ----
    st.subheader("Employees Flagged for Review")

    alerts = filtered_df[low_engagement | high_burnout].copy()

    alerts["Alert Reason"] = "High burnout risk"
    alerts.loc[low_engagement[alerts.index], "Alert Reason"] = "Low engagement"
    alerts.loc[
        low_engagement[alerts.index] & high_burnout[alerts.index],
        "Alert Reason"
    ] = "Low engagement + High burnout risk"

    alert_columns = [
        "EmployeeNumber", "Department", "JobRole", "JobLevel",
        "YearsAtCompany", "YearsSinceLastPromotion", "OverTime",
        "WorkLifeBalance", "Engagement Index", "Burnout Risk",
        "Alert Reason"
    ]
    alert_columns = [c for c in alert_columns if c in alerts.columns]

    alert_table = alerts[alert_columns].sort_values(
        "Engagement Index"
    ).round(1)

    if alert_table.empty:
        st.success("No employees are flagged with the current settings.")
    else:
        st.dataframe(alert_table, use_container_width=True)
        st.download_button(
            label="Download Flagged Employees",
            data=alert_table.to_csv(index=False).encode("utf-8"),
            file_name="flagged_employees.csv",
            mime="text/csv"
        )

    st.subheader("Suggested Manager Actions")

    st.write("1. Review overtime patterns and workload distribution.")
    st.write("2. Discuss work-life balance concerns with employees.")
    st.write("3. Review employee satisfaction and engagement feedback.")
    st.write("4. Check whether specific job roles need additional support.")
    st.write("5. Review career progression for employees 5+ years since promotion.")
    st.write("6. Monitor employee experience indicators regularly.")


# --------------------------------------------------
# 15. DATA QUALITY SUMMARY
# --------------------------------------------------

with st.expander("View Data Quality Summary"):

    st.write("Records in uploaded file:", original_records)
    st.write("Duplicate records removed:", duplicates_removed)
    st.write("Records removed for invalid Attrition value:",
             invalid_attrition_removed)
    st.write("Records after cleaning:", len(df))
    st.write("Missing values remaining in required columns:",
             int(df[required_columns].isnull().sum().sum()))
    st.write("Dataset columns (including calculated):", len(df.columns))


# --------------------------------------------------
# 16. DOWNLOAD ANALYSIS DATA
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.subheader("Download Results")

st.sidebar.download_button(
    label="Download Analysis CSV",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="employee_engagement_analysis.csv",
    mime="text/csv"
)


# --------------------------------------------------
# 17. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Unified Mentor Data Analytics Internship Project | "
    "Employee Engagement and Burnout Analysis"
)

st.caption(
    "All calculated indicators are project-defined analytical "
    "measures. They support further HR review and should not "
    "be treated as clinical burnout assessments."
)
