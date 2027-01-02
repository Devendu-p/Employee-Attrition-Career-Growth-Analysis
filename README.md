# Career Progression and Promotion Gap Analysis for Retention Optimization

**Case-study context:** Palo Alto Networks  
**Application:** Streamlit workforce career-intelligence dashboard

This project analyses employee attrition alongside career progression signals: promotion recency, tenure in the current role, training participation, and continuity with the current manager. It creates exploratory career profiles and transparent rule-based indicators to support targeted development discussions.

## Dataset

- 1,470 employee records and 31 source columns.
- The supplied CSV is `Palo Alto Networks (1).csv`.
- The application loads the CSV automatically from the same repository directory as `app.py`.
- The dataset has no employee ID or full history of promotions/role moves. The app uses a dataset-row reference for traceability in tables; it is not an employee identifier.

## Analytical workflow

1. Inspect and validate the source fields and attrition labels.
2. Engineer the following ratios (records with zero company tenure have undefined ratios):
   - Promotion Gap Ratio = `YearsSinceLastPromotion / YearsAtCompany`
   - Role Stagnation Index = `YearsInCurrentRole / YearsAtCompany`
   - Training Intensity Score = `TrainingTimesLastYear / YearsAtCompany`
   - Manager Stability Indicator = `YearsWithCurrManager / YearsAtCompany`
3. Create an Engagement Score as the mean of Job Satisfaction, Environment Satisfaction, Relationship Satisfaction, Job Involvement and Work-Life Balance.
4. Impute missing numerical model inputs with the median, standardise numerical features, and one-hot encode Department and JobRole.
5. Identify IQR outliers in tenure-history variables. Outlier records are excluded from model fitting but retained for dashboard summaries and assigned to the fitted K-Means model.
6. Compare K-Means solutions for k=2–5 using silhouette scores and inertia; validate the selected cluster count with Ward-linkage Agglomerative (Hierarchical) clustering.
7. Create employee-level Promotion Gap Scores, risk bands, a Training Need Indicator and a Retention Opportunity Index using transparent heuristics.

## Results on the supplied dataset

- Employees: 1,470; employees who left: 237; employees who stayed: 1,233.
- Historical attrition rate: 16.12%.
- Mean age: 36.9 years.
- Selected K-Means cluster count: 3; K-Means silhouette: 0.2954; Hierarchical silhouette: 0.2816.
- Historical retention-opportunity candidates under the documented rule: 366.
- Training-need flags under the strict low-training-plus-stagnation rule: 482.

## Dashboard modules

- Workforce overview and data-quality summary
- Employee attrition analysis
- Promotion Gap Monitor, including high-gap record review and role-level stagnation summaries
- Career growth features and feature relationships
- Career Path Clustering, cluster profiles, and cluster explorer
- Retention Opportunity and development planning
- Managerial continuity and team insights
- Department and role analysis

## User controls

Department filter, Job Role filter, Career Stage selector, minimum years-since-promotion slider, cluster selector, and employee-status selector.

## Run locally

```bash
python -m venv venv
```

Windows Command Prompt:

```cmd
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Keep `Palo Alto Networks (1).csv` next to `app.py`. Do not upload the `venv` directory.

## Interpretation and limitations

- Promotion frequency cannot be directly counted: the dataset has time since last promotion, but no total promotion count or promotion-event history. Promotion recency is used as a proxy.
- Role-change velocity cannot be directly measured: the dataset has current-role tenure but no role-history timeline. `RoleMovementProxy = 1 - RoleStagnationIndex` is explicitly a proxy, not a count of role changes.
- Manager continuity is approximated by `YearsWithCurrManager / YearsAtCompany`; there is no manager ID or manager-change history. This indicator does not assess manager quality.
- Retention Opportunity Index and Promotion Gap Score are rules-based prioritisation indicators, not attrition probabilities or validated predictions. The dataset is historical; the application does not identify current live employees.
- Relationships are observational and do not establish causation. Results should support aggregate workforce-development review, not automated employment decisions.

## Deliverables

- Research report: `docs/Employee_Attrition_Career_Progression_Final_Report.docx`
- Executive summary: `docs/Employee_Attrition_Executive_Summary.docx`
- Charts: `docs/`

## Links

- GitHub: https://github.com/Devendu-p/Employee-Attrition-Career-Growth-Analysis
- Streamlit: https://employee-attrition-career-growth-analysis.streamlit.app/
