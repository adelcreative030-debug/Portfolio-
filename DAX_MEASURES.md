# 📐 Power BI DAX Measures Reference
## HR Analytics Dashboard

Copy these measures into Power BI Desktop (Modeling → New Measure)

---

## 📊 Core KPI Measures

```dax
-- Total Employees
Total Employees = COUNTROWS('hr_clean')

-- Attrition Count
Attrition Count = CALCULATE(COUNTROWS('hr_clean'), 'hr_clean'[Attrition] = "Yes")

-- Attrition Rate
Attrition Rate =
DIVIDE(
    CALCULATE(COUNTROWS('hr_clean'), 'hr_clean'[Attrition] = "Yes"),
    COUNTROWS('hr_clean'),
    0
)

-- Average Monthly Income
Avg Monthly Income = AVERAGE('hr_clean'[MonthlyIncome])

-- Average Age
Avg Age = AVERAGE('hr_clean'[Age])

-- Average Years at Company
Avg Tenure = AVERAGE('hr_clean'[YearsAtCompany])
```

---

## 🔴 Risk & Satisfaction Measures

```dax
-- Overtime Attrition Rate
Overtime Attrition Rate =
CALCULATE(
    [Attrition Rate],
    'hr_clean'[OverTime] = "Yes"
)

-- Low Satisfaction Attrition Rate
Low Satisfaction Attrition Rate =
CALCULATE(
    [Attrition Rate],
    'hr_clean'[JobSatisfaction] <= 2
)

-- High Risk Employees
High Risk Count =
CALCULATE(
    COUNTROWS('hr_clean'),
    'hr_clean'[AttritionRiskScore] >= 5
)

-- Avg Risk Score
Avg Risk Score = AVERAGE('hr_clean'[AttritionRiskScore])
```

---

## 📈 Comparison Measures (for cards with targets)

```dax
-- Attrition Rate vs Target (Target: < 10%)
Attrition vs Target =
VAR Target = 0.10
VAR Actual = [Attrition Rate]
RETURN
IF(Actual > Target,
   "⚠️ " & FORMAT(Actual, "0.0%") & " (above target)",
   "✅ " & FORMAT(Actual, "0.0%") & " (on target)"
)

-- Department with Highest Attrition
Top Risk Department =
CALCULATE(
    FIRSTNONBLANK('hr_clean'[Department], 1),
    TOPN(1,
        SUMMARIZE('hr_clean', 'hr_clean'[Department], "Rate", [Attrition Rate]),
        [Rate], DESC
    )
)
```

---

## 🎨 Conditional Formatting Rules

Apply in Format → Conditional Formatting → Rules:

| Measure | Condition | Color |
|---------|-----------|-------|
| Attrition Rate | > 20% | 🔴 Red |
| Attrition Rate | 10-20% | 🟡 Yellow |
| Attrition Rate | < 10% | 🟢 Green |
| Risk Score | >= 5 | 🔴 Red |
| Job Satisfaction | <= 2 | 🟡 Orange |

---

## 📋 Recommended Visuals Layout

### Page 1: Overview
- KPI Cards (top row): Total Employees · Attrition Rate · Avg Salary · Avg Tenure
- Bar Chart: Attrition by Department
- Donut: Gender split
- Slicers: Department · JobRole · AgeGroup

### Page 2: Risk Analysis
- Clustered Bar: Attrition Rate by OverTime (Yes/No)
- Line Chart: Attrition by JobSatisfaction Score (1-4)
- Scatter: MonthlyIncome vs Attrition (with bubble = count)
- Matrix: Department × SalaryBand heatmap

### Page 3: Demographics
- Stacked Bar: Attrition by AgeGroup
- Bar: Attrition by DistanceCategory
- Treemap: Attrition by JobRole (sized by count, colored by rate)

### Drill-Through Page: Employee Card
- Single employee record with all fields
- Risk score gauge visual
- Enable drill-through from any visual
