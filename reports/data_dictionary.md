
# EduPredict - Data Dictionary

## Dataset Information

Source: UCI Student Performance Dataset

Datasets:
- student-por.csv
- student-mat.csv

Target variable: G3 (Final Grade)

Grade scale: 0 to 20

## 1. Student Information

| Column | Description |
|---|---|
| school | Student's school |
| sex | Student's gender as recorded |
| age | Student's age |
| address | Urban or rural residence |
| famsize | Family size |
| Pstatus | Parents' cohabitation status |

## 2. Family Background

| Column | Description |
|---|---|
| Medu | Mother's education level |
| Fedu | Father's education level |
| Mjob | Mother's occupation |
| Fjob | Father's occupation |
| guardian | Student's guardian |

## 3. Academic and Educational Factors

| Column | Description |
|---|---|
| reason | Reason for choosing the school |
| traveltime | Travel time to school |
| studytime | Weekly study time category |
| failures | Number of previous class failures |
| schoolsup | Extra educational support |
| famsup | Family educational support |
| paid | Extra paid classes |
| higher | Intention to pursue higher education |

## 4. Lifestyle and Social Factors

| Column | Description |
|---|---|
| activities | Participation in extracurricular activities |
| nursery | Attended nursery school |
| internet | Internet access at home |
| romantic | Romantic relationship status |
| famrel | Quality of family relationships |
| freetime | Free time after school |
| goout | Frequency of going out with friends |
| Dalc | Workday alcohol consumption |
| Walc | Weekend alcohol consumption |
| health | Current health status |

## 5. Attendance and Academic Grades

| Column | Description |
|---|---|
| absences | Number of school absences |
| G1 | First-period grade |
| G2 | Second-period grade |
| G3 | Final academic grade (Target) |

## 6. Modelling Decisions

Target:
- G3

Primary early-prediction features:
- Student information
- Family background
- Academic and educational factors
- Lifestyle and social factors
- Absences

Excluded from the primary early-prediction model:
- G1
- G2

Reason:
G1 and G2 represent earlier academic grades and may provide information
that would not be available in a genuinely early prediction scenario.

They may be evaluated separately in a later-grade prediction experiment.

## 7. Data Quality Observations

Portuguese dataset:
- Records: 649
- Columns: 33
- Missing values: 0
- Duplicate rows: 0

Mathematics dataset:
- Records: 395
- Columns: 33
- Missing values: 0
- Duplicate rows: 0

## 8. Notes

- The datasets are maintained separately.
- Categorical variables require encoding before model training.
- Ordinal variables should retain their meaningful ordering.
- Zero academic grades are not automatically treated as missing.
- Data validation will be performed before model training.
