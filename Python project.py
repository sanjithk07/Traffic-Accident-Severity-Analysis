

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("ADSI_Table_1A.2.csv")

# -------------------------------
# SELECT REQUIRED COLUMNS
# -------------------------------
df = df[['State/UT/City',
         'Road Accidents - Cases',
         'Road Accidents - Injured',
         'Road Accidents - Died']]

df.columns = ['State', 'Accidents', 'Injuries', 'Deaths']

# -------------------------------
# CLEAN DATA
# -------------------------------
df = df[df['State'] != 'Total']

df['Accidents'] = pd.to_numeric(df['Accidents'], errors='coerce')
df['Injuries'] = pd.to_numeric(df['Injuries'], errors='coerce')
df['Deaths'] = pd.to_numeric(df['Deaths'], errors='coerce')

df = df.dropna()

# -------------------------------
# CREATE SEVERITY COLUMN
# -------------------------------
def classify_severity(x):
    if x < 100:
        return 'Low'
    elif x < 500:
        return 'Medium'
    else:
        return 'High'

df['Severity'] = df['Deaths'].apply(classify_severity)

# -------------------------------
# PRINT CLEAN OUTPUT
# -------------------------------
print("\nCleaned Dataset:\n")
print(df.head().to_string(index=False))

print("\nStatistical Summary:\n")
print(df.describe().to_string())

# =====================================================
# VISUALIZATION (IMPROVED)
# =====================================================

# -------------------------------
# 1. BAR GRAPH (TOP 10 STATES ONLY)
# -------------------------------
top_states = df.sort_values(by='Accidents', ascending=False).head(10)

plt.figure(figsize=(12,6))
plt.bar(top_states['State'], top_states['Accidents'])
plt.title("Top 10 States by Road Accidents")
plt.xlabel("State")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# -------------------------------
# 2. HISTOGRAM
# -------------------------------


# -------------------------------
# 3. BOXPLOT
# -------------------------------
plt.figure(figsize=(6,4))
sns.boxplot(x=df['Deaths'])
plt.title("Outlier Detection in Deaths")
plt.tight_layout()
plt.show()

# -------------------------------
# 4. HEATMAP
# -------------------------------
plt.figure(figsize=(6,5))
sns.heatmap(df[['Accidents','Injuries','Deaths']].corr(),
            annot=True)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# -------------------------------
# 5. SEVERITY COUNT PLOT
# -------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Severity', data=df)
plt.title("Accident Severity Distribution")
plt.tight_layout()
plt.show()

# =====================================================
# EDA (Exploratory Data Analysis)
# =====================================================

print("\n================ EDA ANALYSIS ================\n")

# -------------------------------
# 1. MEAN, MEDIAN, MODE
# -------------------------------
print("Mean Values:\n")
print(df[['Accidents','Injuries','Deaths']].mean().to_string())

print("\nMedian Values:\n")
print(df[['Accidents','Injuries','Deaths']].median().to_string())

print("\nMode Values:\n")
print(df[['Accidents','Injuries','Deaths']].mode().iloc[0].to_string())

# -------------------------------
# 2. STANDARD DEVIATION
# -------------------------------
print("\nStandard Deviation:\n")
print(df[['Accidents','Injuries','Deaths']].std().to_string())

# -------------------------------
# 3. CORRELATION
# -------------------------------
print("\nCorrelation Matrix:\n")
print(df[['Accidents','Injuries','Deaths']].corr().to_string())

# -------------------------------
# 4. COVARIANCE
# -------------------------------
print("\nCovariance Matrix:\n")
print(df[['Accidents','Injuries','Deaths']].cov().to_string())

# =====================================================
# STATISTICAL ANALYSIS
# =====================================================

from scipy import stats

print("\n================ STATISTICAL ANALYSIS ================\n")

# -------------------------------
# 1. SHAPIRO-WILK TEST (NORMALITY)
# -------------------------------
stat, p = stats.shapiro(df['Deaths'])

print("Shapiro-Wilk Test (Deaths):")
print("Statistic =", stat, " | p-value =", p)

if p > 0.05:
    print("Data is normally distributed\n")
else:
    print("Data is NOT normally distributed\n")

# -------------------------------
# 2. T-TEST (OLD vs HIGH ACCIDENT STATES)
# -------------------------------
# Divide data based on median accidents
median_val = df['Accidents'].median()

group1 = df[df['Accidents'] <= median_val]['Deaths']
group2 = df[df['Accidents'] > median_val]['Deaths']

t_stat, p_val = stats.ttest_ind(group1, group2)

print("T-Test (Low vs High Accident States):")
print("t-statistic =", t_stat, " | p-value =", p_val)

if p_val < 0.05:
    print("Significant difference exists\n")
else:
    print("No significant difference\n")

# -------------------------------
# 3. CHI-SQUARE TEST
# -------------------------------
contingency = pd.crosstab(df['State'], df['Severity'])

chi2, p, dof, expected = stats.chi2_contingency(contingency)

print("Chi-Square Test:")
print("Chi2 =", chi2, " | p-value =", p)

if p < 0.05:
    print("Variables are dependent\n")
else:
    print("Variables are independent\n")

# =====================================================
# MACHINE LEARNING - LOGISTIC REGRESSION
# =====================================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

print("\n================ MACHINE LEARNING ================\n")

# -------------------------------
# ENCODE TARGET VARIABLE
# -------------------------------
le = LabelEncoder()
df['Severity'] = le.fit_transform(df['Severity'])

# -------------------------------
# FEATURES & TARGET
# -------------------------------
X = df[['Accidents','Injuries']]
y = df['Severity']

# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# MODEL TRAINING
# -------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------------
# PREDICTION
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# EVALUATION
# -------------------------------
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

df['Risk_Score'] = (0.5 * df['Accidents']) + (0.3 * df['Injuries']) + (0.2 * df['Deaths'])
top_risk = df.sort_values(by='Risk_Score', ascending=False).head(10)

plt.figure(figsize=(10,5))
plt.bar(top_risk['State'], top_risk['Risk_Score'])
plt.xticks(rotation=45, ha='right')
plt.title("Top 10 High Risk States")
plt.tight_layout()
plt.show()

df['Rank'] = df['Deaths'].rank(ascending=False)

top10 = df.sort_values(by='Rank').head(10)

print("\nTop 10 Dangerous States:\n")
print(top10[['State','Deaths','Rank']])

total_deaths = df['Deaths'].sum()

df['Death_Percentage'] = (df['Deaths'] / total_deaths) * 100

# Remove unwanted rows (Totals)
df_clean = df[~df['State'].str.contains('Total', case=False)]

# Get Top 5 states
top5 = df_clean.sort_values(by='Deaths', ascending=False).head(5)

# -------------------------------
# PIE CHART
# -------------------------------
plt.figure(figsize=(6,6))
plt.pie(top5['Deaths'],
        labels=top5['State'],
        autopct='%1.1f%%',
        startangle=140)

plt.title("Top 5 States Contribution to Deaths")
plt.tight_layout()
plt.show()

#Normalize Data
df['Normalized_Deaths'] = (df['Deaths'] - df['Deaths'].min()) / (df['Deaths'].max() - df['Deaths'].min())

#Simple Prediction
acc = int(input("Enter accidents: "))
inj = int(input("Enter injuries: "))

pred = model.predict([[acc, inj]])

print("Predicted Severity:", pred)

#Insights
print("\nInsight:")
print("States with higher accidents tend to have higher deaths.")





