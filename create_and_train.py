# create_and_train.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('static/imgs', exist_ok=True)

# ---------------------------
# 1) Create synthetic dataset
# ---------------------------
np.random.seed(42)
n = 800

age = np.random.randint(18, 85, size=n)
gender = np.random.choice(['Male', 'Female'], size=n, p=[0.45, 0.55])
bmi = np.round(np.random.normal(28, 6, size=n), 1)  # average overweight
glucose = np.round(np.random.normal(120, 30, size=n))  # fasting-ish values
blood_pressure = np.round(np.random.normal(80, 12, size=n))
insulin = np.round(np.abs(np.random.normal(80, 50, size=n)))  # non-negative
dpf = np.round(np.random.normal(0.5, 0.3, size=n), 3)  # diabetes pedigree function (0-2)
family_history = np.random.choice([0, 1], size=n, p=[0.6, 0.4])
physical_activity = np.random.choice(['low','moderate','high'], size=n, p=[0.4,0.45,0.15])

# make target dependent on some features (makes classification meaningful)
# probability of diabetes increases with bmi, glucose, age, family_history and low activity
logit = (
    0.03*(age-40) +
    0.08*(bmi-25) +
    0.02*(glucose-100) +
    1.2*family_history +
    np.where(physical_activity=='low', 0.6, np.where(physical_activity=='moderate', 0.2, -0.4)) +
    0.5*dpf
)
prob = 1 / (1 + np.exp(- (logit - 1.5)))  # offset so prevalence ~ 20-30%
target = (np.random.rand(n) < prob).astype(int)

df = pd.DataFrame({
    'age': age,
    'gender': gender,
    'bmi': bmi,
    'glucose': glucose,
    'blood_pressure': blood_pressure,
    'insulin': insulin,
    'diabetes_pedigree': dpf,
    'family_history': family_history,
    'physical_activity': physical_activity,
    'diabetes': target
})

# introduce some missingness intentionally for preprocessing demo
for col in ['bmi', 'glucose', 'insulin']:
    mask = np.random.rand(n) < 0.03
    df.loc[mask, col] = np.nan

df.to_csv('data/diabetes.csv', index=False)
print("Saved data/diabetes.csv with", len(df), "rows")

# ---------------------------
# 2) Preprocessing pipeline
# ---------------------------
# feature lists
num_features = ['age','bmi','glucose','blood_pressure','insulin','diabetes_pedigree']
cat_features = ['gender','physical_activity','family_history']  # family_history as categorical 0/1

num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))

])

preprocessor = ColumnTransformer([
    ('num', num_transformer, num_features),
    ('cat', cat_transformer, cat_features)
])

# ---------------------------
# 3) Split data
# ---------------------------
X = df.drop('diabetes', axis=1)
y = df['diabetes']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ---------------------------
# 4) Define models to compare
# ---------------------------
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
    'SVM': SVC(probability=True)
}

results = {}
trained_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', clf)
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    trained_pipelines[name] = pipe
    print(f"{name} accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, digits=4))

# ---------------------------
# 5) Select best model and save it
# ---------------------------
best_name = max(results, key=results.get)
best_pipe = trained_pipelines[best_name]
joblib.dump(best_pipe, f"models/best_model.joblib")
print("Best model:", best_name, "saved to models/best_model.joblib")

# ---------------------------
# 6) Visualizations: Correlation heatmap, BMI vs Glucose, Model accuracy bar chart
# ---------------------------
# Correlation heatmap (numeric)
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, fmt=".2f", cmap="vlag")
plt.title("Numeric feature correlation")
plt.tight_layout()
plt.savefig('static/imgs/corr_heatmap.png', dpi=150)
plt.close()

# BMI vs Glucose scatter colored by diabetes outcome
plt.figure(figsize=(7,6))
sns.scatterplot(data=df, x='bmi', y='glucose', hue='diabetes', alpha=0.7)
plt.title("BMI vs Glucose (colored by diabetes)")
plt.tight_layout()
plt.savefig('static/imgs/bmi_glucose_scatter.png', dpi=150)
plt.close()

# Model accuracy bar chart
plt.figure(figsize=(7,5))
names = list(results.keys())
scores = [results[n]*100 for n in names]
sns.barplot(x=scores, y=names)
plt.xlabel("Accuracy (%)")
plt.title("Model accuracy comparison")
for i, v in enumerate(scores):
    plt.text(v + 0.5, i, f"{v:.2f}%", va='center')
plt.tight_layout()
plt.savefig('static/imgs/model_accuracy.png', dpi=150)
plt.close()

print("Saved visualizations to static/imgs/")
