# =====================================================================
# PART 1: IMPORT LIBRARIES
# =====================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")


# =====================================================================
# PART 2: CREATE THE DATASET (200 students)
# =====================================================================
np.random.seed(42)
n = 200

student_id = [f"BWU{str(i).zfill(4)}" for i in range(1, n + 1)]

programs = ["B.Tech CSE", "B.Tech ECE", "B.Tech EE", "B.Tech Civil", "BBA", "BCA", "B.Sc"]
program_probs = [0.22, 0.12, 0.10, 0.08, 0.18, 0.18, 0.12]
program = np.random.choice(programs, size=n, p=program_probs)

ability = np.random.normal(0, 1, n)

attendance = np.clip(75 + 8 * ability + np.random.normal(0, 8, n), 40, 100)
study_hours = np.clip(3 + 0.8 * ability + np.random.normal(0, 1.2, n), 0.5, 9)
previous_marks = np.clip(65 + 10 * ability + np.random.normal(0, 6, n), 30, 98)
internal_marks = np.clip(26 + 4 * ability + 0.1 * (attendance - 75)
                         + np.random.normal(0, 3, n), 8, 40)

score = (0.30 * previous_marks
         + 0.30 * (internal_marks / 40 * 100)
         + 0.25 * attendance
         + 0.15 * (study_hours / 9 * 100)
         + np.random.normal(0, 3, n))

threshold = np.percentile(score, 22)
result = np.where(score >= threshold, "Pass", "Fail")

df = pd.DataFrame({
    "Student_ID": student_id,
    "University": "Brainware University",
    "Program": program,
    "Attendance_%": attendance.round(1),
    "Study_Hours_Per_Day": study_hours.round(1),
    "Previous_Marks_%": previous_marks.round(1),
    "Internal_Marks_(out_of_40)": internal_marks.round(1),
    "Result": result
})

df.to_csv("brainware_student_performance.csv", index=False)

print("Dataset shape:", df.shape)
print("\nResult distribution:")
print(df["Result"].value_counts())
print(df.head(10))


# =====================================================================
# PART 3: UNDERSTAND THE DATA
# =====================================================================
print("Shape:", df.shape)

print("\nColumn info:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())


# =====================================================================
# PART 4: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(data=df, x="Result", hue="Result", palette={"Pass": "seagreen", "Fail": "tomato"},
              legend=False, ax=axes[0])
axes[0].set_title("Pass vs Fail Count")
for c in axes[0].containers:
    axes[0].bar_label(c)

sns.countplot(data=df, y="Program", hue="Program", order=df["Program"].value_counts().index,
              palette="viridis", legend=False, ax=axes[1])
axes[1].set_title("Students per Program")
for c in axes[1].containers:
    axes[1].bar_label(c)

plt.tight_layout()
plt.show()

features = ["Attendance_%", "Study_Hours_Per_Day", "Previous_Marks_%", "Internal_Marks_(out_of_40)"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, col in zip(axes.flatten(), features):
    sns.histplot(data=df, x=col, hue="Result", kde=True,
                 palette={"Pass": "seagreen", "Fail": "tomato"}, ax=ax)
    ax.set_title(f"{col} by Result")

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, col in zip(axes, features):
    sns.boxplot(data=df, x="Result", y=col, hue="Result",
                palette={"Pass": "seagreen", "Fail": "tomato"}, legend=False, ax=ax)
    ax.set_title(col)

plt.tight_layout()
plt.show()

df_corr = df.copy()
df_corr["Result_Num"] = df_corr["Result"].map({"Pass": 1, "Fail": 0})

plt.figure(figsize=(8, 6))
sns.heatmap(df_corr[features + ["Result_Num"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

pass_rate = (df.groupby("Program")["Result"]
               .apply(lambda x: (x == "Pass").mean() * 100)
               .sort_values(ascending=False)
               .round(1))
print("Pass percentage by program:\n")
print(pass_rate)

pass_rate.plot(kind="bar", color="steelblue", figsize=(9, 5))
plt.ylabel("Pass %")
plt.title("Pass Rate by Program")
plt.xticks(rotation=45)
plt.show()


# =====================================================================
# PART 5: DATA PREPROCESSING
# =====================================================================
data = df.drop(columns=["Student_ID", "University"])
data["Result"] = data["Result"].map({"Pass": 1, "Fail": 0})

print(data.head())

data = pd.get_dummies(data, columns=["Program"], drop_first=True, dtype=int)

print("Columns after encoding:")
print(list(data.columns))
print(data.head())

X = data.drop(columns=["Result"])
y = data["Result"]

print("X shape:", X.shape)
print("y shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Testing set :", X_test.shape)
print("\nPass/Fail ratio in train:\n", y_train.value_counts(normalize=True).round(2))
print("\nPass/Fail ratio in test:\n", y_test.value_counts(normalize=True).round(2))

from sklearn.preprocessing import StandardScaler

num_cols = ["Attendance_%", "Study_Hours_Per_Day", "Previous_Marks_%", "Internal_Marks_(out_of_40)"]

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

print(X_train_scaled.head())


# =====================================================================
# PART 6: BUILD AND TRAIN THE MODELS
# =====================================================================
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("Models imported!")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = {}
trained_models = {}

for name, model in models.items():
    if name in ["Logistic Regression", "KNN"]:
        model.fit(X_train_scaled, y_train)
        train_pred = model.predict(X_train_scaled)
        test_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

    results[name] = {
        "Train Accuracy": accuracy_score(y_train, train_pred),
        "Test Accuracy": accuracy_score(y_test, test_pred)
    }
    trained_models[name] = model

results_df = pd.DataFrame(results).T.round(3)
results_df = results_df.sort_values("Test Accuracy", ascending=False)
print(results_df)


# =====================================================================
# PART 7: COMPARE THE MODELS
# =====================================================================
results_df.plot(kind="bar", figsize=(10, 5), colormap="Set2")
plt.title("Model Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.5, 1.05)
plt.xticks(rotation=20)
plt.legend(loc="lower right")
plt.show()

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

cv_results = {}

for name, model in models.items():
    if name in ["Logistic Regression", "KNN"]:
        pipe = make_pipeline(StandardScaler(), model)
        scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    else:
        scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    cv_results[name] = {"Mean CV Accuracy": scores.mean(), "Std Dev": scores.std()}

cv_df = pd.DataFrame(cv_results).T.round(3).sort_values("Mean CV Accuracy", ascending=False)
print(cv_df)


# =====================================================================
# PART 8: EVALUATE THE BEST MODEL
# =====================================================================
best_name = results_df.index[0]
best_model = trained_models[best_name]
print("Best model:", best_name)

if best_name in ["Logistic Regression", "KNN"]:
    X_test_used = X_test_scaled
else:
    X_test_used = X_test

y_pred = best_model.predict(X_test_used)
y_prob = best_model.predict_proba(X_test_used)[:, 1]

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"])
disp.plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"Correctly predicted Fail (TN): {tn}")
print(f"Wrongly predicted Pass for a failing student (FP): {fp}")
print(f"Wrongly predicted Fail for a passing student (FN): {fn}")
print(f"Correctly predicted Pass (TP): {tp}")

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve - {best_name}")
plt.legend()
plt.show()


# =====================================================================
# PART 9: FEATURE IMPORTANCE (which factors matter most)
# =====================================================================
if best_name == "Logistic Regression":
    importance = pd.Series(np.abs(best_model.coef_[0]), index=X.columns)
elif best_name in ["Random Forest", "Decision Tree"]:
    importance = pd.Series(best_model.feature_importances_, index=X.columns)
else:
    importance = pd.Series(trained_models["Random Forest"].feature_importances_, index=X.columns)

importance = importance.sort_values()

importance.plot(kind="barh", figsize=(8, 6), color="teal")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()

print(importance.sort_values(ascending=False).round(3))

from sklearn.metrics import precision_score, recall_score, f1_score

print("Fail class (the at-risk students):")
print("Precision:", round(precision_score(y_test, y_pred, pos_label=0), 3))
print("Recall   :", round(recall_score(y_test, y_pred, pos_label=0), 3))
print("F1-score :", round(f1_score(y_test, y_pred, pos_label=0), 3))


# =====================================================================
# PART 10: PREDICT FOR A NEW STUDENT
# =====================================================================
def predict_student(program, attendance, study_hours, previous_marks, internal_marks):
    new = pd.DataFrame([{
        "Program": program,
        "Attendance_%": attendance,
        "Study_Hours_Per_Day": study_hours,
        "Previous_Marks_%": previous_marks,
        "Internal_Marks_(out_of_40)": internal_marks
    }])

    new = pd.get_dummies(new, columns=["Program"], dtype=int)
    new = new.reindex(columns=X.columns, fill_value=0)

    if best_name in ["Logistic Regression", "KNN"]:
        new[num_cols] = scaler.transform(new[num_cols])

    pred = best_model.predict(new)[0]
    prob_pass = best_model.predict_proba(new)[0][1] * 100

    label = "PASS" if pred == 1 else "FAIL"
    print(f"Program: {program}")
    print(f"Prediction: {label}  (Pass probability: {prob_pass:.1f}%)")

    if pred == 0 or prob_pass < 65:
        print("⚠️ At risk: this student may need extra support or counselling.")
    print("-" * 50)

predict_student("B.Tech CSE", attendance=92, study_hours=5, previous_marks=82, internal_marks=35)

predict_student("BBA", attendance=75, study_hours=3, previous_marks=62, internal_marks=25)

predict_student("BCA", attendance=55, study_hours=1.5, previous_marks=42, internal_marks=14)

print("Available programs:", programs)

prog = input("Program: ")
att = float(input("Attendance % (40-100): "))
study = float(input("Study hours per day (0.5-9): "))
prev = float(input("Previous marks % (30-98): "))
internal = float(input("Internal marks (8-40): "))

predict_student(prog, att, study, prev, internal)