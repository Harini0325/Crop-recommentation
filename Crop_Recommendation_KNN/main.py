
# ==========================================================
# CA2 MINI PROJECT
# CROP RECOMMENDATION SYSTEM USING KNN ALGORITHM
# ==========================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================================
# STEP 1: PROJECT TITLE
# ==========================================================

print("\n" + "=" * 60)
print("          CROP RECOMMENDATION SYSTEM")
print("              USING KNN ALGORITHM")
print("=" * 60)


# ==========================================================
# STEP 2: CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("outputs", exist_ok=True)


# ==========================================================
# STEP 3: LOAD DATASET
# ==========================================================

try:
    data = pd.read_csv("Crop_recommendation.csv")

    print("\nDataset loaded successfully!")
    print("Total records:", len(data))
    print("Total columns:", len(data.columns))

except FileNotFoundError:
    print("\nERROR: Crop_recommendation.csv not found!")
    print("Place the CSV file in the same folder as main.py.")
    raise SystemExit


# ==========================================================
# STEP 4: DISPLAY DATASET INFORMATION
# ==========================================================

print("\nFIRST FIVE RECORDS:")
print(data.head())

print("\nDATASET INFORMATION:")
data.info()

print("\nMISSING VALUES:")
print(data.isnull().sum())

if "label" not in data.columns:
    print("ERROR: Dataset must contain a label column.")
    raise SystemExit

if data.isnull().any().any():
    print("ERROR: Dataset contains missing values.")
    raise SystemExit


# ==========================================================
# STEP 5: SEPARATE INPUT AND OUTPUT
# ==========================================================

X = data.drop("label", axis=1)
y = data["label"]

print("\nINPUT FEATURES:")
print(list(X.columns))

print("\nTOTAL CROP CATEGORIES:", y.nunique())


# ==========================================================
# STEP 6: SPLIT DATASET
# 80% TRAINING AND 20% TESTING
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))


# ==========================================================
# STEP 7: FEATURE SCALING
# ==========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFEATURE SCALING COMPLETED!")


# ==========================================================
# STEP 8: CREATE KNN MODEL
# ==========================================================

model = KNeighborsClassifier(n_neighbors=5)


# ==========================================================
# STEP 9: TRAIN THE MODEL
# ==========================================================

model.fit(X_train_scaled, y_train)

print("\nKNN MODEL TRAINED SUCCESSFULLY!")


# ==========================================================
# STEP 10: PREDICT TEST DATA
# ==========================================================

y_pred = model.predict(X_test_scaled)


# ==========================================================
# STEP 11: MODEL PERFORMANCE EVALUATION
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n" + "=" * 60)
print("              MODEL PERFORMANCE")
print("=" * 60)

print("Accuracy  :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall    :", round(recall * 100, 2), "%")
print("F1 Score  :", round(f1 * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# ==========================================================
# STEP 12: MODEL PERFORMANCE GRAPH
# ==========================================================

metrics = {
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1 Score": f1 * 100
}

plt.figure(figsize=(8, 5))

plt.bar(metrics.keys(), metrics.values())

plt.title("KNN Model Performance")
plt.xlabel("Performance Metrics")
plt.ylabel("Score (%)")

plt.ylim(0, 100)

for i, value in enumerate(metrics.values()):
    plt.text(
        i,
        value + 0.3,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig("outputs/model_performance.png", dpi=300)

print("\nMODEL PERFORMANCE GRAPH SAVED!")

plt.show()
plt.close()


# ==========================================================
# STEP 13: CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

plt.figure(figsize=(14, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Crop Recommendation - KNN Confusion Matrix")
plt.xlabel("Predicted Crop")
plt.ylabel("Actual Crop")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)

print("\nCONFUSION MATRIX SAVED SUCCESSFULLY!")

plt.show()
plt.close()


# ==========================================================
# STEP 14: USER INPUT
# ==========================================================

print("\n" + "=" * 60)
print("                 CROP PREDICTION")
print("=" * 60)

print("\nEnter the soil and weather details below:")

try:

    nitrogen = float(input("\nEnter Nitrogen (N): "))

    phosphorus = float(input("Enter Phosphorus (P): "))

    potassium = float(input("Enter Potassium (K): "))

    temperature = float(input("Enter Temperature (Celsius): "))

    humidity = float(input("Enter Humidity (%): "))

    ph = float(input("Enter Soil pH: "))

    rainfall = float(input("Enter Rainfall (mm): "))


    # ======================================================
    # STEP 15: INPUT VALIDATION
    # ======================================================

    if not (0 <= ph <= 14):
        raise ValueError("Soil pH must be between 0 and 14.")

    if not (0 <= humidity <= 100):
        raise ValueError("Humidity must be between 0 and 100.")

    if min(nitrogen, phosphorus, potassium, temperature, rainfall) < 0:
        raise ValueError("Values cannot be negative.")


    # ======================================================
    # STEP 16: PREPARE USER INPUT
    # ======================================================

    user_data = pd.DataFrame(
        [[
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        ]],
        columns=X.columns
    )


    # ======================================================
    # STEP 17: FEATURE SCALING
    # ======================================================

    user_scaled = scaler.transform(user_data)


    # ======================================================
    # STEP 18: CROP PREDICTION
    # ======================================================

    prediction = model.predict(user_scaled)

    print("\nCrop prediction completed!")


    # ======================================================
    # STEP 19: TOP 5 CROP PREDICTION GRAPH
    # ======================================================

    probabilities = model.predict_proba(user_scaled)[0]

    top_indices = probabilities.argsort()[-5:][::-1]

    top_crops = model.classes_[top_indices]

    top_probabilities = probabilities[top_indices] * 100

    plt.figure(figsize=(9, 5))

    plt.bar(top_crops, top_probabilities)

    plt.title("Top 5 Crop Prediction Probabilities")
    plt.xlabel("Crop Names")
    plt.ylabel("Probability (%)")

    plt.ylim(0, 100)

    for i, value in enumerate(top_probabilities):
        plt.text(
            i,
            value + 1,
            f"{value:.1f}%",
            ha="center"
        )

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig("outputs/prediction_output.png", dpi=300)

    print("\nPREDICTION OUTPUT GRAPH SAVED!")

    plt.show()
    plt.close()


    # ======================================================
    # STEP 20: DISPLAY FINAL RESULT
    # ======================================================

    print("\n" + "=" * 60)
    print("                 PREDICTION RESULT")
    print("=" * 60)

    print("\nRecommended Crop:", prediction[0])

    print("\nCrop prediction completed successfully!")


except ValueError as error:

    print("\nINPUT ERROR:", error)

except Exception as error:

    print("\nAN ERROR OCCURRED:", error)


# ==========================================================
# END OF PROGRAM
# ==========================================================

print("\n" + "=" * 60)
print("       THANK YOU FOR USING OUR SYSTEM!")
print("=" * 60)
