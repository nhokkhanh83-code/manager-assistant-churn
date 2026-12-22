import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from google import genai
from google.genai import types


# ==========================================
# PART 1: DATASET & MACHINE LEARNING (TASK 2)
# ==========================================

np.random.seed(42)
n_samples = 500

data = pd.DataFrame({
    "Tenure_Months": np.random.randint(1, 60, n_samples),
    "Monthly_Charges": np.round(
        np.random.uniform(20, 120, n_samples), 2
    ),
    "Support_Calls": np.random.randint(0, 10, n_samples),
    "Contract_Type": np.random.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        n_samples,
        p=[0.5, 0.3, 0.2],
    ),
})

churn_prob = (
    0.1
    + 0.35 * (data["Contract_Type"] == "Month-to-Month")
    + 0.05 * data["Support_Calls"]
    - 0.005 * data["Tenure_Months"]
)
churn_prob = np.clip(churn_prob, 0.05, 0.95)
data["Churn"] = (np.random.rand(n_samples) < churn_prob).astype(int)
data.to_csv("customer_data.csv", index=False)

X = data.drop("Churn", axis=1)
y = data["Churn"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            ["Tenure_Months", "Monthly_Charges", "Support_Calls"],
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["Contract_Type"],
        ),
    ]
)

ml_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100, random_state=42
            ),
        ),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
ml_pipeline.fit(X_train, y_train)

y_pred = ml_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print("MODEL PERFORMANCE")
print("================================")
print(f"Accuracy: {accuracy:.2%}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ==========================================
# VISUALIZATION 1: CHURN BY CONTRACT TYPE
# ==========================================

plt.figure(figsize=(8, 5))
sns.barplot(
    x="Contract_Type",
    y="Churn",
    hue="Contract_Type",
    data=data,
    palette="viridis",
    legend=False,
)
plt.title("Customer Churn Rate by Contract Type")
plt.ylabel("Churn Rate")
plt.xlabel("Contract Type")
plt.tight_layout()
plt.savefig("churn_by_contract.png")
plt.show()


# ==========================================
# VISUALIZATION 2: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# ==========================================
# VISUALIZATION 3: FEATURE IMPORTANCE
# ==========================================

rf_model = ml_pipeline.named_steps["classifier"]

feature_names = (
    ["Tenure_Months", "Monthly_Charges", "Support_Calls"]
    + list(
        ml_pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(["Contract_Type"])
    )
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_,
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x="Importance", y="Feature", data=importance_df)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()


# ==========================================
# PART 2: FUNCTION CALLING TOOLS (TASK 3)
# ==========================================

def analyze_business_data(metric: str = "summary") -> dict:
    """
    Analyze customer dataset and return business metrics.

    Args:
        metric: Type of analysis requested. Must be one of:
                'summary', 'churn_by_contract', or 'revenue'.
    """
    if metric == "churn_by_contract":
        churn_rates = {
            str(k): float(v)
            for k, v in data.groupby("Contract_Type")["Churn"]
            .mean()
            .round(4)
            .items()
        }
        return {"churn_rate_by_contract": churn_rates}

    elif metric == "revenue":
        total_mrr = float(round(data["Monthly_Charges"].sum(), 2))
        at_risk_mrr = float(
            round(data[data["Churn"] == 1]["Monthly_Charges"].sum(), 2)
        )
        return {
            "total_monthly_revenue": total_mrr,
            "revenue_at_risk_from_churn": at_risk_mrr,
        }

    else:
        return {
            "total_customers": int(len(data)),
            "overall_churn_rate": f"{data['Churn'].mean():.2%}",
            "average_monthly_charges": float(
                round(data["Monthly_Charges"].mean(), 2)
            ),
            "average_support_calls": float(
                round(data["Support_Calls"].mean(), 2)
            ),
        }


def predict_customer_churn(
    tenure_months: int,
    monthly_charges: float,
    support_calls: int,
    contract_type: str,
) -> dict:
    """
    Predict whether a customer will churn using the trained ML pipeline.

    Args:
        tenure_months: Number of months the customer has stayed.
        monthly_charges: Monthly fee in USD.
        support_calls: Number of support calls made.
        contract_type: Must be 'Month-to-Month', 'One Year', or 'Two Year'.
    """
    input_df = pd.DataFrame([{
        "Tenure_Months": tenure_months,
        "Monthly_Charges": monthly_charges,
        "Support_Calls": support_calls,
        "Contract_Type": contract_type,
    }])

    prediction = int(ml_pipeline.predict(input_df)[0])
    probability = float(ml_pipeline.predict_proba(input_df)[0][1])

    return {
        "will_churn": bool(prediction == 1),
        "churn_probability": f"{probability:.2%}",
        "recommendation": (
            "Offer a loyalty discount immediately."
            if prediction == 1
            else "Customer is stable."
        ),
    }


def get_model_performance() -> dict:
    """Return the test-set accuracy of the trained churn prediction model."""
    return {"accuracy": f"{accuracy:.2%}"}


def get_high_risk_customers() -> dict:
    """Return the count of high-risk Month-to-Month customers with 7 or more support calls."""
    risky = data[
        (data["Support_Calls"] >= 7)
        & (data["Contract_Type"] == "Month-to-Month")
    ]
    return {"high_risk_customers": int(len(risky))}


# ==========================================
# PART 3: AI CHATBOT (TASK 1)
# ==========================================

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")
)

chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=(
            "You are a professional AI Manager Assistant. "
            "Communicate naturally in English. "
            "Use available tools for business analytics, "
            "customer churn prediction, model performance evaluation, "
            "and risk assessment. "
            "Provide concise business recommendations."
        ),
        tools=[
            analyze_business_data,
            predict_customer_churn,
            get_model_performance,
            get_high_risk_customers,
        ],
        temperature=0.3,
    ),
)

print("\n=================================")
print("AI Manager Assistant is Ready!")
print("Type your question in English.")
print("Type 'exit' to quit.")
print("=================================\n")

while True:
    user_input = input("Manager (You): ").strip()

    if not user_input:
        continue

    if user_input.lower() in ["exit", "quit"]:
        print("AI Assistant: Goodbye! Have a productive day.")
        break

    try:
        response = chat.send_message(user_input)
        print(f"\nAI Assistant: {response.text}\n" + "-" * 50)
    except Exception as e:
        print(
            f"\n[API Error] {e}\n"
            "Please wait a few seconds and try again.\n" + "-" * 50
        )