import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic data
n_samples = 5000

# Features
payment_history = np.random.randint(0, 11, n_samples) # 0 to 10
income_level = np.random.randint(20000, 150000, n_samples) # 20k to 150k
outstanding_debts = np.random.randint(0, 60000, n_samples) # 0 to 60k
credit_utilization = np.random.uniform(0.0, 1.0, n_samples) # 0% to 100%
loan_history = np.random.randint(0, 10, n_samples) # 0 to 9 loans

data = pd.DataFrame({
    'Payment_History': payment_history,
    'Outstanding_Debts': outstanding_debts,
    'Income_Level': income_level,
    'Credit_Utilization': credit_utilization,
    'Loan_History': loan_history
})

# Define target variable (Credit Risk: 1 for High Risk, 0 for Low Risk)
# We create some logical rules that the model can learn
risk = np.zeros(n_samples)

# High risk conditions
condition1 = (data['Credit_Utilization'] > 0.75) & (data['Income_Level'] < 60000)
condition2 = (data['Payment_History'] < 5)
condition3 = (data['Outstanding_Debts'] > data['Income_Level'] * 0.4)

risk[condition1 | condition2 | condition3] = 1

# Add some noise to make it realistic (not perfectly separable)
noise_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
risk[noise_idx] = 1 - risk[noise_idx] # Flip 5% of labels

data['Risk_Level'] = risk.astype(int)

# Split features and target
X = data.drop('Risk_Level', axis=1)
y = data['Risk_Level']

print(f"Dataset generated. Shape: {data.shape}")
print(f"Class balance (High Risk=1, Low Risk=0):\n{y.value_counts(normalize=True)}")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest model
print("Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the model
model_filename = 'model.joblib'
joblib.dump(model, model_filename)
print(f"Model saved successfully to {model_filename}")
