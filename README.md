# Explainable Credit Risk Assessment Engine 💳📊

A predictive credit underwriting backend tool that analyzes customer details to determine loan default probability, integrated with visual feature justifications.

## 🌟 Key Features

*   **Classifier**: Trained a Random Forest Classifier using a financial dataset of credit features (Payment History, Outstanding Debts, Income Level, Credit Utilization, and historical loan profiles).
*   **Explainable AI**: Deployed a `SHAP` TreeExplainer integrated directly into the prediction loop. The API outputs predictive scores along with custom-drawn waterfall plots reflecting feature weights (e.g. debt-to-income limits).
*   **API Layer**: Served the trained model through a Flask backend endpoint (`/predict`).
*   **Web Dashboard**: A simple frontend interface to submit client features and view default probabilities and SHAP waterfalls.

---

## 🛠️ Tech Stack & Dependencies

*   **Backend**: Flask (Python)
*   **Data Science / ML**: `scikit-learn`, `pandas`, `numpy`, `joblib`, `matplotlib`
*   **Explainable AI (XAI)**: `shap`
*   **Frontend**: HTML5, CSS3 (Glassmorphism layout)

---

## 🚀 Running Locally

### 1. Setup Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
source venv/bin/activate  # On macOS/Linux
```

### 2. Install Dependencies
```bash
pip install flask pandas numpy scikit-learn joblib shap matplotlib
```

### 3. Run the App
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.
