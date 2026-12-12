# 🌾 AgriSupply AI – AI-Driven Agricultural Supply Chain Optimization

AgriSupply AI is a machine learning-based agricultural supply chain optimization prototype designed to support better inventory planning and reduce potential food spoilage.

The application uses machine learning models to predict agricultural demand and spoilage rates, then generates actionable recommendations to help users make informed procurement and inventory decisions.

## 🚀 Features

- **Demand Prediction:** Predicts expected agricultural product demand using a trained machine learning model.
- **Spoilage Prediction:** Estimates potential spoilage rates to support better inventory planning.
- **Smart Recommendations:** Generates procurement and inventory recommendations based on prediction results.
- **Interactive Dashboard:** Displays predictions, recommendations, dataset insights, and model performance.
- **Model Evaluation:** Provides model comparison and evaluation metrics.
- **Data Validation:** Checks input dataset quality before processing.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| Data Visualization | Matplotlib |
| Dataset | CSV |

## 📂 Project Structure

```text
AI_Agriculture_Supply_Chain/
│
├── app.py
├── train_model.py
│
├── src/
│   ├── data_validation.py
│   ├── model_utils.py
│   └── decision_engine.py
│
├── data/
│   └── agriculture_supply_chain.csv
│
├── models/
│   ├── demand_model.pkl
│   └── spoilage_rate_model.pkl
│
├── reports/
│   ├── model_evaluation.json
│   ├── model_comparison.csv
│   └── figures/
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/mitalipaliwal0825/AgriSupply-AI.git
```

### 2. Navigate to the project folder

```bash
cd AgriSupply-AI
```

### 3. Create a virtual environment

```bash
python3.11 -m venv .venv
```

### 4. Activate the environment

**For macOS / Linux:**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the machine learning models

```bash
python train_model.py
```

### 7. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🧠 Machine Learning Approach

The project uses separate machine learning models for two prediction tasks:

1. **Demand Forecasting:** Estimates the expected demand for agricultural products.
2. **Spoilage Rate Prediction:** Estimates the spoilage rate to help identify potential inventory risks.

The prediction outputs are passed to a rule-based decision engine that generates recommendations related to procurement and inventory management.

## 📊 Dashboard Modules

- Overview and Recommendations
- Prediction Details
- Dataset Insights
- Model Performance

## 🎯 Project Objective

The primary objective is to demonstrate how machine learning can support agricultural supply chain decision-making by providing demand estimates, spoilage predictions, and inventory-related recommendations.

## 🔮 Future Improvements

- Integrate real-time agricultural market data.
- Develop a React-based frontend.
- Build a FastAPI backend for model serving.
- Integrate a MongoDB database.
- Explore advanced time-series forecasting techniques.
- Add real-time weather and transportation data.
- Develop more advanced cost and route optimization features.

## ⚠️ Limitations

- The current prototype uses a synthetic dataset.
- Predictions depend on the quality and patterns of the training data.
- Recommendations are generated using predefined rules.
- The system does not currently use live market, weather, or sensor data.

## 👩‍💻 Author

**Mitali Paliwal**

B.Tech – Computer and Communication Engineering  
Manipal University Jaipur

GitHub: [@mitalipaliwal0825](https://github.com/mitalipaliwal0825)

---

*Built as an academic machine learning project to explore AI-driven agricultural supply chain decision-making.*
