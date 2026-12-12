# 3-minute demo script

1. **Introduce the problem (20 sec):** “This project estimates agricultural demand and spoilage risk, then calculates stock indicators and practical suggestions. The included dataset is synthetic.”
2. **Explain architecture (20 sec):** “Inputs go through saved preprocessing-and-regression pipelines. A separate rule-based engine calculates inventory and handling recommendations.”
3. **Open the dashboard (30 sec):** Run `streamlit run app.py`; show crop, region, month, weather, supply, distance, cost, and storage inputs.
4. **Run a scenario (45 sec):** Choose values and click **Run AI analysis**. Point out predicted demand, spoilage percentage, target stock, expected wastage, usable supply, and shortage.
5. **Explain recommendations (30 sec):** “The recommendations use explicit thresholds. They are illustrative heuristics, not a mathematical optimiser.”
6. **Show evaluation (25 sec):** Open the Model performance tab and point out the model comparison, test MAE/RMSE/R², and actual-versus-predicted plots. The current run selected Linear Regression for both targets based on CV MAE. Metrics are from synthetic data only.
7. **Show tests (20 sec):** In a terminal run `python -m pytest -q`; the recorded run passed 12 tests.
8. **Close (10 sec):** “The next step is to use validated real observations and test generalisation on data from a different time period.”
