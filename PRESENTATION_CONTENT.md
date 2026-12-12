# Presentation Content — AI-Driven Agricultural Supply Chain Optimization

## Slide 1 — Title
AI-Driven Agricultural Supply Chain Optimization Using Machine Learning
Third-Year B.Tech CSE Mini Project

## Slide 2 — Problem statement
- Demand changes across crops, regions, and seasons.
- Perishable produce can spoil during storage and transport.
- Shortages and excess stock can create operational challenges.
- A decision-support prototype can help compare scenarios.

## Slide 3 — Objectives
- Estimate demand and spoilage rate using regression models.
- Calculate wastage, usable supply, target stock, shortage, and surplus.
- Suggest inventory, storage, and transport actions.
- Present scenario results in a dashboard.

## Slide 4 — Architecture
User inputs → preprocessing → demand and spoilage model pipelines → rule-based decision engine → Streamlit dashboard.

## Slide 5 — Dataset
- 300 synthetic records and 12 columns.
- Includes crop, region, weather, demand, supply, logistics, storage, spoilage, and wastage fields.
- Validation checks required columns, missing values, duplicates, and ranges.
- Synthetic data is for demonstration only.

## Slide 6 — Algorithms
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Mean-prediction DummyRegressor baseline
- Crop and region are one-hot encoded; model selection uses five-fold CV on training data.

## Slide 7 — Current evaluation results
| Target | Selected model | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|
| Demand | Linear Regression | 15.547 | 20.065 | 0.772 |
| Spoilage rate | Linear Regression | 0.02075 | 0.02571 | 0.770 |

These results are from one held-out split of synthetic data. Spoilage errors are proportions, not units.

## Slide 8 — Decision engine
- Target stock = predicted demand × (1 + safety buffer).
- Expected wastage = supply × predicted spoilage rate.
- Usable supply = supply − expected wastage.
- Shortage/surplus are calculated against target stock.
- Thresholds are illustrative rules, not industry standards.

## Slide 9 — Dashboard demo
- Choose crop, region, month, weather, supply, distance, cost, and storage days.
- Run the analysis and review demand, spoilage, wastage, usable supply, and shortage.
- Review inventory, storage, and transport recommendations.

## Slide 10 — Testing
- Dataset schema and invalid-value checks.
- Decision formulas and boundary cases.
- Model loading, predictions, repeatability, and unseen categories.
- Run `python -m pytest -q`; browser-based visual verification remains a local step if unavailable in the build environment.

## Slide 11 — Limitations
- Synthetic data with a small sample.
- No external real-world validation.
- Some features may not be available at a real forecast cutoff.
- No live APIs, sensors, GPS, route planning, or mathematical cost optimiser.

## Slide 12 — Future scope and conclusion
- Replace synthetic data with verified observations.
- Use time-aware evaluation and broader validation.
- Add explainability and live data integrations when appropriate.
- Implement a genuine optimisation algorithm only if objective functions and constraints are defined.
- The prototype demonstrates ML estimates plus transparent rules; it is educational, not operationally validated.
