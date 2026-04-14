# NBA Draft & Performance Predictor

## Overview
NBA teams invest significant resources in evaluating Draft Combine measurements, yet the predictive value of these physical and athletic metrics relative to traditional evaluation methods remains unclear. This project examines whether anthropometric measurements (height, weight, wingspan, wingspan advantage, standing reach, BMI) and athletic testing results (maximum vertical leap, standing vertical leap, sprint time, lane agility time) improve predictions of NBA career success beyond draft position and college performance statistics.

## Research Question
Can NBA Draft Combine anthropometric measurements and athletic testing metrics, individually and in combination, improve predictions of player career success beyond draft position and college performance? Specifically, we evaluate whether these metrics improve forecasting of early NBA career outcomes, defined as average points, minutes, rebounds, and assists per game over the first five seasons.

## Data
The analysis uses data from 255 drafted players spanning from 2003 to 2013. The project relies on two primary datasets:
* **NBA Draft Combine Statistics:** Contains standardized physical measurements and athletic testing results from 738 combine participants.
* **NCAA Statistics and Draft Information:** Contains collegiate performance data (points, rebounds, assists, shooting percentages, etc.) and draft metadata for 545 drafted players.

## Methodology
We built two sets of predictive models:
1. **Baseline Models:** Utilized draft position, draft year, and college statistics.
2. **Final Models:** Added Combine measurements to the baseline features.

We used Ridge Regression with cross-validation and feature scaling to predict the four NBA performance metrics. Missing Combine data was handled through position-based median imputation. The models were evaluated using a time-based train-test split, training on the 2003-2010 drafts and testing on the 2011-2013 drafts.

## Key Findings
* **Feature Importance:** Combine measurements contributed approximately 31.5% of total feature importance on average across all target variables, indicating that physical and athletic attributes add a meaningful predictive signal.
* **Statistical Significance:** Despite the added signal, paired t-tests on model residuals showed that improvements in prediction accuracy were not statistically significant (p > 0.05 for all targets). 
* **Conclusion:** While Combine features contribute to predictions, the magnitude of improvement is limited by the already high predictive power of baseline features—especially draft position, which reflects comprehensive scouting evaluations—and the inherent unpredictability of NBA success.