# NBA Draft Prediction Model Documentation

## Overview

This document provides comprehensive documentation for the predictive modeling component of the NBA Draft Predictor project. The modeling approach compares two sets of models to evaluate whether NBA Draft Combine measurements improve predictions of player career success beyond traditional evaluation metrics (draft position and college statistics).

## Research Question

Can NBA Draft Combine anthropometric measurements and athletic testing metrics improve predictions of player career success beyond draft position and college performance?

We examine:
1. Whether anthropometric measurements (height, weight, wingspan, wingspan advantage, standing reach, BMI) and athletic testing results (maximum vertical leap, standing vertical leap, sprint time, lane agility time) add predictive value to baseline models
2. Whether combining both types of combine measurements provides additional improvement in forecasting NBA career outcomes

## Data Preparation

### Dataset Characteristics
- **Final Sample Size**: 255 players after merging and filtering
- **Time Period**: Draft classes 2003-2013
- **Data Sources**: 
  - NCAA statistics (545 players)
  - NBA Draft Combine measurements (738 players)
  - NBA per-season performance data (2,585 player-seasons)

### Target Variables
We predict four NBA performance metrics, each representing average performance over a player's first five NBA seasons:
- `avg_pts_per_game`: Average points per game
- `avg_mp_per_game`: Average minutes per game
- `avg_trb_per_game`: Average rebounds per game
- `avg_ast_per_game`: Average assists per game

### Data Quality Measures
- **Filtering**: Only players with at least 3 NBA seasons are included (provides more reliable target variables)
- **Missing Data**: Position-based median imputation for missing combine measurements (~8-10% missing for athletic tests)
- **Train-Test Split**: Time-based chronological split
  - **Training Set**: Draft years 2003-2010 (~180 players)
  - **Test Set**: Draft years 2011-2013 (~75 players)

This time-based approach simulates real-world prediction scenarios where we use historical data to predict future outcomes.

## Feature Engineering

### Baseline Model Features (11 features)
The baseline model uses only draft position and college statistics:

**Draft Information:**
- `draft_pick`: Draft position (1-60)
- `draft_yr`: Draft year (2003-2013)

**College Statistics:**
- `ppg`: Points per game
- `rpg`: Rebounds per game
- `apg`: Assists per game
- `spg`: Steals per game
- `bpg`: Blocks per game
- `fg_pct`: Field goal percentage
- `three_pt_pct`: Three-point percentage
- `ft_pct`: Free throw percentage
- `mpg`: Minutes per game

### Final Model Features (21 features)
The final model includes all baseline features plus combine measurements:

**Anthropometric Measurements (6 features):**
- `height_in`: Height in inches
- `weight_lb`: Weight in pounds
- `wingspan_in`: Wingspan in inches
- `wingspan_advantage`: Wingspan minus height (derived feature)
- `standing_reach_in`: Standing reach in inches
- `BMI`: Body Mass Index

**Athletic Testing Metrics (4 features):**
- `max_vert_in`: Maximum vertical leap in inches
- `stand_vert_in`: Standing vertical leap in inches
- `sprint_time`: Three-quarter court sprint time in seconds (lower = faster)
- `lane_time`: Lane agility time in seconds (lower = faster)

## Why Ridge Regression?

### The Problem: Small Sample Size Relative to Features

Our dataset presents a classic machine learning challenge:
- **Sample Size**: 255 players (after filtering to 3+ NBA seasons)
- **Number of Features**: 21 features in the final model
- **Sample-to-Feature Ratio**: ~12:1 (255 samples / 21 features)

This ratio is concerning for unregularized linear models. A common rule of thumb suggests at least 10-20 samples per feature for stable linear regression. With only ~12 samples per feature, we face a high risk of **overfitting**—where the model memorizes training data patterns rather than learning generalizable relationships.

### What is Overfitting?

Overfitting occurs when a model becomes too complex and captures noise in the training data rather than true underlying patterns. In our context, this would mean:
- The model performs well on training data (low training error)
- But performs poorly on unseen test data (high test error)
- Large, unstable coefficients that don't generalize

### Why Not Simple Linear Regression?

Simple Linear Regression (Ordinary Least Squares) would:
- Fit coefficients to minimize training error without constraints
- Allow coefficients to become arbitrarily large
- Be highly sensitive to multicollinearity (correlated features)
- Likely overfit given our sample-to-feature ratio

### Why Ridge Regression?

Ridge Regression addresses these issues through **L2 regularization**:

#### 1. L2 Regularization Penalty

Ridge Regression adds a penalty term to the loss function:

```
Loss = MSE + α × Σ(coefficient²)
```

Where:
- **MSE**: Mean Squared Error (standard regression loss)
- **α (alpha)**: Regularization strength (hyperparameter)
- **Σ(coefficient²)**: Sum of squared coefficients (L2 penalty)

This penalty:
- **Shrinks coefficients toward zero** without eliminating them entirely
- **Prevents large coefficients** that could overfit to training noise
- **Reduces model variance** at the cost of slight bias (bias-variance tradeoff)

#### 2. Handles Multicollinearity

Our features include correlated variables:
- Height, weight, and BMI are naturally correlated
- College statistics (ppg, rpg, apg) may be correlated
- Draft position may correlate with college performance

Ridge Regression:
- **Stabilizes coefficient estimates** when features are correlated
- **Redistributes importance** across correlated features rather than arbitrarily assigning large coefficients to one
- **Prevents coefficient explosion** that can occur with perfect or near-perfect multicollinearity

#### 3. Interpretability

Unlike more complex models (Random Forest, Neural Networks), Ridge Regression:
- **Maintains linear relationships** that are easy to interpret
- **Provides coefficient values** that directly indicate feature importance
- **Allows feature importance analysis** through scaled coefficients
- **Enables fair comparison** between baseline and final models (same model type)

#### 4. Cross-Validation for Optimal Regularization

We use **RidgeCV** (Ridge Regression with Cross-Validation):
- **Automatically selects optimal α** via 5-fold cross-validation
- **Tests multiple α values**: [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
- **Chooses α that minimizes cross-validation error**
- **Prevents manual hyperparameter tuning** and reduces overfitting to validation set

#### 5. Feature Scaling Requirement

Ridge Regression requires **StandardScaler** (feature standardization):
- **Why?** The L2 penalty treats all features equally. Without scaling:
  - Features with larger scales (e.g., weight in pounds: 180-280) would be penalized more
  - Features with smaller scales (e.g., field goal percentage: 0.4-0.5) would be penalized less
  - This creates unfair regularization

- **Solution**: Standardize all features to mean=0, std=1 before training
  - Ensures fair comparison across features
  - Makes regularization penalty consistent
  - Critical for proper Ridge Regression performance

### Why Not Other Regularization Methods?

**Lasso Regression (L1 regularization):**
- Sets some coefficients to exactly zero (feature selection)
- Less stable with correlated features
- We want to keep all features (both baseline and combine) for comparison

**Elastic Net (L1 + L2):**
- Combines benefits of both Lasso and Ridge
- More complex, requires tuning two hyperparameters
- Ridge is sufficient for our needs and simpler

**Random Forest / Gradient Boosting:**
- Non-linear models that could capture interactions
- Less interpretable (black box)
- Harder to compare baseline vs. final models fairly
- Would require different methodology for each model
- Our linear relationships are likely sufficient (supported by EDA)

### Summary: Ridge Regression Advantages

1. ✅ **Prevents overfitting** through L2 regularization
2. ✅ **Handles multicollinearity** in our feature set
3. ✅ **Maintains interpretability** for feature importance analysis
4. ✅ **Enables fair comparison** between baseline and final models
5. ✅ **Automatically tunes regularization** via cross-validation
6. ✅ **Works well with small sample sizes** relative to features

## Model Implementation

### Preprocessing Steps

1. **Feature Scaling**: All features standardized using `StandardScaler`
   ```python
   scaler = StandardScaler()
   X_train_scaled = scaler.fit_transform(X_train)
   X_test_scaled = scaler.transform(X_test)
   ```

2. **Missing Data Imputation**: Position-based median imputation for combine features
   - Missing values imputed with median for player's position group (Guard, Wing, Forward, Big)
   - Preserves relationship between position and physical attributes

### Model Training

**Baseline Model:**
```python
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

# Scale features
scaler_baseline = StandardScaler()
X_train_baseline_scaled = scaler_baseline.fit_transform(X_train_baseline)

# Train with cross-validation
model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], 
                 cv=5, 
                 scoring='neg_mean_squared_error')
model.fit(X_train_baseline_scaled, y_train)
```

**Final Model:**
- Same approach, but includes all 21 features (baseline + combine)
- Uses same RidgeCV parameters for fair comparison

### Model Evaluation

**Metrics Used:**
- **RMSE** (Root Mean Squared Error): Primary metric, penalizes large errors
- **MAE** (Mean Absolute Error): Average prediction error
- **R²** (Coefficient of Determination): Proportion of variance explained

**Evaluation Approach:**
- Separate models trained for each target variable (4 models total)
- Performance evaluated on held-out test set (2011-2013 drafts)
- Statistical significance testing via paired t-tests on residuals

## Key Results

### Feature Importance
- Combine measurements contribute **approximately 31.5%** of total feature importance on average across all target variables
- This indicates combine data adds meaningful predictive signal beyond draft position and college statistics

### Model Performance
- Final models show improvements over baseline models
- However, improvements in prediction accuracy are **not statistically significant** (p > 0.05 for all targets)
- This suggests:
  - Baseline features (especially draft position) are already highly predictive
  - Limited room for improvement given inherent unpredictability of NBA success
  - Combine features may capture similar information already encoded in draft position

### Interpretation
The apparent contradiction—meaningful feature importance but non-significant performance improvement—can be explained by:
1. Draft position already reflects teams' comprehensive evaluations (including combine data)
2. Sample size may be insufficient to detect small but real improvements
3. NBA success has high inherent unpredictability (noise floor)
4. Combine features may be correlated with information already in baseline features

## Model Improvements Implemented

To address initial poor model performance, we implemented:

1. **Feature Scaling**: Standardizing all features ensures fair comparison and proper Ridge Regression performance
2. **Regularization**: Ridge Regression with cross-validation prevents overfitting
3. **Target Filtering**: Only players with 3+ NBA seasons for more reliable targets
4. **Time-Based Validation**: Chronological train-test split simulates real-world prediction

These improvements significantly enhanced model stability and generalization performance.

## Limitations

1. **Sample Size**: 255 players limits statistical power
2. **Temporal Scope**: 2003-2013 data may not reflect modern NBA
3. **Model Complexity**: Linear models may miss non-linear relationships
4. **Selection Bias**: Voluntary combine attendance creates potential bias
5. **Missing Data**: 8-10% missingness in athletic tests despite imputation

## Future Directions

1. **Expanded Temporal Scope**: Include more recent draft classes (2014-2024)
2. **Position-Stratified Models**: Separate models for different positions
3. **Non-Linear Models**: Test Random Forest or Gradient Boosting for interactions
4. **Alternative Success Metrics**: All-Star appearances, contract value, advanced metrics
5. **Interaction Features**: Height × rebounding ability, etc.

## Conclusion

Ridge Regression was the optimal choice for this project because it:
- Addresses overfitting risk from small sample-to-feature ratio
- Handles multicollinearity in our feature set
- Maintains interpretability for feature importance analysis
- Enables fair comparison between baseline and final models
- Automatically tunes regularization strength via cross-validation

The modeling approach successfully demonstrates that combine measurements contribute meaningful predictive information (31.5% feature importance), even if the magnitude of improvement in prediction accuracy is modest. This provides valuable insights into the relative importance of different evaluation metrics in NBA draft assessment.

