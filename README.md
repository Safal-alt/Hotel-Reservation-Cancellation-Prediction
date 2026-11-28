# Hotel Reservation Cancellation Prediction

DATA 3402 - Python for Data Science II

This project uses machine learning to predict whether
a hotel reservation will be canceled.

## Overview
The objective of this project is to predict whether a hotel reservation will be canceled based on booking information and customer characteristics. The project involved data cleaning, exploratory data analysis, preprocessing, and machine learning. Logistic Regression and Random Forest models were evaluated with and without class weighting. Weighted Random Forest achieved the best validation ROC-AUC of 0.8693, with an internal test accuracy of 80.08%. The final model achieved a public Kaggle ROC-AUC of 0.87691 and a private ROC-AUC of 0.87054.

## Summary of Work Done

### Data

The dataset was obtained from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7).

- Training observations: 42,100
- Kaggle testing observations: 28,068
- Numerical features: 10
- Categorical features: 7
- Target variable: `booking_status`
- Classification type: Binary classification

The labeled dataset was divided into 70% training, 15% validation, and 15% testing using stratified sampling.

### Data Cleaning and Preprocessing

The dataset was examined for missing values, duplicate records, unusual values, and inconsistent reservations.

No missing values were found. The identifier column was excluded from the predictors. Numerical features were standardized, and categorical features were one-hot encoded.

After preprocessing, the number of predictor features increased from 17 to 44. Preprocessing was fitted only on the training subset to prevent data leakage.

## Data Visualization

All 17 predictor features were examined using normalized histograms and categorical percentage distributions.

### Class Distribution

![Class Distribution](figures/class_distribution.png)

The dataset contains 60.80% Class 0 observations and 39.20% Class 1 observations. Class weighting was investigated to address this imbalance.

### Lead Time

![Lead Time Distribution](figures/lead_time_distribution.png)

Lead time showed a noticeable difference between the two classes. A Logistic Regression model using only lead time achieved a validation ROC-AUC of 0.7348.

### Market Segment

![Market Segment](figures/market_segment_type_distribution.png)

Market segment category 1 was more common in Class 1 than in Class 0, suggesting that market segment contains useful predictive information.

### Feature Importance

![Feature Importance](figures/feature_importance.png)

Lead time, average room price, and the number of special requests were among the most important features according to the Random Forest model.

## Problem Formulation

The problem is formulated as a binary classification task.

- Input: Hotel reservation information and customer characteristics.
- Output: Predicted probability of reservation cancellation.
- Primary evaluation metric: ROC-AUC.

Additional evaluation metrics include accuracy, precision, recall, and F1-score.

## Models

The following model configurations were developed and evaluated:

- Majority-Class Baseline
- Single-Feature Logistic Regression
- Logistic Regression
- Weighted Logistic Regression
- Random Forest
- Weighted Random Forest
- Cleaned Weighted Random Forest

Random Forest was selected to investigate nonlinear relationships between the predictor features. Class weighting was used to evaluate the effect of class imbalance on model performance.

## Training and Challenges

One challenge was the presence of repeated predictor records with conflicting target labels. A group-based splitting experiment was conducted to investigate the effect of overlapping predictor records.

Another challenge was the presence of potentially invalid reservations, including reservations without guests, reservations without booked nights, and invalid calendar dates.

Removing 122 potentially invalid training observations slightly reduced validation ROC-AUC from 0.8693 to 0.8686. Therefore, the original observations were retained in the final model.

## Performance Comparison

| Model | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|
| Majority-Class Baseline | 0.6079 | 0.0000 | 0.5000 |
| Single-Feature Logistic Regression | 0.7175 | 0.5760 | 0.7348 |
| Logistic Regression | 0.7819 | 0.7173 | 0.8510 |
| Weighted Logistic Regression | 0.7694 | 0.7284 | 0.8511 |
| Random Forest | 0.7935 | 0.7322 | 0.8680 |
| Weighted Random Forest | 0.7957 | 0.7462 | 0.8693 |
| Cleaned Weighted Random Forest | 0.7979 | 0.7494 | 0.8686 |

Weighted Random Forest achieved the highest validation ROC-AUC and was selected as the final model.

### Final Internal Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.8008 |
| Precision | 0.7382 |
| Recall | 0.7620 |
| F1-score | 0.7499 |
| ROC-AUC | 0.8687 |

![Confusion Matrix](figures/confusion_matrix.png)

![ROC Curve](figures/roc_curve.png)

## Kaggle Submission

The selected Weighted Random Forest model was retrained using all 42,100 labeled observations. Predicted probabilities were generated for the 28,068 observations in the Kaggle testing dataset.

| Kaggle Metric | Score |
|---|---:|
| Public ROC-AUC | 0.87691 |
| Private ROC-AUC | 0.87054 |

The submission was successfully accepted and scored after the competition deadline. The Kaggle scores were close to the internal validation and testing scores.

## Conclusion

Weighted Random Forest performed best among the evaluated models based on validation ROC-AUC. Class weighting improved Random Forest performance slightly, while removing potentially invalid observations did not improve ROC-AUC.

Lead time, room price, and special requests were important predictors of reservation cancellation.

The successful Kaggle submission demonstrated that the complete machine learning workflow was functional.

## Future Work

- Explore boosted decision tree models such as XGBoost.
- Perform hyperparameter tuning.
- Investigate additional feature engineering techniques.
- Use cross-validation to obtain more reliable performance estimates.

## How to Reproduce Results

1. Download the dataset from the Kaggle competition page.
2. Place `train.csv`, `test.csv`, and `sample_submission.csv` in the project directory.
3. Install the required Python libraries.
4. Run `DataCleaning.ipynb`.
5. Run `DataVisualization.ipynb`.
6. Run `MachineLearning.ipynb`.
7. Upload the generated `submission.csv` to Kaggle.

## Repository Overview

- `README.md`: Project overview, methodology, and results.
- `DataCleaning.ipynb`: Data inspection, cleaning, and preprocessing.
- `DataVisualization.ipynb`: Exploratory data analysis and feature distributions.
- `MachineLearning.ipynb`: Model training, evaluation, and submission generation.
- `functions.py`: Reusable functions for splitting, preprocessing, and evaluation.
- `figures/`: Project visualizations.
- `requirements.txt`: Required Python libraries.
- `.gitignore`: Files excluded from the GitHub repository.

## Software Setup

The project was developed using Python and Jupyter Notebook.

Required libraries:

- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## References

- [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

