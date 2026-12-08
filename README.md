# Hotel Reservation Cancellation Prediction

DATA 3402 - Python for Data Science II

This project compares Logistic Regression and Random Forest models to predict hotel reservation cancellations using data from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7).


## Overview

Weighted Random Forest achieved the best validation ROC-AUC of 0.8693 compared to the majority-class baseline of 0.5000. The goal of this project was to predict hotel reservation cancellations using booking information and customer characteristics. I explored and preprocessed the data before comparing Logistic Regression and Random Forest models with and without class weighting. The selected model achieved an internal test accuracy of 80.08% and received public and private Kaggle ROC-AUC scores of 0.87691 and 0.87054, respectively.

## Summary of Work Done

### Data


### Data

The dataset was obtained from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7). The data is provided in CSV format.

- Labeled observations: 42,100
- Kaggle test observations: 28,068
- Predictor features: 17
- Numerical features: 10
- Categorical features: 7
- Target variable: `booking_status`

The target has two classes:

| Class | Observations | Percentage |
|---|---:|---:|
| 0 | 25,596 | 60.80% |
| 1 | 16,504 | 39.20% |

The labeled dataset was divided using stratified sampling with a random seed of 42 to maintain similar class proportions across the three subsets.

| Subset | Observations | Percentage |
|---|---:|---:|
| Training | 29,470 | 70% |
| Validation | 6,315 | 15% |
| Internal testing | 6,315 | 15% |

A detailed feature summary is available in [DataCleaning.ipynb](DataCleaning.ipynb).

The labeled dataset was divided into 70% training, 15% validation, and 15% testing using stratified sampling.


### Data Cleaning and Preprocessing

No missing values, duplicate IDs, or common unknown value codes were found. The `id` column was removed from the predictors because it only identifies individual reservations.

I found 562 groups with identical predictor values but conflicting target labels. These records were retained because removing them could discard valid observations.

Extreme numerical values and zero room prices were kept because they were not necessarily recording errors. For example, a zero room price could represent a complimentary booking.

Some reservations had no guests, no booked nights, or invalid calendar dates. I tested removing these records during model training, but this did not improve validation ROC-AUC.

Numerical features were standardized to bring them to a similar scale. Categorical features were one-hot encoded to avoid treating category codes as ordered numerical values.

After preprocessing, the number of features increased from 17 to 44. Preprocessing was fitted only on the training subset to prevent data leakage.

Further details are available in [DataCleaning.ipynb](DataCleaning.ipynb).

## Data Visualization


## Data Visualization

All 17 predictor features were examined using the training subset before preprocessing. Numerical features were compared using normalized histograms with the same bins for both classes. Categorical features were compared using percentages within each class.

### Lead Time

![Lead Time Distribution](figures/lead_time_distribution.png)

Class 1 reservations had a median lead time of 144 days compared to 64 days for Class 0. This suggests that lead time is useful for predicting cancellations.

### Arrival Date

![Arrival Date Distribution](figures/arrival_date_distribution.png)

The arrival day distributions are similar for both classes, suggesting that this feature alone may not be useful for separating them.

### Market Segment

| Market Segment | Class 0 (%) | Class 1 (%) |
|---|---:|---:|
| 0 | 43.00 | 19.68 |
| 1 | 50.24 | 79.24 |
| 2 | 4.89 | 0.93 |
| 3 | 0.25 | 0.10 |
| 4 | 1.62 | 0.05 |

Market segment category 1 is more common in Class 1 than in Class 0, suggesting that market segment provides useful predictive information.

The remaining feature distributions and observations are available in [DataVisualization.ipynb](DataVisualization.ipynb).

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

The problem is a binary classification task.

- Input: 17 features describing hotel reservations and customer characteristics.
- Output: The predicted probability of `booking_status = 1`.
- Primary evaluation metric: ROC-AUC, the metric used by the Kaggle competition.

Accuracy, precision, recall, and F1-score were also used to evaluate model performance.

## Models

I started with a majority-class baseline to establish a minimum performance benchmark.

Logistic Regression was chosen as a simple classification model. I first trained it using only lead time and then used all 17 predictors to see whether the additional features improved performance.

Random Forest was chosen because it can capture nonlinear relationships between features. Both Random Forest models used 100 trees and a random seed of 42.

I also tested balanced class weights for both Logistic Regression and Random Forest to investigate the effect of class imbalance.


## Training and Challenges

### Repeated Predictor Records

Some reservations had identical predictor values but different target labels. I used a group-based split to keep identical predictor records together. This experiment achieved a validation ROC-AUC of 0.8834 with no overlapping predictor groups between the new training and validation subsets.

However, this result is not directly comparable to the original validation score because the data split was different. The original internal test set contained 109 records with predictors identical to training records, which remains a limitation.

### Unusual Reservations

I tested removing 122 training observations with no guests, no booked nights, or invalid calendar dates. Validation ROC-AUC decreased from 0.8693 to 0.8686, so I retained these observations in the final model.

### Class Imbalance

Class 0 was more common than Class 1. Applying balanced class weights increased Random Forest recall from 0.7201 to 0.7658, while precision decreased from 0.7448 to 0.7276. The weighted model also achieved a slightly higher ROC-AUC.


## Performance Comparison

ROC-AUC was used as the primary evaluation metric because it measures how well the model distinguishes between the two classes across different classification thresholds. A ROC-AUC of 0.5 represents random ranking, while 1.0 represents perfect ranking.

### Validation Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 0.6079 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Single-Feature Logistic Regression | 0.7175 | 0.6998 | 0.4895 | 0.5760 | 0.7348 |
| Logistic Regression | 0.7819 | 0.7294 | 0.7056 | 0.7173 | 0.8510 |
| Weighted Logistic Regression | 0.7694 | 0.6768 | 0.7884 | 0.7284 | 0.8511 |
| Random Forest | 0.7935 | 0.7448 | 0.7201 | 0.7322 | 0.8680 |
| **Weighted Random Forest** | **0.7957** | **0.7276** | **0.7658** | **0.7462** | **0.8693** |
| Cleaned Weighted Random Forest | 0.7979 | 0.7294 | 0.7706 | 0.7494 | 0.8686 |

Weighted Random Forest was selected because it achieved the highest validation ROC-AUC, even though the cleaned model had slightly higher accuracy.

### Final Internal Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.8008 |
| Precision | 0.7382 |
| Recall | 0.7620 |
| F1-score | 0.7499 |
| ROC-AUC | 0.8687 |

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

The model correctly classified approximately 82.58% of Class 0 reservations and 76.20% of Class 1 reservations.

### ROC Curve

![ROC Curve](figures/roc_curve.png)

The ROC curve shows that the model performs better than random ranking. The internal test ROC-AUC of 0.8687 is also close to the validation score of 0.8693.

### Feature Importance

Lead time, average room price, and the number of special requests were the three most important predictors in the Random Forest model.

The detailed model results and feature importance plot are available in [MachineLearning.ipynb](MachineLearning.ipynb).

## Kaggle Submission

After evaluating the selected Weighted Random Forest model, I retrained it using all 42,100 labeled observations and generated predicted probabilities for the 28,068 Kaggle test observations.

| Kaggle Metric | ROC-AUC |
|---|---:|
| Public Score | 0.87691 |
| Private Score | 0.87054 |

The submission was accepted and scored after the competition deadline. An official leaderboard rank was not established.

Both scores were close to the internal test ROC-AUC of 0.8687, suggesting that the model performed consistently on unseen data.

[Kaggle Competition Leaderboard](https://www.kaggle.com/competitions/playground-series-s3e7/leaderboard)


## Conclusion

Random Forest performed better than Logistic Regression in terms of ROC-AUC. Applying class weights slightly improved Random Forest performance and helped identify more Class 1 reservations.

Lead time, average room price, and the number of special requests were the most important predictors in the selected model.

Removing unusual reservations did not improve validation ROC-AUC. The Kaggle results were also close to the internal test results, suggesting that the model generalizes reasonably well.

One limitation is the presence of identical predictor records across the original data splits.

## Future Work

- Test boosted tree models such as XGBoost.
- Tune Random Forest hyperparameters, including the number of trees and maximum tree depth.
- Use group-based cross-validation to avoid overlapping predictor records.
- Explore additional features, such as total guests and total booked nights.

## How to Reproduce Results

The project was developed using Python 3.13.3 and Jupyter Notebook.

1. Clone this repository or download it as a ZIP file.

2. Download `train.csv`, `test.csv`, and `sample_submission.csv` from the [Kaggle competition data page](https://www.kaggle.com/competitions/playground-series-s3e7/data).

3. Place the three CSV files in the main project directory. The datasets are not included in this repository.

4. Open a terminal in the project directory and create a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

5. Install the required packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

6. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

7. Run the following notebooks from top to bottom in this order:

   - [DataCleaning.ipynb](DataCleaning.ipynb)
   - [DataVisualization.ipynb](DataVisualization.ipynb)
   - [MachineLearning.ipynb](MachineLearning.ipynb)

8. The final notebook generates `submission.csv`, which can be uploaded to Kaggle.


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

