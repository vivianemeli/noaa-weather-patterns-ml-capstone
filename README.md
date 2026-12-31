# Decoding Weather Patterns & Forecasting Extremes: An End-to-End Machine Learning Capstone

## Project Overview

This project explores weather patterns and applies supervised and unsupervised machine learning techniques to NOAA weather data. The aim is to identify underlying patterns in weather measurements, detect unusual observations, estimate mean temperature, and classify rain/drizzle events.

The project covers data cleaning and exploratory analysis, clustering, dimensionality reduction, anomaly detection, regression and classification. It also investigates whether information from unsupervised learning can improve supervised model performance.

## Dataset

The project uses a NOAA weather dataset containing 1,000 daily observations from 205 weather stations, covering January to August 2025.

The dataset includes temperature measurements, atmospheric pressure, wind conditions, precipitation and weather-event indicators.

## Project Directory Structure

```text
3rd-semester-ml-capstone/
│
├── data/
│   └── nooa -1.csv
│
├── notebook/
│   └── [notebook_filename].ipynb
│
└── README.md
```

## Technologies and Dependencies

The project was developed using Python and Jupyter Notebook.

The main libraries used include:

- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook

### Installation

Clone the repository:

```bash
git clone https://github.com/vivianemeli/noaa-weather-patterns-ml-capstone
cd noaa-weather-patterns-ml-capstone
```

Install the required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook in the `notebook/` directory and run the cells sequentially.

**Note:** Ensure the dataset is placed in the `data/` directory so that the relative file path used in the notebook resolves correctly.

## Methodology

The project follows these main stages:

1. **Data Cleaning and Preparation:** Identification and treatment of NOAA sentinel values, missing observations and data-quality issues.
2. **Exploratory Data Analysis:** Examination of weather-variable distributions, relationships, trends and weather-event frequencies.
3. **Unsupervised Learning:** Application of K-means clustering, Principal Component Analysis (PCA) and Isolation Forest for anomaly detection.
4. **Supervised Learning:** Development of regression models to estimate mean temperature and classification models to predict rain/drizzle events.
5. **Bonus Experiment:** Integration of K-means cluster information into a classification model to assess its effect on predictive performance.
6. **Model Evaluation:** Comparison of model performance using appropriate regression and classification metrics.

## Model Results

The following table presents the initial model results. Tuned model results will be added after hyperparameter tuning and final evaluation.

### Regression: Mean Temperature Prediction

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge Regression (Baseline) | 1.012 | 1.391 | 0.997 |
| Random Forest Regressor (Baseline) | 1.207 | 1.802 | 0.995 |
| Tuned Model | TBD | TBD | TBD |

### Classification: Rain/Drizzle Prediction

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (Baseline) | 0.14 | 0.69 | 0.24 | 0.741 |
| Random Forest Classifier (Baseline) | 0.00 | 0.00 | 0.00 | 0.810 |
| Tuned Model | TBD | TBD | TBD | TBD |

*Note: Classification metrics are reported for the minority rain/drizzle class. The dataset contains only 8% positive observations, so accuracy alone is not sufficient for evaluating model performance.*

## Key Observations

- Ridge Regression performed better than Random Forest for mean temperature estimation using the selected features.
- Logistic Regression identified more rain/drizzle events at the default classification threshold, although it produced a high number of false positives.
- Random Forest achieved a higher ROC-AUC but failed to identify positive cases at the default threshold.
- Adding K-means cluster labels to Logistic Regression did not improve classification performance.

## Reproducibility

The notebook uses fixed random states for reproducible data splitting and model development. Preprocessing steps for supervised learning are incorporated into pipelines to prevent information leakage from the test set.

The notebook is organised into reusable functions to support consistent execution and reduce duplicated code.

## Limitations

The analysis is based on a relatively small dataset covering a limited period and number of weather stations. Missing observations, unusual station-pressure values and class imbalance also affect the interpretation of the results.


## Blog Post

A detailed discussion of the project, methodology, findings and lessons learned will be available here:

**[Read the full project blog post](https://medium.com/@vivianemeli/decoding-weather-patterns-what-can-machine-learning-really-tell-us-about-the-weather-b6d19b620520)**
