 <div align="center">

# 🏨 Hotel Booking Cancellation Prediction

### A Machine Learning & Statistical Analysis Project

*Predicting booking cancellations through data-driven insights and advanced machine learning techniques.*

This project was developed as part of the Machine Learning course at the **French University in Armenia (UFAR)**, under the academic supervision of [Dr. Varazdat Avetisyan](https://www.linkedin.com/in/varazdat-avetisyan-phd-66346650/), [Varuzhan Baghdasaryan](https://www.linkedin.com/in/varuzhan-baghdasaryan-74b064147/)

[![Google Drive](https://img.shields.io/badge/Google%20Drive-Project%20Files-34A853?style=for-the-badge&logo=googledrive&logoColor=white)](https://docs.google.com/document/d/19pY1WLS1NQ7e28RbOps5UuNrgQHdvaGP3SRbA1OClto/edit?usp=sharing)
[![Presentation](https://img.shields.io/badge/Presentation-View%20Slides-F4B400?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white)](https://ufar2020-my.sharepoint.com/:p:/g/personal/i24_baghunts_lina_etud_ufar_am/cQrzMdoampLZSrPkWUOLhVV2EgUDIo6UOw_jRFb7t9OnU7Zkww)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Open%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)]([https://colab.research.google.com/drive/1mjJKOMLvmOtxKROAT4ZNiz_kS_HUCx1c](https://colab.research.google.com/drive/1pCx0WUarOLV1gI2yWwG6ioQZvjT0BDFK))
[![Lovable](https://img.shields.io/badge/Lovable-Live%20Demo-FF4785?style=for-the-badge&logo=lovable&logoColor=white)](https://pixel-true-replica-builder.lovable.app/)

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-8B5CF6?style=flat-square)

---

[Overview](#-project-overview) •
[Dataset](#-dataset) •
[Methodology](#-methodology) •
[Models](#-machine-learning-models) •
[Evaluation](#-model-evaluation) •
[Installation](#-getting-started)

</div>

p.s data scrapping from https://www.timeanddate.com/holidays/portugal/

---

## 📖 Project Overview

Hotel booking cancellations represent a significant operational and financial challenge within the hospitality industry. Unexpected cancellations can lead to revenue losses, inefficient resource allocation, empty rooms, and difficulties in managing hotel occupancy.

This project develops a comprehensive machine learning pipeline to predict whether a hotel reservation is likely to be canceled, using historical booking data, statistical analysis, and supervised classification algorithms.

The project combines exploratory data analysis, statistical hypothesis testing, feature engineering, hyperparameter optimization, and model explainability to develop a reproducible predictive modeling framework.

> **Research Question:** Can machine learning accurately predict hotel booking cancellations using information available at the time of reservation?

---

## 🎯 Project Objectives

- Identify the main factors associated with hotel booking cancellations.
- Explore customer behavior and historical reservation patterns.
- Investigate statistical relationships between booking characteristics and cancellation outcomes.
- Develop and compare multiple machine learning classification models.
- Optimize model performance through hyperparameter tuning.
- Minimize data leakage and improve model generalizability.
- Evaluate predictive performance using independent test data.
- Provide interpretable insights that support hotel management decisions.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Technology Stack](#-technology-stack)
- [Methodology](#-methodology)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Statistical Analysis](#-statistical-analysis)
- [Feature Engineering](#-feature-engineering)
- [Machine Learning Models](#-machine-learning-models)
- [Hyperparameter Optimization](#-hyperparameter-optimization)
- [Model Evaluation](#-model-evaluation)
- [Model Explainability](#-model-explainability)
- [Project Outputs](#-project-outputs)
- [Business Applications](#-business-applications)
- [Getting Started](#-getting-started)
- [Limitations and Future Work](#-limitations-and-future-work)
- [References](#-references)

---

## 📊 Dataset

The project uses the **Hotel Booking Demand Dataset**, which contains historical reservation information from two Portuguese hotels: a city hotel and a resort hotel.

| Attribute | Description |
|---|---|
| Original observations | 119,390 reservations |
| Problem type | Binary classification |
| Target variable | `is_canceled` |
| Target class 0 | Reservation not canceled |
| Target class 1 | Reservation canceled |
| Hotel types | City Hotel and Resort Hotel |
| Data categories | Numerical and categorical |
| Prediction time | Initial reservation |

### Dataset Sources

[![Kaggle](https://img.shields.io/badge/Kaggle-View%20Dataset-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
[![GitHub](https://img.shields.io/badge/TidyTuesday-Dataset-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11)
[![Research Paper](https://img.shields.io/badge/Research%20Paper-DOI-B31B1B?style=for-the-badge&logoColor=white)](https://doi.org/10.1016/j.dib.2018.11.126)

The notebook implements an automatic data-loading mechanism with multiple fallback sources:

1. Kaggle dataset download.
2. Public TidyTuesday dataset.
3. Locally available CSV files.

### External Data Collection

The project also implements web scraping to collect historical Portuguese national holiday information from [Time and Date](https://www.timeanddate.com/holidays/portugal/).

External holiday data is used for contextual exploratory analysis rather than as an unverified predictive feature.

---

## 🛠 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical hypothesis testing |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting classification |
| LightGBM | Efficient gradient boosting |
| BeautifulSoup | Web scraping |
| Requests | External data collection |
| KaggleHub | Dataset acquisition |
| Joblib | Model serialization |
| Google Colab | Development and experimentation |
| Jupyter Notebook | Interactive research documentation |

---

## 🔬 Methodology

The project follows a structured, end-to-end machine learning workflow.

```mermaid
flowchart TD
    A[Data Collection] --> B[Data Quality Assessment]
    B --> C[Data Cleaning]
    C --> D[Data Leakage Audit]
    D --> E[Feature Engineering]
    E --> F[Group-Aware Data Splitting]
    F --> G[Exploratory Data Analysis]
    G --> H[Statistical Hypothesis Testing]
    H --> I[Preprocessing Pipeline]
    I --> J[Model Training]
    J --> K[Hyperparameter Optimization]
    K --> L[Validation and Model Selection]
    L --> M[Threshold Optimization]
    M --> N[Final Test Evaluation]
    N --> O[Model Explainability]
    O --> P[Prediction and Model Export]

    style A fill:#2563eb,color:#fff
    style F fill:#7c3aed,color:#fff
    style J fill:#0891b2,color:#fff
    style N fill:#ea580c,color:#fff
    style P fill:#16a34a,color:#fff
```

### Data Cleaning and Preprocessing

The preprocessing stage includes:

- Missing value identification and treatment.
- Duplicate observation analysis.
- Invalid reservation detection.
- Date conversion and validation.
- Numerical feature standardization.
- Categorical feature encoding.
- Rare category grouping.
- Median imputation for numerical variables.
- Most-frequent imputation for categorical variables.

All trainable preprocessing transformations are implemented inside Scikit-learn pipelines to reduce the risk of data leakage.

### Data Splitting Strategy

The dataset is divided using **StratifiedGroupKFold**, preserving class proportions as closely as possible while keeping identical selected predictor profiles within the same partition.

| Partition | Proportion | Purpose |
|---|---:|---|
| Training set | 60% | Model training and cross-validation |
| Validation set | 20% | Model selection and threshold optimization |
| Test set | 20% | Independent final evaluation |

```mermaid
pie showData
    title Dataset Partitioning
    "Training" : 60
    "Validation" : 20
    "Testing" : 20
```

A fixed random seed of `42` is used to improve reproducibility.

---

## 📈 Exploratory Data Analysis

Exploratory Data Analysis is conducted to understand the structure of the dataset and investigate patterns associated with booking cancellations.

The analysis examines:

- Target variable distribution.
- Hotel-specific cancellation rates.
- Lead time distributions.
- Average Daily Rate (ADR).
- Seasonal reservation patterns.
- Monthly cancellation trends.
- Customer types.
- Market segments.
- Deposit types.
- Geographical distribution of customers.
- Correlations between numerical variables.
- Interactions between hotel type and booking lead time.
- Potential holiday-related patterns.

### Visualization Techniques

| Visualization | Purpose |
|---|---|
| Bar charts | Compare categorical variables |
| Histograms | Analyze feature distributions |
| Heatmaps | Examine correlations and interactions |
| Line charts | Identify temporal patterns |
| Distribution plots | Compare canceled and non-canceled reservations |

Outcome-dependent exploratory analysis is performed using training data to preserve the independence of the final test set.

---

## 📐 Statistical Analysis

Statistical hypothesis testing is performed to investigate relationships between reservation characteristics and cancellation behavior.

| Statistical Method | Purpose |
|---|---|
| Welch's t-test | Compare average lead time between cancellation groups |
| Mann–Whitney U test | Compare lead time distributions |
| Chi-square test | Investigate associations between categorical variables and cancellation |
| Cohen's d | Measure the magnitude of numerical differences |
| Cramér's V | Measure the strength of categorical associations |
| Confidence intervals | Estimate uncertainty around observed differences |

The statistical significance level is set to:

**α = 0.05**

Statistical significance, effect sizes, and confidence intervals are considered together to provide a more meaningful interpretation of the findings.

Statistical associations are not interpreted as evidence of causation.

---

## ⚙️ Feature Engineering

New features are constructed from existing reservation characteristics to improve the representation of booking behavior.

| Engineered Feature | Description |
|---|---|
| Total stay nights | Combined weekday and weekend stay duration |
| Total guests | Combined number of adults, children, and babies |
| Booking month | Estimated month in which the reservation was made |
| Previous cancellation ratio | Historical cancellation behavior |
| Arrival date | Structured date representation |

### Data Leakage Prevention

Special attention is given to preventing the use of information that may not be available at the intended prediction time.

Examples of excluded predictive variables include:

- Final reservation status.
- Reservation status date.
- Assigned room type.
- Booking changes.
- Deposit type.
- Average Daily Rate.
- Waiting-list duration.
- Special requests.
- Required parking spaces.

Some excluded variables remain available for exploratory analysis but are not used by the conservative predictive model.

---

## 🤖 Machine Learning Models

The project evaluates eight supervised classification algorithms alongside a baseline classifier.

| Model | Approach |
|---|---|
| Dummy Classifier | Majority-class baseline |
| Logistic Regression | Linear classification |
| Decision Tree | Rule-based nonlinear classification |
| Random Forest | Ensemble learning |
| K-Nearest Neighbors | Distance-based classification |
| Gaussian Naive Bayes | Probabilistic classification |
| Multi-Layer Perceptron | Artificial neural network |
| XGBoost | Gradient boosting |
| LightGBM | Efficient gradient boosting |

### Model Selection

All candidate models are compared using a common preprocessing and evaluation framework.

The final model is selected according to the highest validation **F1-score**, with **ROC-AUC** used as a tie-breaking criterion.

This approach balances the ability to detect actual cancellations with the need to avoid incorrectly flagging confirmed reservations.

---

## 🔍 Hyperparameter Optimization

Hyperparameter tuning is conducted to improve model performance and identify appropriate model configurations.

### Grid Search

`GridSearchCV` systematically evaluates predefined hyperparameter combinations.

Applied to:

- Logistic Regression.

### Randomized Search

`RandomizedSearchCV` evaluates sampled hyperparameter combinations from a predefined search space.

Applied to:

- Random Forest.
- LightGBM.

### Optimized Parameters

| Model | Parameters |
|---|---|
| Logistic Regression | Regularization strength, class weight |
| Random Forest | Maximum depth, minimum leaf samples, class weight |
| LightGBM | Number of leaves, learning rate, number of estimators |

Hyperparameter optimization uses group-aware cross-validation on training data only.

---

## 📉 Model Evaluation

Model performance is assessed using multiple complementary classification metrics.

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted cancellations that actually occur |
| Recall | Proportion of actual cancellations successfully detected |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between classes across thresholds |
| Average Precision | Summary of precision-recall performance |
| Balanced Accuracy | Average recall across both classes |
| Brier Score | Assessment of probabilistic prediction accuracy |

### Evaluation Visualizations

The notebook generates:

- Confusion matrices.
- ROC curves.
- Precision-recall curves.
- Model comparison charts.
- Classification reports.
- Threshold performance curves.
- Probability calibration plots.

### Decision Threshold Optimization

Rather than automatically relying on a classification threshold of `0.5`, the project evaluates alternative thresholds using validation data.

The optimal threshold is selected according to validation F1-score and remains fixed during final test evaluation.

### Final Results

The final model, classification threshold, evaluation metrics, and hyperparameters are generated directly by the notebook.

Results can be accessed through the final evaluation section or the generated `final_metrics.json` file.

---

## 🧠 Model Explainability

Predictive accuracy alone is insufficient for understanding the behavior of a machine learning model.

The project implements **Permutation Feature Importance** to evaluate how individual variables contribute to predictive performance.

The explainability stage includes:

- Feature importance ranking.
- Analysis of influential reservation characteristics.
- False positive analysis.
- False negative analysis.
- Error distribution across hotel categories.

Feature importance provides insights into predictive relationships but does not establish causal relationships.

---

## 📁 Project Outputs

After successful notebook execution, the following artifacts are generated:

| File | Description |
|---|---|
| `hotel_cancellation_pipeline.joblib` | Trained classification pipeline, threshold, and feature schema |
| `model_comparison.csv` | Comparative model performance |
| `feature_importance.csv` | Ranked predictive feature importance |
| `final_metrics.json` | Final evaluation metrics and optimized parameters |
| `requirements.txt` | Environment dependencies and package versions |

The serialized pipeline supports reproducible predictions after applying the required feature engineering transformations.

---

## 💼 Business Applications

This project demonstrates how machine learning can support decision-making within the hospitality industry.

Potential applications include:

| Application | Business Benefit |
|---|---|
| Cancellation risk prediction | Identify high-risk reservations |
| Revenue management | Reduce potential financial losses |
| Occupancy forecasting | Improve room availability planning |
| Customer engagement | Support targeted reservation confirmations |
| Resource allocation | Improve operational efficiency |
| Overbooking management | Support informed inventory decisions |

The predictive system is intended to support human decision-making rather than automatically reject customer reservations.

---

## 🚀 Getting Started

### Option 1 — Google Colab

Google Colab is the recommended environment for running this project.

[![Open In Colab](https://colab.research.google.com/drive/1mjJKOMLvmOtxKROAT4ZNiz_kS_HUCx1c)]()

1. Open the project notebook in Google Colab.
2. Connect to the runtime.
3. Select **Runtime → Run all**.
4. Allow the notebook to download the required dataset.
5. Explore the generated visualizations, statistical results, and model evaluations.

### Option 2 — Local Installation

Clone or download this repository and open a terminal inside the project directory.

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost lightgbm kagglehub requests beautifulsoup4 joblib jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute all cells sequentially.

---

## 🔄 Reproducibility

The project incorporates several practices to improve experimental reproducibility:

- Fixed random seed.
- Explicit preprocessing pipelines.
- Group-aware dataset splitting.
- Training-only cross-validation.
- Independent validation and test partitions.
- Validation-based threshold optimization.
- Automated dependency version recording.
- Model serialization.
- Exported evaluation metrics.

---

## 🔮 Limitations and Future Work

Although the project provides a comprehensive predictive modeling framework, several limitations remain.

### Current Limitations

- Historical data is limited to two Portuguese hotels.
- Some recorded reservation characteristics may have changed after the initial booking.
- Historical booking-time snapshots are unavailable.
- External holiday data coverage requires further verification.
- The evaluation does not include independent chronological validation.

### Future Improvements

- Evaluate the model using newer reservation datasets.
- Implement chronological train-test splitting.
- Investigate probability recalibration techniques.
- Incorporate verified external economic and seasonal indicators.
- Develop cost-sensitive classification strategies.
- Create an interactive cancellation prediction dashboard.
- Deploy the trained model through a web application or API.
- Investigate model performance across additional hotels and geographical regions.

---

## 📚 References

1. António, N., de Almeida, A., & Nunes, L. (2019). *Hotel Booking Demand Datasets*. Data in Brief, 22, 41–49. [Research Paper](https://doi.org/10.1016/j.dib.2018.11.126)

2. [Hotel Booking Demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

3. [TidyTuesday — Hotel Booking Dataset](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11)

4. [Scikit-learn Documentation](https://scikit-learn.org/stable/)

5. [XGBoost Documentation](https://xgboost.readthedocs.io/)

6. [LightGBM Documentation](https://lightgbm.readthedocs.io/)

7. [Time and Date — Portuguese Holidays](https://www.timeanddate.com/holidays/portugal/)

---

<div align="center">

## 👩‍💻 Author

### Lina Baghunts

*Computer Science & Applied Mathematics*

*Machine Learning · Data Science · Statistical Analysis*

[![GitHub](https://img.shields.io/badge/GitHub-Lina%20Baghunts-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/linabaghunts67-dot)
[![LinkedIn](https://www.linkedin.com/in/lina-baghunts-914395339/)]()

---

### ⭐ If you find this project interesting, consider giving the repository a star!

*Developed as an academic machine learning project.*

![Made with Python](https://img.shields.io/badge/Made%20with-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Made with Love](https://img.shields.io/badge/Made%20with-♡-E91E63?style=flat-square)
![Academic Project](https://img.shields.io/badge/Academic%20Project-2026-6366F1?style=flat-square)

</div>
