# IBM Telco Churn — ML Project

Predicting customer churn for a telecommunications company using machine learning. The goal is to identify customers at high risk of leaving the service to support targeted retention strategies.

---

## Business Problem

Customer churn is one of the most critical challenges in the telecommunications industry. Acquiring a new customer costs significantly more than retaining an existing one. This project builds a classification model capable of identifying customers likely to churn before they leave, enabling the business to take proactive action.

**Key questions:**
- What is the overall churn rate?
- Which customer characteristics are associated with higher churn risk?
- Can we predict churn with sufficient accuracy to support retention campaigns?

---

## Dataset

- **Source:** IBM Telco Customer Churn Dataset (Kaggle)
- **Size:** 7,043 customers, 21 features (7,032 after data cleaning)
- **Target variable:** `Churn` (Yes / No)
- **Churn rate:** 26.6%

---

## Project Structure

```
customer-churn-prediction/
│
├── data/
│   ├── raw/                    # Original dataset
│   ├── interim/                # Cleaned dataset (post-EDA, pre-encoding)
│   ├── processed/               # Train/test splits (scaled and unscaled)
│   └── predictions/             # Final CSV with model predictions
│
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb  # Encoding, scaling, train/test split
│   └── 03_modeling.ipynb       # Model training and evaluation
│
├── models/                     # Saved model and scaler (.pkl)
├── images/                     # Visualizations
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Methodology

### 1. Exploratory Data Analysis
- Audit of data quality: missing values, duplicates, data types
- Investigation of 11 hidden missing values in `TotalCharges` (stored as empty strings, not NaN). All occurred exclusively among customers with `tenure = 0`, classified as MAR (Missing At Random) and confirmed via a Mann-Whitney U test. The affected records were removed, since imputing `TotalCharges` from `MonthlyCharges` would require assuming a completed billing cycle that tenure = 0 does not guarantee. At 0.16% of the dataset, removal had negligible impact.
- Univariate and bivariate analysis of numerical and categorical variables
- Correlation analysis revealing multicollinearity between `TotalCharges`, `tenure`, and `MonthlyCharges`
- Cleaned dataset exported to `data/interim/` as the input for preprocessing

### 2. Preprocessing
- Removal of `customerID` (non-predictive identifier) and `TotalCharges` (multicollinearity: r=0.83 with tenure; confirmed to slightly improve ROC-AUC when excluded)
- Target encoding (`Churn`: Yes/No → 1/0)
- **Train/test split performed before categorical encoding** (80/20, stratified on target) to strictly isolate the test set
- One-hot encoding via `OneHotEncoder` (scikit-learn), **fit exclusively on the training set** and applied to both train and test sets — avoiding any leakage of category structure from test to train, and guaranteeing identical column dimensions between both sets
- Feature scaling with `StandardScaler`, fit on train and applied to test, saved separately for use with Logistic Regression
- Both scaled and unscaled versions of the processed datasets are saved, since Random Forest does not require scaling while Logistic Regression does

### 3. Modeling
Four models were trained and evaluated:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (default) | 0.7977 | 0.6378 | 0.5508 | 0.5911 | 0.8388 |
| **Logistic Regression (balanced)** | **0.7410** | **0.5079** | **0.7781** | **0.6146** | **0.8382** |
| Random Forest (default) | 0.7885 | 0.6310 | 0.4893 | 0.5512 | 0.8209 |
| Random Forest (balanced) | 0.7878 | 0.6307 | 0.4840 | 0.5477 | 0.8205 |

**Selected model:** Logistic Regression with `class_weight='balanced'`

Cross-validation (5-fold) confirmed stable generalization: mean ROC-AUC = 0.844 (±0.014).

---

## Results

### Model Performance
The selected model achieves a **ROC-AUC of 0.8382** and detects **77.8% of churners** (recall), identifying nearly 4 out of 5 customers at risk of leaving.

### Key Findings

**Factors that increase churn risk:**
- Fiber optic internet service (strongest predictor, coefficient: +0.81)
- Electronic check payment method
- Paperless billing
- Streaming TV and Movies subscriptions

**Factors that reduce churn risk:**
- Long-term contracts (one year and two year)
- Higher tenure — longer-standing customers are significantly more loyal
- Online Security subscription
- Having dependents

### Business Recommendations
- **Convert month-to-month customers to annual contracts** — contract type is the most actionable retention lever identified by the model
- **Investigate fiber optic service** — the high churn rate may reflect a gap between pricing and perceived value
- **Promote add-on services** (Online Security, Tech Support) as retention tools
- **Target electronic check and paperless billing customers** with proactive outreach campaigns

---

## Technologies

- Python 3.14
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- scipy
- joblib
- Jupyter Notebook

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/AlexanderSc21/customer-churn-prediction.git

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
# 01_eda.ipynb → 02_preprocessing.ipynb → 03_modeling.ipynb
```

---

## Author

Alexander Sinte  
[GitHub](https://github.com/AlexanderSc21) · [LinkedIn](https://www.linkedin.com/in/alexandersintecobenas)