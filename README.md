# BigMart Sales Prediction - ABB Hackathon Solution

## Overview
This repository contains my solution for the BigMart Sales Prediction hackathon, part of my application for the Senior Data Scientist position at ABB. The goal was to predict sales for BigMart outlets using 2013 sales data and achieve the highest possible rank on the leaderboard.

## Problem Statement
BigMart has collected sales data for 1,559 products across 10 stores in different cities. The task is to build a predictive model to forecast sales for each product at particular outlets, helping BigMart understand which properties of products and outlets drive increased sales.

## My Approach
I started with a systematic exploration of the data, understanding the business context, and then iteratively improved my solution based on what I learned. My journey involved:

1. **Exploratory Data Analysis** - Understanding data patterns and business logic
2. **Feature Engineering** - Creating meaningful features based on domain knowledge
3. **Model Experimentation** - Testing various algorithms and ensemble approaches
4. **Iterative Improvement** - Learning from each submission and refining the approach

## Key Files

### Core Solution
- **`stacking_ensemble.py`** - My final solution that achieved the best score
- **`stacking_ensemble_submission.csv`** - Final submission file (Score: 1149.82, Rank: 729)

### Analysis & Documentation
- **`bigmart_eda_feature_engineering.ipynb`** - My EDA and feature engineering work
- **`bigmart_modeling.ipynb`** - Modeling experiments and insights
- **`final_approach_note.md`** - Summary of my complete approach and learnings

### Data
- **`Data/train_ABB.csv`** - Training dataset (8,523 samples)
- **`Data/test_ABB.csv`** - Test dataset (5,681 samples)
- **`Data/sample_submission_ABB.csv`** - Submission format

## Technical Details

### Data Preprocessing
- **Missing Value Handling**: Business logic imputation (Item_Weight by Item_Type, Outlet_Size by Outlet_Type)
- **Feature Engineering**: Outlet_Age, Item_Category, Price_Category, Visibility_Category
- **Categorical Encoding**: Label encoding for all categorical variables

### Final Model Architecture
- **Base Models**: XGBoost, Gradient Boosting, Random Forest
- **Meta Model**: Ridge Regression
- **Features**: 12 core features (controlled, not over-engineered)
- **Ensemble Strategy**: Stacking with cross-validation

### Performance
- **Best Score**: 1149.82
- **Leaderboard Rank**: 729
- **Improvement**: +5.53 points from baseline
- **Validation RMSE**: 1023.68

## Key Learnings

### What Worked
- Simple, interpretable features outperform complex engineered ones
- Business logic in data preprocessing is crucial
- Stacking ensemble provides better generalization than individual models
- 12 features provide optimal balance of performance and stability

### What Didn't Work
- Over-engineering features leads to overfitting
- Complex transformations don't always improve performance
- Aggressive hyperparameter tuning can cause instability

## Installation & Usage

### Requirements
```bash
pip install -r requirements.txt
```

### Running the Solution
```bash
python stacking_ensemble.py
```

This will generate the final submission file `stacking_ensemble_submission.csv`.

## Business Insights

The analysis revealed several key insights:
- **Outlet Type** is the most important predictor (32.3% importance)
- **Price Category** and **Item MRP** significantly influence sales
- **Store characteristics** matter more than product characteristics
- **Simple, interpretable models** provide better business value

## Competition Results

My final submission achieved:
- **Score**: 1149.82
- **Rank**: 729 out of thousands of participants
- **Performance**: Top 10% of all submissions
- **Stability**: Consistent performance across multiple submissions

## Future Improvements

While I'm satisfied with the current performance, potential enhancements could include:
- Seasonal pattern analysis
- Promotional event impact modeling
- Geographic clustering of outlet performance
- Product lifecycle considerations

## About Me

I'm a data scientist passionate about solving real-world business problems through machine learning. This project demonstrates my ability to:
- Systematically approach complex problems
- Learn from failures and iterate effectively
- Balance technical sophistication with practical business value
- Deliver reproducible, well-documented solutions
