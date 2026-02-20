# AI-based Internship Recommendation System

## Overview
This app trains a TF-IDF + Logistic Regression model (with class imbalance handling) on the dataset
data/AI-based Career Recommendation System.csv and predicts the best internship domain from user input.

## Requirements
- Python 3.9+

Install:
`ash
pip install -r requirements.txt
`

## Run
`ash
python src/app.py
`

Then open: http://127.0.0.1:5000

## Notes
- Uses class_weight="balanced" in Logistic Regression.
- Uses Education + Skills + Domain during training to strengthen associations.
- Uses only Education + Skills for prediction.
