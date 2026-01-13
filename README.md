# Classification Metrics and ROC Curve Analysis

This project presents an experimental comparison of several binary classification models
using commonly applied evaluation metrics derived from the confusion matrix and the ROC curve.

## Overview
The goal of this project is to evaluate the effectiveness of selected classification models
on datasets with different class distributions, with particular focus on the impact of class
imbalance on model performance.

## Datasets
The experiments were conducted using three publicly available datasets:
- Pima Indians Diabetes
- Heart Disease
- Stroke Dataset (highly imbalanced)

## Models
The following classifiers were trained and evaluated:
- Logistic Regression
- Decision Tree
- Random Forest

## Evaluation Metrics
Model performance was assessed using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Key Findings
- For balanced datasets, most evaluation metrics provide consistent assessment of model quality.
- For highly imbalanced data, accuracy alone can be misleading.
- ROC-AUC reveals the ranking capability of classifiers even when recall is low.
- The Stroke Dataset demonstrates the limitations of standard classifiers when the positive class is rare.

## Requirements
- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib
