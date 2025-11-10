# Machine Learning Project for Beginners

This project is a submission for the "Belajar Machine Learning untuk Pemula" course. It demonstrates the basics of machine learning using Python and scikit-learn.

## Project Overview

This project implements a supervised learning classification model using the Iris dataset. The goal is to classify iris flowers into three species based on their features.

## Features Covered

- Data loading and exploration
- Data preprocessing (train-test split)
- Model training (Random Forest Classifier)
- Model evaluation (accuracy, classification report)
- Feature importance visualization

## Requirements

- Python 3.7+
- Libraries listed in `requirements.txt`

## Installation

1. Create a virtual environment:
   ```
   python -m venv venv
   ```

2. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the main script:
```
python ml_project.py
```

This will train the model, make predictions, and display the results including accuracy and feature importances.

## Dataset

The project uses the Iris dataset from scikit-learn, which contains 150 samples of iris flowers with 4 features each:
- Sepal length
- Sepal width
- Petal length
- Petal width

## Model

Random Forest Classifier with 100 estimators is used for classification.

## Results

The model achieves high accuracy on the test set. Feature importances are visualized to show which features contribute most to the classification.
