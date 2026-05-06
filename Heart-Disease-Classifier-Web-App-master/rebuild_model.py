#!/usr/bin/env python3
"""Rebuild the best model from the heart disease dataset"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline

# Load the data
print("Loading data...")
data = pd.read_csv('data.csv')
print(f"Data shape: {data.shape}")
print(f"Data columns: {list(data.columns)}")

# Prepare features and target
X = data.iloc[:, 0:13]  # All columns except the last one (target)
y = data.iloc[:, 13]    # Last column is the target

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Define models and parameters
models = {
    'KNN': {
        'model': KNeighborsClassifier(),
        'params': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }
    },
    'RandomForest': {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10]
        }
    },
    'SVM': {
        'model': SVC(random_state=42),
        'params': {
            'C': [0.1, 1, 10, 100],
            'kernel': ['linear', 'rbf', 'poly'],
            'gamma': ['scale', 'auto']
        }
    },
    'LogisticRegression': {
        'model': LogisticRegression(random_state=42, max_iter=1000),
        'params': {
            'C': [0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear']
        }
    }
}

best_accuracy = 0
best_model = None
best_model_name = None

# Train and evaluate each model with GridSearchCV
for name, config in models.items():
    print(f"\nTraining {name}...")
    
    # Create pipeline with scaler for models that benefit from it
    if name in ['KNN', 'SVM', 'LogisticRegression']:
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', config['model'])
        ])
        param_grid = {f'classifier__{k}': v for k, v in config['params'].items()}
    else:
        pipeline = config['model']
        param_grid = config['params']
    
    # Grid search
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Evaluate on test set
    y_pred = grid_search.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Best params: {grid_search.best_params_}")
    print(f"Test Accuracy: {accuracy:.4f}")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = grid_search.best_estimator_
        best_model_name = name

print(f"\nBest model: {best_model_name} with accuracy: {best_accuracy:.4f}")

# Final evaluation
print("\nFinal Evaluation:")
y_pred = best_model.predict(X_test)
print(f"Accuracy: {best_accuracy:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Cross-validation score
cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='accuracy')
print(f"\nCross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Save the best model
print(f"\nSaving best model ({best_model_name}) to model.pkl...")
pickle.dump(best_model, open('model.pkl', 'wb'))
print("Model saved successfully!")

# Also save to knn.pkl for compatibility
print("Also saving to knn.pkl...")
pickle.dump(best_model, open('knn.pkl', 'wb'))
print("Model saved to knn.pkl as well!")

print("\nModel rebuild complete!")
