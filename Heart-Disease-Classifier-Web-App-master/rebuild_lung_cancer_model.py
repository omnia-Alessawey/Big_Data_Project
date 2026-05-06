#!/usr/bin/env python3
"""Build Lung Cancer Classification Model using KNN"""

import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the data
print("Loading lung cancer data...")
df = pd.read_csv('lung_cancer_data.csv')
print(f"Data shape: {df.shape}")

# Replace categorical values
df = df.replace('M', 1)
df = df.replace('F', 0)
df = df.replace('YES', 1)
df = df.replace('NO', 0)
df = df.replace('yes', 1)
df = df.replace('no', 0)

# Convert all columns to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Handle missing values
df = df.fillna(0)

print(f"Features shape: {df.shape}")

# Prepare features and target
X = df.drop('LUNG_CANCER', axis=1)
y = df['LUNG_CANCER']

print(f"Features: {X.shape}")
print(f"Target: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]}")
print(f"Test set: {X_test.shape[0]}")

# Train KNN model
print("\nTraining KNN model...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Evaluate
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the model
print("\nSaving Lung Cancer model to lung_cancer_model.pkl...")
pickle.dump(knn, open('lung_cancer_model.pkl', 'wb'))
print("Model saved successfully!")
