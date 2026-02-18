# Mental Health Text Classification using SVM

This project builds a multi-class mental health classification system using TF-IDF and Linear SVM.

## Dataset
- 49,000+ mental health text samples
- Classes: Anxiety, Depression, Suicidal, Normal

## Model
- TF-IDF (Unigram + Bigram)
- Linear SVM with class balancing
- Accuracy: ~80%

## Features
- Real-time prediction
- Handles class imbalance
- Model saving using joblib

## How to Run

pip install -r requirements.txt
python train_model.py
