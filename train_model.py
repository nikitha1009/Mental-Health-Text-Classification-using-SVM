import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings

warnings.filterwarnings("ignore")

print("Loading dataset...")

# Load dataset
data = pd.read_csv("dataset.csv.csv")

if "Unique_ID" in data.columns:
    data = data.drop(columns=["Unique_ID"])

data = data.dropna()

X = data["text"]
y = data["status"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train
model = LinearSVC(class_weight="balanced")
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL EVALUATION RESULTS")
print("==============================")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("==============================\n")

# Save model (professional step)
joblib.dump(model, "mental_health_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model saved successfully.")
print("\nStarting Prediction System...\n")

# Prediction loop
while True:
    user_input = input("Enter text (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Exiting system...")
        break

    user_tfidf = vectorizer.transform([user_input])
    prediction = model.predict(user_tfidf)[0]

    print("Predicted Category:", prediction)
    print("-" * 40)
