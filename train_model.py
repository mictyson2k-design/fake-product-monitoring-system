import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("reviews.csv")

# CLEAN COLUMN NAMES (IMPORTANT)
data.columns = data.columns.str.strip().str.lower()

print("Columns:", data.columns)   # Check columns

X = data['review']
y = data['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Convert text into numbers
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Save model
with open("model.pkl", "wb") as file:
    pickle.dump((model, vectorizer), file)

print("Model trained successfully!")