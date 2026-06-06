import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

# Download tokenizer data
nltk.download('punkt')

# Load dataset
df = pd.read_csv("sentiment_data.csv")

# Text preprocessing
def preprocess(text):
    text = text.lower()                     # Convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Remove special characters
    tokens = word_tokenize(text)            # Tokenization
    return " ".join(tokens)

# Apply preprocessing
df["text"] = df["text"].apply(preprocess)

# Features and labels
X = df["text"]
y = df["sentiment"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predict on test data
y_pred = model.predict(X_test_vec)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, pos_label="Positive")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1 Score:", round(f1, 2))

# CLI for sentiment prediction
while True:
    user_input = input("\nEnter text (type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Program Ended.")
        break

    cleaned_text = preprocess(user_input)
    text_vec = vectorizer.transform([cleaned_text])

    prediction = model.predict(text_vec)[0]

    print("Predicted Sentiment:", prediction)