Sentiment Analysis Tool

Overview

This project is a Sentiment Analysis Tool built using Python and Machine Learning. It analyzes text input and predicts whether the sentiment is Positive or Negative.

Features

- Load labeled text data from a CSV file
- Text preprocessing (cleaning and tokenization)
- TF-IDF feature extraction
- Naive Bayes classifier for sentiment prediction
- Model evaluation using Accuracy and F1 Score
- Command Line Interface (CLI) for user interaction

Technologies Used

- Python
- Pandas
- NLTK
- Scikit-learn

Project Structure

SentimentAnalysis/

├── sentiment_analysis.py

├── sentiment_data.csv

└── README.md

How to Run

1. Install required libraries:

pip install pandas scikit-learn nltk

2. Run the program:

python sentiment_analysis.py

3. Enter text when prompted and view the predicted sentiment.

Example

Input:
I love this product

Output:
Predicted Sentiment: Positive

Input:
This service is terrible

Output:
Predicted Sentiment: Negative
