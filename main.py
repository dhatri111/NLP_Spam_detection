#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 15:04:50 2025

@author: bolitho
"""

# nlp_spam_classifier.py

import pandas as pd
import numpy as np

import nltk
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


class NlpSpamProject:
    def __init__(self, csv_path: str):
         
        self.csv_path =  'data_collection/Youtube03-LMFAO.csv'
        self.df = None

        self.text_column = None
        self.label_column = None

        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

        self.count_vectorizer = CountVectorizer()
        self.tfidf_transformer = TfidfTransformer()
        self.classifier = MultinomialNB()

        self.X_counts = None
        self.X_tfidf = None
        self.y = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    # 1. Load data
    def load_data(self):
        self.df = pd.read_csv(self.csv_path)
        print("Data loaded. Shape:", self.df.shape)
        print(self.df.head())

    # 2. Basic exploration
    def basic_exploration(self, text_col: str, label_col: str):
        self.text_column = text_col
        self.label_column = label_col

        print("\n--- Basic Exploration ---")
        print("Columns:", self.df.columns)
        print(self.df[[self.text_column, self.label_column]].head())
        print("\nLabel distribution:")
        print(self.df[self.label_column].value_counts())
        self.df["comment_length"] = self.df[self.text_column].astype(str).str.len()
        print("\nComment length stats:")
        print(self.df["comment_length"].describe())

    # --- Cleaning helper ---
    def clean_text(self, text: str) -> str:
        text = str(text).lower()

        # Remove simple punctuation
        cleaned_chars = []
        for ch in text:
            if ch.isalnum() or ch.isspace():
                cleaned_chars.append(ch)
        text = "".join(cleaned_chars)

        tokens = text.split()

        filtered_tokens = []
        for token in tokens:
            if token not in self.stop_words:
                lemma = self.lemmatizer.lemmatize(token)
                filtered_tokens.append(lemma)

        return " ".join(filtered_tokens)

    # 3. Prepare data (clean + bag of words)
    def prepare_features(self):
        print("\n--- Cleaning text and building Bag-of-Words ---")
        self.df["clean_text"] = self.df[self.text_column].astype(str).apply(self.clean_text)

        self.X_counts = self.count_vectorizer.fit_transform(self.df["clean_text"])
        self.y = self.df[self.label_column].values

        print("X_counts shape (rows, features):", self.X_counts.shape)
        print("Sample feature names:", self.count_vectorizer.get_feature_names_out()[:20])

    # 5. Apply TF-IDF
    def apply_tfidf(self):
        print("\n--- Applying TF-IDF ---")
        self.X_tfidf = self.tfidf_transformer.fit_transform(self.X_counts)
        print("X_tfidf shape:", self.X_tfidf.shape)
        
    # 6 & 7. Shuffle and split (75/25)
    def shuffle_and_split(self, train_frac: float = 0.75, random_state: int = 42):
        print("\n--- Shuffling and splitting ---")
        df_indices = np.arange(self.X_tfidf.shape[0])

        # Use pandas.sample style shuffle
        shuffled_indices = (
            pd.DataFrame({"idx": df_indices})
            .sample(frac=1, random_state=random_state)["idx"]
            .values
        )

        split_point = int(train_frac * len(shuffled_indices))
        train_idx = shuffled_indices[:split_point]
        test_idx = shuffled_indices[split_point:]

        self.X_train = self.X_tfidf[train_idx]
        self.X_test = self.X_tfidf[test_idx]
        self.y_train = self.y[train_idx]
        self.y_test = self.y[test_idx]

        print("Train size:", self.X_train.shape[0])
        print("Test size:", self.X_test.shape[0])

    # 8 & 9. Train + cross-validate
    def train_and_cross_validate(self, cv_folds: int = 5):
        print("\n--- Training Naive Bayes & Cross-Validation ---")
        self.classifier.fit(self.X_train, self.y_train)

        scores = cross_val_score(self.classifier, self.X_train, self.y_train, cv=cv_folds)
        print(f"Cross-validation scores ({cv_folds}-fold):", scores)
        print("Mean accuracy:", scores.mean())

    # 10. Test on test set
    def evaluate_on_test(self):
        print("\n--- Evaluation on Test Set ---")
        y_pred = self.classifier.predict(self.X_test)

        print("Confusion matrix:")
        print(confusion_matrix(self.y_test, y_pred))

        acc = accuracy_score(self.y_test, y_pred)
        print("\nAccuracy on test set:", acc)

        print("\nClassification report:")
        print(classification_report(self.y_test, y_pred))

    # 11. Classify new comments from group
    def classify_new_comments(self, comments: list[str]):
        print("\n--- Classifying New Comments ---")
        cleaned = [self.clean_text(c) for c in comments]
        counts = self.count_vectorizer.transform(cleaned)
        tfidf = self.tfidf_transformer.transform(counts)
        preds = self.classifier.predict(tfidf)

        for original, label in zip(comments, preds):
            print(f"Comment: {original!r}")
            print(f"Predicted label: {label}")
            print("-" * 40)


if __name__ == "__main__":
    # 1) Put your file path here (for example: "youtube_spam.csv")
    project = NlpSpamProject(csv_path="YOUR_FILE_PATH_HERE.csv")

    project.load_data()
    # 2) Basic exploration of the data 
    project.basic_exploration(text_col="CONTENT", label_col="CLASS")

    project.prepare_features()
    project.apply_tfidf()
    project.shuffle_and_split()

    project.train_and_cross_validate(cv_folds=5)
    project.evaluate_on_test()

    # 11) Example custom comments to classify
    new_comments = [
        "Great video, I learned so much, thank you!",
        "Click here to get free iPhones now!!!",
        "Your explanation of Naive Bayes is very clear.",
        "Subscribe to my channel and win $1000 instantly!!!",
        "This tutorial helped me pass my exam.",
        "Best music video of the year."
    ]
    project.classify_new_comments(new_comments)
