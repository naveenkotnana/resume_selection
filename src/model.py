"""
Machine Learning Pipeline for Resume Classification using TF-IDF and Multinomial Naive Bayes.
Includes robust NumPy-based implementations compatible with standard ML workflows.
"""

import os
import math
import pickle
import re
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd

from src.preprocessor import clean_text

ENGLISH_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into",
    "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our",
    "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's",
    "should", "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs",
    "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves"
}

class TFIDFVectorizer:
    """
    TF-IDF Vectorizer with n-gram support, sublinear TF scaling, and L2 normalization.
    """
    def __init__(self, ngram_range: Tuple[int, int] = (1, 2), max_features: int = 5000, sublinear_tf: bool = True):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.vocabulary_: Dict[str, int] = {}
        self.idf_: np.ndarray = np.array([])
        self.feature_names_: List[str] = []

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'(?u)\b\w\w+\b', text.lower())
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
        
        all_ngrams = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            if n == 1:
                all_ngrams.extend(tokens)
            else:
                for i in range(len(tokens) - n + 1):
                    all_ngrams.append(" ".join(tokens[i:i + n]))
        return all_ngrams

    def fit(self, raw_documents: List[str]) -> 'TFIDFVectorizer':
        doc_counts = {}
        term_freq_total = {}
        num_docs = len(raw_documents)

        for doc in raw_documents:
            tokens = self._tokenize(doc)
            seen_in_doc = set()
            for token in tokens:
                term_freq_total[token] = term_freq_total.get(token, 0) + 1
                if token not in seen_in_doc:
                    doc_counts[token] = doc_counts.get(token, 0) + 1
                    seen_in_doc.add(token)

        # Sort by total frequency and select top max_features
        sorted_terms = sorted(term_freq_total.items(), key=lambda x: x[1], reverse=True)
        if self.max_features and len(sorted_terms) > self.max_features:
            sorted_terms = sorted_terms[:self.max_features]

        self.vocabulary_ = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
        self.feature_names_ = [term for term, _ in sorted_terms]

        # Calculate smooth IDF: log((1 + N) / (1 + df)) + 1
        self.idf_ = np.zeros(len(self.vocabulary_))
        for term, idx in self.vocabulary_.items():
            df = doc_counts.get(term, 0)
            self.idf_[idx] = math.log((1.0 + num_docs) / (1.0 + df)) + 1.0

        return self

    def transform(self, raw_documents: List[str]) -> np.ndarray:
        if not self.vocabulary_:
            raise ValueError("TFIDFVectorizer is not fitted yet.")

        num_docs = len(raw_documents)
        vocab_size = len(self.vocabulary_)
        matrix = np.zeros((num_docs, vocab_size), dtype=np.float32)

        for doc_idx, doc in enumerate(raw_documents):
            tokens = self._tokenize(doc)
            counts = {}
            for token in tokens:
                if token in self.vocabulary_:
                    counts[token] = counts.get(token, 0) + 1

            for token, count in counts.items():
                col_idx = self.vocabulary_[token]
                tf = (1.0 + math.log(count)) if self.sublinear_tf else float(count)
                matrix[doc_idx, col_idx] = tf * self.idf_[col_idx]

            # L2 normalization per document vector
            norm = np.linalg.norm(matrix[doc_idx])
            if norm > 0:
                matrix[doc_idx] /= norm

        return matrix

    def fit_transform(self, raw_documents: List[str]) -> np.ndarray:
        return self.fit(raw_documents).transform(raw_documents)


class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes Classifier with additive (Laplace) smoothing.
    """
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.classes_: List[str] = []
        self.class_log_prior_: np.ndarray = np.array([])
        self.feature_log_prob_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: List[str]) -> 'NaiveBayesClassifier':
        self.classes_ = sorted(list(set(y)))
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        n_samples = X.shape[0]

        class_mask = {c: [i for i, label in enumerate(y) if label == c] for c in self.classes_}

        # Class log priors
        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, n_features))

        for c_idx, c in enumerate(self.classes_):
            indices = class_mask[c]
            n_c = len(indices)
            self.class_log_prior_[c_idx] = math.log(n_c / n_samples)

            # Sum of feature values for class c
            X_c = X[indices]
            feature_counts = X_c.sum(axis=0) + self.alpha
            total_count = feature_counts.sum()
            self.feature_log_prob_[c_idx] = np.log(feature_counts / total_count)

        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        # log P(c|x) ~ log P(c) + sum x_i log P(w_i | c)
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = self.predict_log_proba(X)
        # Softmax with numerical stability
        exp_probs = np.exp(log_probs - np.max(log_probs, axis=1, keepdims=True))
        return exp_probs / exp_probs.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> List[str]:
        log_probs = self.predict_log_proba(X)
        indices = np.argmax(log_probs, axis=1)
        return [self.classes_[idx] for idx in indices]


def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computes cosine similarity between two 1D or 2D vectors."""
    v1 = vec1.flatten()
    v2 = vec2.flatten()
    dot = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot / (norm1 * norm2))


class ResumeClassifierPipeline:
    def __init__(self, alpha: float = 0.1, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)):
        self.alpha = alpha
        self.max_features = max_features
        self.ngram_range = ngram_range
        
        self.vectorizer = TFIDFVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=True
        )
        self.classifier = NaiveBayesClassifier(alpha=self.alpha)
        self.is_trained = False
        self.categories_: List[str] = []

    def train(self, texts: List[str], labels: List[str], test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
        """
        Fits TF-IDF vectorizer and trains Multinomial Naive Bayes model.
        Returns training metrics and evaluation results.
        """
        cleaned_texts = [clean_text(t) for t in texts]
        self.categories_ = sorted(list(set(labels)))
        
        # Simple deterministic train-test split
        np.random.seed(random_state)
        indices = np.arange(len(cleaned_texts))
        np.random.shuffle(indices)
        
        split_idx = int(len(cleaned_texts) * (1 - test_size))
        train_idx, test_idx = indices[:split_idx], indices[split_idx:]
        
        X_train_raw = [cleaned_texts[i] for i in train_idx]
        y_train = [labels[i] for i in train_idx]
        
        X_test_raw = [cleaned_texts[i] for i in test_idx]
        y_test = [labels[i] for i in test_idx]
        
        X_train_vec = self.vectorizer.fit_transform(X_train_raw)
        X_test_vec = self.vectorizer.transform(X_test_raw)
        
        self.classifier.fit(X_train_vec, y_train)
        self.is_trained = True
        
        y_pred = self.classifier.predict(X_test_vec)
        
        # Calculate metrics
        correct = sum(1 for p, t in zip(y_pred, y_test) if p == t)
        accuracy = correct / len(y_test) if y_test else 0.0
        
        # Per category metrics
        report_dict = {}
        for cat in self.categories_:
            tp = sum(1 for p, t in zip(y_pred, y_test) if p == cat and t == cat)
            fp = sum(1 for p, t in zip(y_pred, y_test) if p == cat and t != cat)
            fn = sum(1 for p, t in zip(y_pred, y_test) if p != cat and t == cat)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            support = sum(1 for t in y_test if t == cat)
            
            report_dict[cat] = {
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1-score": round(f1, 3),
                "support": support
            }
            
        metrics = {
            "accuracy": float(accuracy),
            "train_samples": len(X_train_raw),
            "test_samples": len(X_test_raw),
            "categories": self.categories_,
            "classification_report": report_dict
        }
        return metrics

    def predict(self, raw_text: str) -> Dict[str, Any]:
        """
        Predicts domain category and probability distribution for a single resume text.
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet. Please train or load a model.")
            
        cleaned = clean_text(raw_text)
        vec = self.vectorizer.transform([cleaned])
        pred_category = self.classifier.predict(vec)[0]
        probs = self.classifier.predict_proba(vec)[0]
        
        cat_to_idx = {c: i for i, c in enumerate(self.classifier.classes_)}
        confidence = float(probs[cat_to_idx[pred_category]])
        
        all_probs = {
            cat: float(probs[cat_to_idx[cat]]) for cat in self.categories_
        }
        sorted_probs = dict(sorted(all_probs.items(), key=lambda item: item[1], reverse=True))
        
        return {
            "predicted_category": pred_category,
            "confidence": confidence,
            "category_probabilities": sorted_probs
        }

    def save(self, model_dir: str = "models") -> None:
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(os.path.join(model_dir, "naive_bayes_model.pkl"), "wb") as f:
            pickle.dump(self.classifier, f)

    def load(self, model_dir: str = "models") -> None:
        vec_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
        model_path = os.path.join(model_dir, "naive_bayes_model.pkl")
        
        if not (os.path.exists(vec_path) and os.path.exists(model_path)):
            raise FileNotFoundError(f"Model artifacts not found in directory: {model_dir}")
            
        with open(vec_path, "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(model_path, "rb") as f:
            self.classifier = pickle.load(f)
            
        self.categories_ = self.classifier.classes_
        self.is_trained = True
