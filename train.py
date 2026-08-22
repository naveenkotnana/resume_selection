"""
Model Training and Evaluation Script.
Trains TF-IDF Vectorizer + Multinomial Naive Bayes Classifier on resume dataset.
"""

import os
import pandas as pd
from src.model import ResumeClassifierPipeline

def main():
    dataset_path = os.path.join(os.path.dirname(__file__), "data", "sample_resumes.csv")
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    
    print("=" * 60)
    print("AI-Powered Resume Screening System - Model Training Pipeline")
    print("=" * 60)
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
        
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {len(df)} samples across {df['Category'].nunique()} categories.")
    print("Categories:", list(df['Category'].unique()))
    
    # Initialize pipeline
    pipeline = ResumeClassifierPipeline(alpha=0.1, max_features=5000, ngram_range=(1, 2))
    
    print("\nTraining TF-IDF + Multinomial Naive Bayes model...")
    metrics = pipeline.train(df["Resume"].tolist(), df["Category"].tolist(), test_size=0.2, random_state=42)
    
    print(f"\nModel Training Complete!")
    print(f"Overall Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Train samples: {metrics['train_samples']} | Test samples: {metrics['test_samples']}")
    
    print("\nDetailed Classification Report:")
    report_df = pd.DataFrame(metrics["classification_report"]).transpose()
    print(report_df.to_string())
    
    # Save artifacts
    pipeline.save(model_dir)
    print(f"\nModel artifacts successfully saved to '{model_dir}/'.")
    print("Artifacts:")
    print("  - tfidf_vectorizer.pkl")
    print("  - naive_bayes_model.pkl")
    print("  - category_encoder.pkl")
    print("=" * 60)

if __name__ == "__main__":
    main()
