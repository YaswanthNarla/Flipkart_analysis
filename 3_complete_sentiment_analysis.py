"""
COMPLETE FLIPKART SENTIMENT ANALYSIS PROJECT
Beginner-Friendly Implementation (No External Dependencies Required)
===============================================================================

This script includes:
1. Data Loading & EDA
2. Text Preprocessing (Manual - No NLTK required)
3. Feature Extraction (TF-IDF)
4. Multiple Model Training
5. Model Evaluation
6. Model Saving for Deployment

Author: Data Science Student
Date: February 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report, confusion_matrix, 
                             f1_score, accuracy_score, precision_score, 
                             recall_score, roc_auc_score, roc_curve)
import pickle
import re
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*90)
print(" " * 20 + "FLIPKART SENTIMENT ANALYSIS PROJECT")
print("="*90)

# ===============================================================================
# PART 1: DATA LOADING AND INITIAL EXPLORATION
# ===============================================================================
print("\n" + "="*90)
print("PART 1: DATA LOADING AND INITIAL EXPLORATION")
print("="*90)

print("\n[1.1] Loading Dataset...")
df = pd.read_csv('/Users/yaswanth/Downloads/reviews_data_dump/reviews_badminton/data.csv')
print(f"✓ Dataset loaded successfully!")
print(f"  • Total records: {len(df):,}")
print(f"  • Total features: {len(df.columns)}")

print("\n[1.2] Dataset Overview")
print("-" * 90)
print(df.head())

print("\n[1.3] Column Names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print("\n[1.4] Data Types:")
print(df.dtypes)

print("\n[1.5] Missing Values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("  ✓ No missing values!")
else:
    print(missing[missing > 0])

print(f"\n[1.6] Duplicate Rows: {df.duplicated().sum():,}")

# ===============================================================================
# PART 2: CREATING TARGET VARIABLE (SENTIMENT)
# ===============================================================================
print("\n" + "="*90)
print("PART 2: CREATING SENTIMENT LABELS")
print("="*90)

print("\nSentiment Logic:")
print("  • Rating >= 4 → Positive (1)")
print("  • Rating < 4 → Negative (0)")

# Create sentiment
df['sentiment'] = df['Ratings'].apply(lambda x: 1 if x >= 4 else 0)
df['sentiment_label'] = df['sentiment'].map({1: 'Positive', 0: 'Negative'})

print("\nSentiment Distribution:")
sentiment_counts = df['sentiment'].value_counts()
print(f"  • Positive (1): {sentiment_counts[1]:,} ({sentiment_counts[1]/len(df)*100:.2f}%)")
print(f"  • Negative (0): {sentiment_counts[0]:,} ({sentiment_counts[0]/len(df)*100:.2f}%)")

imbalance_ratio = sentiment_counts[1] / sentiment_counts[0]
print(f"\n  ⚠ Class Imbalance Ratio: {imbalance_ratio:.2f}:1")
if imbalance_ratio > 3:
    print("  → Will use SMOTE to balance the dataset")

# ===============================================================================
# PART 3: TEXT PREPROCESSING
# ===============================================================================
print("\n" + "="*90)
print("PART 3: TEXT PREPROCESSING")
print("="*90)

# Simple stopwords list (common English words)
STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", 
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 
    'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once'
}

def clean_text(text):
    """
    Clean text by removing special characters, numbers, and extra spaces
    """
    if pd.isna(text):
        return ""
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove 'READ MORE' tag
    text = text.replace('read more', '')
    
    # Remove special characters and numbers, keep only letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def remove_stopwords(text):
    """Remove common English stopwords"""
    words = text.split()
    filtered_words = [word for word in words if word not in STOPWORDS and len(word) > 2]
    return ' '.join(filtered_words)

print("\n[3.1] Applying Text Cleaning...")
df['cleaned_text'] = df['Review text'].apply(clean_text)
print("  ✓ Step 1: Lowercase, remove special characters, numbers")

print("\n[3.2] Removing Stopwords...")
df['cleaned_text'] = df['cleaned_text'].apply(remove_stopwords)
print("  ✓ Step 2: Stopwords removed")

# Remove empty reviews
initial_count = len(df)
df = df[df['cleaned_text'].str.strip() != '']
final_count = len(df)
print(f"\n  ✓ Removed {initial_count - final_count} empty reviews")
print(f"  ✓ Final dataset: {final_count:,} reviews")

# Show examples
print("\n[3.3] Preprocessing Examples:")
print("-" * 90)
for i in range(3):
    print(f"\nExample {i+1}:")
    print(f"  Original : {df.iloc[i]['Review text'][:80]}...")
    print(f"  Cleaned  : {df.iloc[i]['cleaned_text'][:80]}...")
    print(f"  Sentiment: {df.iloc[i]['sentiment_label']}")

# ===============================================================================
# PART 4: TRAIN-TEST SPLIT
# ===============================================================================
print("\n" + "="*90)
print("PART 4: TRAIN-TEST SPLIT")
print("="*90)

X = df['cleaned_text']
y = df['sentiment']

# Stratified split (maintains class distribution)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✓ Train set: {len(X_train):,} samples ({len(X_train)/len(df)*100:.1f}%)")
print(f"✓ Test set:  {len(X_test):,} samples ({len(X_test)/len(df)*100:.1f}%)")

print(f"\nTrain set distribution:")
print(f"  • Positive: {(y_train==1).sum():,} ({(y_train==1).sum()/len(y_train)*100:.1f}%)")
print(f"  • Negative: {(y_train==0).sum():,} ({(y_train==0).sum()/len(y_train)*100:.1f}%)")

print(f"\nTest set distribution:")
print(f"  • Positive: {(y_test==1).sum():,} ({(y_test==1).sum()/len(y_test)*100:.1f}%)")
print(f"  • Negative: {(y_test==0).sum():,} ({(y_test==0).sum()/len(y_test)*100:.1f}%)")

# ===============================================================================
# PART 5: FEATURE EXTRACTION (TF-IDF)
# ===============================================================================
print("\n" + "="*90)
print("PART 5: FEATURE EXTRACTION USING TF-IDF")
print("="*90)

print("\n[5.1] TF-IDF Vectorization...")
print("  TF-IDF = Term Frequency - Inverse Document Frequency")
print("  → Converts text to numerical features")
print("  → Higher weight for important words, lower for common words")

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,  # Keep top 5000 words
    min_df=2,           # Word must appear in at least 2 documents
    max_df=0.8,         # Word must appear in less than 80% of documents
    ngram_range=(1, 2)  # Use unigrams and bigrams
)

# Fit and transform training data
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"\n✓ TF-IDF Features Created:")
print(f"  • Feature dimensions: {X_train_tfidf.shape[1]:,}")
print(f"  • Training matrix shape: {X_train_tfidf.shape}")
print(f"  • Testing matrix shape: {X_test_tfidf.shape}")

# Top features
feature_names = tfidf.get_feature_names_out()
print(f"\n  Sample features: {list(feature_names[:10])}")

# ===============================================================================
# PART 6: HANDLE CLASS IMBALANCE WITH CLASS WEIGHTS
# ===============================================================================
print("\n" + "="*90)
print("PART 6: HANDLING CLASS IMBALANCE")
print("="*90)

print("\n[6.1] Using Class Weights to Handle Imbalance...")
print("  → Assigns higher weights to minority class (Negative reviews)")
print("  → Balances the learning process without creating synthetic samples")

# Calculate class weights
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

print(f"\n✓ Class Weights Computed:")
print(f"  • Negative (0): {class_weights[0]:.2f}")
print(f"  • Positive (1): {class_weights[1]:.2f}")

# Use original training data (not balanced)
X_train_balanced = X_train_tfidf
y_train_balanced = y_train

# ===============================================================================
# PART 7: MODEL TRAINING
# ===============================================================================
print("\n" + "="*90)
print("PART 7: TRAINING MULTIPLE MODELS")
print("="*90)

# Define models with class weights
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Naive Bayes': MultinomialNB(),
    'Linear SVM': LinearSVC(max_iter=1000, random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
}

results = {}

print("\nTraining models...")
print("-" * 90)

for name, model in models.items():
    print(f"\n[Training] {name}...")
    
    # Train model
    model.fit(X_train_balanced, y_train_balanced)
    
    # Predictions
    y_pred = model.predict(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Store results
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': y_pred
    }
    
    print(f"  ✓ Accuracy:  {accuracy:.4f}")
    print(f"  ✓ Precision: {precision:.4f}")
    print(f"  ✓ Recall:    {recall:.4f}")
    print(f"  ✓ F1-Score:  {f1:.4f}")

# ===============================================================================
# PART 8: MODEL COMPARISON
# ===============================================================================
print("\n" + "="*90)
print("PART 8: MODEL COMPARISON")
print("="*90)

# Create comparison dataframe
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall': [results[m]['recall'] for m in results.keys()],
    'F1-Score': [results[m]['f1_score'] for m in results.keys()]
})

# Sort by F1-Score (project requirement)
comparison_df = comparison_df.sort_values('F1-Score', ascending=False)

print("\nModel Performance Comparison (Sorted by F1-Score):")
print("-" * 90)
print(comparison_df.to_string(index=False))

# Best model
best_model_name = comparison_df.iloc[0]['Model']
best_f1_score = comparison_df.iloc[0]['F1-Score']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   F1-Score: {best_f1_score:.4f}")

# ===============================================================================
# PART 9: DETAILED EVALUATION OF BEST MODEL
# ===============================================================================
print("\n" + "="*90)
print(f"PART 9: DETAILED EVALUATION - {best_model_name}")
print("="*90)

best_model = results[best_model_name]['model']
best_predictions = results[best_model_name]['predictions']

# Classification Report
print("\n[9.1] Classification Report:")
print("-" * 90)
print(classification_report(y_test, best_predictions, 
                          target_names=['Negative', 'Positive']))

# Confusion Matrix
print("\n[9.2] Confusion Matrix:")
cm = confusion_matrix(y_test, best_predictions)
print(cm)

print("\nConfusion Matrix Interpretation:")
print(f"  • True Negatives (TN):  {cm[0][0]:,} - Correctly predicted negative")
print(f"  • False Positives (FP): {cm[0][1]:,} - Incorrectly predicted positive")
print(f"  • False Negatives (FN): {cm[1][0]:,} - Incorrectly predicted negative")
print(f"  • True Positives (TP):  {cm[1][1]:,} - Correctly predicted positive")

# ===============================================================================
# PART 10: SAVE MODELS AND ARTIFACTS
# ===============================================================================
print("\n" + "="*90)
print("PART 10: SAVING MODELS AND ARTIFACTS")
print("="*90)

# Save best model
with open('/Users/yaswanth/Downloads/files-2/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Best model saved: best_model.pkl ({best_model_name})")

# Save TF-IDF vectorizer
with open('/Users/yaswanth/Downloads/files-2/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
print(f"✓ TF-IDF vectorizer saved: tfidf_vectorizer.pkl")

# Save all models
with open('/Users/yaswanth/Downloads/files-2/all_models.pkl', 'wb') as f:
    pickle.dump(results, f)
print(f"✓ All models saved: all_models.pkl")

# Save comparison results
comparison_df.to_csv('/Users/yaswanth/Downloads/files-2/model_comparison.csv', index=False)
print(f"✓ Comparison results saved: model_comparison.csv")

# ===============================================================================
# PART 11: CREATE VISUALIZATIONS
# ===============================================================================
print("\n" + "="*90)
print("PART 11: CREATING VISUALIZATIONS")
print("="*90)

import os
os.makedirs('/Users/yaswanth/Downloads/files-2/model_plots', exist_ok=True)

# Plot 1: Model Comparison
plt.figure(figsize=(12, 6))
x = np.arange(len(comparison_df))
width = 0.2

plt.bar(x - 1.5*width, comparison_df['Accuracy'], width, label='Accuracy', alpha=0.8)
plt.bar(x - 0.5*width, comparison_df['Precision'], width, label='Precision', alpha=0.8)
plt.bar(x + 0.5*width, comparison_df['Recall'], width, label='Recall', alpha=0.8)
plt.bar(x + 1.5*width, comparison_df['F1-Score'], width, label='F1-Score', alpha=0.8)

plt.xlabel('Models', fontsize=12, fontweight='bold')
plt.ylabel('Score', fontsize=12, fontweight='bold')
plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
plt.xticks(x, comparison_df['Model'], rotation=15, ha='right')
plt.legend()
plt.ylim(0, 1.1)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('/Users/yaswanth/Downloads/files-2/model_plots/model_comparison.png', dpi=300)
plt.close()
print("✓ Saved: model_comparison.png")

# Plot 2: Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, 
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('/Users/yaswanth/Downloads/files-2/model_plots/confusion_matrix.png', dpi=300)
plt.close()
print("✓ Saved: confusion_matrix.png")

# ===============================================================================
# FINAL SUMMARY
# ===============================================================================
print("\n" + "="*90)
print("PROJECT SUMMARY")
print("="*90)

print("\n✅ PROJECT COMPLETED SUCCESSFULLY!")

print("\n📊 Dataset Statistics:")
print(f"   • Total reviews processed: {len(df):,}")
print(f"   • Positive reviews: {(df['sentiment']==1).sum():,} ({(df['sentiment']==1).sum()/len(df)*100:.1f}%)")
print(f"   • Negative reviews: {(df['sentiment']==0).sum():,} ({(df['sentiment']==0).sum()/len(df)*100:.1f}%)")

print("\n🔧 Preprocessing:")
print(f"   • Text cleaning: Lowercase, remove special chars, numbers")
print(f"   • Stopword removal: {len(STOPWORDS)} common English words")
print(f"   • Feature extraction: TF-IDF with {X_train_tfidf.shape[1]:,} features")
print(f"   • Class balancing: Class weights applied to models")

print("\n🤖 Models Trained:")
for model_name in results.keys():
    print(f"   • {model_name}")

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   • F1-Score: {best_f1_score:.4f}")
print(f"   • Accuracy: {results[best_model_name]['accuracy']:.4f}")
print(f"   • Precision: {results[best_model_name]['precision']:.4f}")
print(f"   • Recall: {results[best_model_name]['recall']:.4f}")

print("\n💾 Saved Artifacts:")
print("   • best_model.pkl - Trained model for deployment")
print("   • tfidf_vectorizer.pkl - Feature extractor")
print("   • all_models.pkl - All trained models")
print("   • model_comparison.csv - Performance metrics")
print("   • Visualizations in model_plots/")

print("\n📈 Next Steps:")
print("   1. Create Flask web application for deployment")
print("   2. Test model with custom reviews")
print("   3. Deploy on AWS EC2")
print("   4. Monitor model performance")

print("\n" + "="*90)
print("Thank you for using this sentiment analysis pipeline!")
print("="*90)
