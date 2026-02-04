"""
FLIPKART SENTIMENT ANALYSIS - EXPLORATORY DATA ANALYSIS
Project: Sentiment Analysis of Real-time Flipkart Product Reviews
Author: Beginner-Friendly Implementation
Date: 2025

This script performs comprehensive EDA on Flipkart product reviews.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("FLIPKART SENTIMENT ANALYSIS - EXPLORATORY DATA ANALYSIS")
print("="*80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n[1] LOADING DATA...")
df = pd.read_csv('/Users/yaswanth/Downloads/reviews_data_dump/reviews_badminton/data.csv')
print(f"✓ Data loaded successfully!")
print(f"  Total records: {len(df):,}")
print(f"  Total columns: {len(df.columns)}")

# ============================================================================
# 2. BASIC INFORMATION
# ============================================================================
print("\n[2] BASIC DATASET INFORMATION")
print("-" * 80)
print(df.info())

print("\n" + "="*80)
print("COLUMN NAMES:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

# ============================================================================
# 3. FIRST FEW ROWS
# ============================================================================
print("\n[3] SAMPLE DATA (First 5 rows)")
print("-" * 80)
print(df.head())

# ============================================================================
# 4. DATA QUALITY CHECKS
# ============================================================================
print("\n[4] DATA QUALITY ANALYSIS")
print("-" * 80)

# Missing values
print("\nMissing Values:")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': missing.values,
    'Missing_Percent': missing_pct.values
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
if len(missing_df) == 0:
    print("  ✓ No missing values found!")
else:
    print(missing_df.to_string(index=False))

# Duplicates
print(f"\nDuplicate Rows: {df.duplicated().sum()}")

# ============================================================================
# 5. CREATE TARGET VARIABLE (SENTIMENT)
# ============================================================================
print("\n[5] CREATING SENTIMENT LABELS")
print("-" * 80)
print("Logic: Rating >= 4 → Positive, Rating < 4 → Negative")

# Convert rating to numeric
df['reviewer_rating'] = pd.to_numeric(df['Ratings'], errors='coerce')

# Create sentiment label
df['sentiment'] = df['Ratings'].apply(
    lambda x: 'Positive' if x >= 4 else 'Negative'
)

print(f"\nSentiment Distribution:")
sentiment_counts = df['sentiment'].value_counts()
print(sentiment_counts)
print(f"\nPositive: {sentiment_counts['Positive']:,} ({sentiment_counts['Positive']/len(df)*100:.2f}%)")
print(f"Negative: {sentiment_counts['Negative']:,} ({sentiment_counts['Negative']/len(df)*100:.2f}%)")

# Check class imbalance
imbalance_ratio = sentiment_counts['Positive'] / sentiment_counts['Negative']
print(f"\nClass Imbalance Ratio: {imbalance_ratio:.2f}:1")
if imbalance_ratio > 3:
    print("⚠ WARNING: Highly imbalanced dataset! Consider using SMOTE or class weights.")

# ============================================================================
# 6. RATING DISTRIBUTION
# ============================================================================
print("\n[6] RATING DISTRIBUTION ANALYSIS")
print("-" * 80)
rating_dist = df['Ratings'].value_counts().sort_index()
print("\nRating Distribution:")
for rating, count in rating_dist.items():
    pct = (count / len(df)) * 100
    print(f"  Rating {rating}: {count:,} ({pct:.2f}%)")

# ============================================================================
# 7. TEXT LENGTH ANALYSIS
# ============================================================================
print("\n[7] REVIEW TEXT LENGTH ANALYSIS")
print("-" * 80)

# Clean review text (remove 'READ MORE')
df['review_text_clean'] = df['Review text'].str.replace('READ MORE', '', regex=False)

# Calculate lengths
df['review_length'] = df['review_text_clean'].str.len()
df['word_count'] = df['review_text_clean'].str.split().str.len()

print("\nReview Length Statistics:")
print(df[['review_length', 'word_count']].describe())

print("\nText Length by Sentiment:")
print(df.groupby('sentiment')[['review_length', 'word_count']].mean())

# ============================================================================
# 8. STATISTICAL SUMMARY
# ============================================================================
print("\n[8] STATISTICAL SUMMARY")
print("-" * 80)
print(df.describe())

# ============================================================================
# 9. SAVE CLEANED DATA
# ============================================================================
print("\n[9] SAVING CLEANED DATA")
print("-" * 80)

# Save cleaned dataset
output_file = '/Users/yaswanth/Downloads/files-2/flipkart_reviews_with_sentiment.csv'
df.to_csv(output_file, index=False)
print(f"✓ Cleaned data saved to: {output_file}")

# ============================================================================
# 10. CREATE VISUALIZATIONS
# ============================================================================
print("\n[10] CREATING VISUALIZATIONS")
print("-" * 80)

# Create visualization directory
import os
os.makedirs('/Users/yaswanth/Downloads/files-2/eda_plots', exist_ok=True)

# Plot 1: Sentiment Distribution
plt.figure(figsize=(10, 6))
sentiment_counts.plot(kind='bar', color=['green', 'red'], edgecolor='black', alpha=0.7)
plt.title('Sentiment Distribution', fontsize=16, fontweight='bold')
plt.xlabel('Sentiment', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=0)
for i, v in enumerate(sentiment_counts):
    plt.text(i, v + 50, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('/Users/yaswanth/Downloads/files-2/1_sentiment_distribution.png', dpi=300)
plt.close()
print("  ✓ Saved: 1_sentiment_distribution.png")

# Plot 2: Rating Distribution
plt.figure(figsize=(10, 6))
rating_dist.plot(kind='bar', color='steelblue', edgecolor='black', alpha=0.7)
plt.title('Rating Distribution (1-5)', fontsize=16, fontweight='bold')
plt.xlabel('Rating', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=0)
for i, (rating, count) in enumerate(rating_dist.items()):
    plt.text(i, count + 50, f'{count:,}', ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('/Users/yaswanth/Downloads/files-2/2_rating_distribution.png', dpi=300)
plt.close()
print("  ✓ Saved: 2_rating_distribution.png")

# Plot 3: Review Length Distribution by Sentiment
plt.figure(figsize=(12, 6))
df.boxplot(column='word_count', by='sentiment', grid=False, figsize=(10, 6))
plt.title('Review Word Count by Sentiment', fontsize=16, fontweight='bold')
plt.suptitle('')  # Remove default title
plt.xlabel('Sentiment', fontsize=12)
plt.ylabel('Word Count', fontsize=12)
plt.tight_layout()
plt.savefig('/Users/yaswanth/Downloads/files-2/3_wordcount_by_sentiment.png', dpi=300)
plt.close()
print("  ✓ Saved: 3_wordcount_by_sentiment.png")

# Plot 4: Review Length vs Rating
plt.figure(figsize=(10, 6))
df.boxplot(column='word_count', by='reviewer_rating', grid=False)
plt.title('Review Word Count by Rating', fontsize=16, fontweight='bold')
plt.suptitle('')
plt.xlabel('Rating', fontsize=12)
plt.ylabel('Word Count', fontsize=12)
plt.tight_layout()
plt.savefig('/Users/yaswanth/Downloads/files-2/4_wordcount_by_rating.png', dpi=300)
plt.close()
print("  ✓ Saved: 4_wordcount_by_rating.png")

# ============================================================================
# 11. KEY INSIGHTS SUMMARY
# ============================================================================
print("\n" + "="*80)
print("KEY INSIGHTS SUMMARY")
print("="*80)

print("\n1. DATASET SIZE:")
print(f"   • Total reviews: {len(df):,}")
print(f"   • Features: {len(df.columns)}")

print("\n2. SENTIMENT DISTRIBUTION:")
print(f"   • Positive reviews: {sentiment_counts['Positive']:,} ({sentiment_counts['Positive']/len(df)*100:.1f}%)")
print(f"   • Negative reviews: {sentiment_counts['Negative']:,} ({sentiment_counts['Negative']/len(df)*100:.1f}%)")
print(f"   • Imbalance ratio: {imbalance_ratio:.2f}:1")

print("\n3. RATING ANALYSIS:")
most_common_rating = rating_dist.idxmax()
print(f"   • Most common rating: {most_common_rating} ({rating_dist[most_common_rating]:,} reviews)")
print(f"   • Average rating: {df['reviewer_rating'].mean():.2f}")

print("\n4. TEXT CHARACTERISTICS:")
print(f"   • Average review length: {df['word_count'].mean():.0f} words")
print(f"   • Longest review: {df['word_count'].max():.0f} words")
print(f"   • Shortest review: {df['word_count'].min():.0f} words")

print("\n5. DATA QUALITY:")
print(f"   • Missing values: {df.isnull().sum().sum()}")
print(f"   • Duplicate rows: {df.duplicated().sum()}")

print("\n6. RECOMMENDATIONS FOR MODELING:")
if imbalance_ratio > 3:
    print("   ⚠ Address class imbalance using:")
    print("     - SMOTE (Synthetic Minority Over-sampling)")
    print("     - Class weights in models")
    print("     - Stratified sampling")
else:
    print("   ✓ Dataset is reasonably balanced")

print("\n7. NEXT STEPS:")
print("   1. Text preprocessing (cleaning, tokenization, lemmatization)")
print("   2. Feature extraction (TF-IDF, Word2Vec, BERT)")
print("   3. Model training (Logistic Regression, Random Forest, LSTM, BERT)")
print("   4. Model evaluation (F1-Score, Precision, Recall, Confusion Matrix)")
print("   5. Deployment (Flask app on AWS EC2)")

print("\n" + "="*80)
print("EDA COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"\n✓ Cleaned data saved to: {output_file}")
print(f"✓ Visualizations saved to: /mnt/user-data/outputs/eda_plots/")
print("\nProceed to data preprocessing and model training.")
