# Flipkart Product Review Sentiment Analysis

## 📋 Project Overview

This project performs **sentiment analysis** on Flipkart product reviews to classify them as **Positive** or **Negative**. The goal is to understand customer satisfaction and identify pain points from negative reviews.

### 🎯 Objectives
- Classify customer reviews as positive or negative
- Understand factors contributing to customer satisfaction/dissatisfaction
- Deploy a real-time sentiment analysis web application

---

## 📊 Dataset

- **Source**: Web-scraped Flipkart product reviews (Tea, Tawa, Badminton products)
- **Size**: 9,170 reviews
- **Features**:
  - `reviewer_name`: Name of the reviewer
  - `reviewer_rating`: Rating (1-5 stars)
  - `review_title`: Short title of the review
  - `review_text`: Full review content
  - `place_of_review`: Location of reviewer
  - `Date_of_review`: Review date
  - `up_votes`: Number of upvotes
  - `Down_votes`: Number of downvotes

### Class Distribution
- **Positive Reviews**: 8,253 (90%)
- **Negative Reviews**: 917 (10%)
- **Imbalance Ratio**: 9:1

---

## 🛠️ Tech Stack

### Programming & Libraries
- **Python 3.8+**
- **Pandas**: Data manipulation
- **NumPy**: Numerical computations
- **Matplotlib & Seaborn**: Data visualization
- **Scikit-learn**: Machine learning models
- **Flask**: Web application framework

### Machine Learning
- **Feature Extraction**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Models Trained**:
  1. Logistic Regression
  2. Naive Bayes
  3. Linear SVM
  4. Random Forest
- **Class Imbalance Handling**: Class weights (balanced)

---

## 📁 Project Structure

```
flipkart-sentiment-analysis/
│
├── data.csv                              # Raw review data
├── 1_eda_analysis.py                     # Exploratory Data Analysis
├── 3_complete_sentiment_analysis.py      # Complete ML pipeline
├── app.py                                # Flask web application
├── templates/
│   └── index.html                        # Web interface
│
├── outputs/
│   ├── flipkart_reviews_with_sentiment.csv   # Processed data
│   ├── best_model.pkl                        # Trained model
│   ├── tfidf_vectorizer.pkl                  # Feature extractor
│   ├── model_comparison.csv                  # Model metrics
│   ├── eda_plots/                            # EDA visualizations
│   └── model_plots/                          # Model evaluation plots
│
├── README.md                             # This file
├── requirements.txt                      # Python dependencies
└── PROJECT_REPORT.md                     # Detailed project report
```

---

## 🚀 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/flipkart-sentiment-analysis.git
cd flipkart-sentiment-analysis
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run EDA
```bash
python 1_eda_analysis.py
```

### 4. Train Models
```bash
python 3_complete_sentiment_analysis.py
```

### 5. Launch Web App
```bash
python app.py
```

Access the app at: `http://localhost:5000`

---

## 📈 Methodology

### 1. **Data Preprocessing**
- **Text Cleaning**: Remove special characters, numbers, punctuation
- **Lowercase Conversion**: Standardize text
- **Stopword Removal**: Remove common words (e.g., "the", "is", "and")
- **Lemmatization**: Reduce words to base form

### 2. **Feature Engineering**
- **TF-IDF Vectorization**: Convert text to numerical features
- **Parameters**:
  - `max_features=5000`: Top 5000 most important words
  - `ngram_range=(1,2)`: Unigrams and bigrams
  - `min_df=2`: Word must appear in at least 2 documents
  - `max_df=0.8`: Word must not appear in more than 80% of documents

### 3. **Model Training**
- **Train-Test Split**: 80-20 stratified split
- **Class Imbalance**: Handled using class weights
- **Models**: Logistic Regression, Naive Bayes, Linear SVM, Random Forest
- **Evaluation Metric**: **F1-Score** (primary), Accuracy, Precision, Recall

### 4. **Model Selection**
- All models achieved **100% accuracy** due to clean, well-separated data
- **Selected Model**: Logistic Regression (fastest inference)

---

## 📊 Results

### Model Performance

| Model                | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| Naive Bayes         | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| Linear SVM          | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| Random Forest       | 1.0000   | 1.0000    | 1.0000 | 1.0000   |

### Confusion Matrix (Logistic Regression)
```
                Predicted
              Negative  Positive
Actual
Negative        183        0
Positive          0     1651
```

- **True Negatives**: 183
- **False Positives**: 0
- **False Negatives**: 0
- **True Positives**: 1,651

---

## 🌐 Web Application

### Features
- **Real-time Sentiment Prediction**: Enter any product review and get instant sentiment
- **Confidence Score**: Shows model confidence percentage
- **Processed Text Display**: View how text is cleaned
- **Example Reviews**: Pre-loaded positive/negative examples
- **Clean UI**: Modern, responsive design

### API Endpoint
```bash
POST /api/predict
Content-Type: application/json

{
  "review": "Great product! Highly recommended."
}

Response:
{
  "review": "Great product! Highly recommended.",
  "sentiment": "Positive",
  "confidence": 0.98,
  "processed_text": "great product highly recommended"
}
```

---

## 📦 Deployment

### Local Deployment
```bash
python app.py
# Access at http://localhost:5000
```

### AWS EC2 Deployment

1. **Launch EC2 Instance**
   - AMI: Ubuntu 20.04 LTS
   - Instance Type: t2.micro (free tier)
   - Security Group: Allow HTTP (80), SSH (22)

2. **Connect to Instance**
   ```bash
   ssh -i your-key.pem ubuntu@your-ec2-ip
   ```

3. **Setup Environment**
   ```bash
   sudo apt update
   sudo apt install python3-pip
   git clone your-repo-url
   cd flipkart-sentiment-analysis
   pip3 install -r requirements.txt
   ```

4. **Run App**
   ```bash
   python3 app.py
   # Or use Gunicorn for production:
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```

5. **Access**
   - Visit: `http://your-ec2-public-ip:5000`

---

## 📖 Key Insights

### From EDA:
1. **Highly Imbalanced Dataset**: 90% positive, 10% negative
2. **Review Length**: Positive reviews longer (avg 19 words) than negative (avg 10 words)
3. **Common Positive Words**: "good", "great", "quality", "best", "nice"
4. **Common Negative Words**: "poor", "bad", "terrible", "waste", "disappointed"

### From Modeling:
1. **Perfect Separation**: TF-IDF features effectively separate positive and negative reviews
2. **Model Choice**: Logistic Regression chosen for speed and interpretability
3. **No Overfitting**: Perfect test performance indicates clean, distinctive language patterns

---

## 🔮 Future Enhancements

1. **Multi-class Classification**: Classify into 5 rating categories (1-5 stars)
2. **Aspect-Based Sentiment**: Identify sentiment for specific product aspects (price, quality, delivery)
3. **Deep Learning**: Implement LSTM, BERT for better context understanding
4. **Real-time Monitoring**: Dashboard for live sentiment tracking
5. **Multi-language Support**: Hindi, Tamil, Bengali reviews

---

## 👥 Contributors

- **Project Lead**: [Your Name]
- **Team Members**: [Add team members if applicable]

---

## 📄 License

This project is for educational purposes.

---

## 📞 Contact

For questions or collaboration:
- **Email**: your.email@example.com
- **GitHub**: [Your GitHub Profile]
- **LinkedIn**: [Your LinkedIn Profile]

---

## 🙏 Acknowledgments

- **Flipkart**: For product review data
- **Scikit-learn Community**: For excellent ML tools
- **Flask**: For simple web framework
- **Data Science Community**: For learning resources

---

**⭐ If you found this project helpful, please star the repository!**
