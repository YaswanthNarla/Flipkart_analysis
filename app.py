"""
FLASK WEB APPLICATION FOR FLIPKART SENTIMENT ANALYSIS
=======================================================

This Flask app provides a web interface for real-time sentiment prediction.
Users can enter product reviews and get instant sentiment classification.

Author: Data Science Student
Date: February 2025
"""

from flask import Flask, render_template, request, jsonify
import pickle
import re
import warnings
warnings.filterwarnings('ignore')

# Initialize Flask app
app = Flask(__name__)

# Simple stopwords list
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

# Load model and vectorizer
print("Loading model and vectorizer...")
try:
    with open('/Users/yaswanth/Downloads/files-2/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('/Users/yaswanth/Downloads/files-2/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    print("✓ Model and vectorizer loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    vectorizer = None

def clean_text(text):
    """Clean and preprocess text"""
    if not text:
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove 'READ MORE' tag
    text = text.replace('read more', '')
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def remove_stopwords(text):
    """Remove stopwords"""
    words = text.split()
    filtered_words = [word for word in words if word not in STOPWORDS and len(word) > 2]
    return ' '.join(filtered_words)

def preprocess_review(review):
    """Full preprocessing pipeline"""
    cleaned = clean_text(review)
    cleaned = remove_stopwords(cleaned)
    return cleaned

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict sentiment of input review"""
    try:
        # Get review from form
        review = request.form['review']
        
        if not review or len(review.strip()) == 0:
            return render_template('index.html', 
                                 error="Please enter a review!")
        
        # Preprocess review
        processed_review = preprocess_review(review)
        
        if len(processed_review.strip()) == 0:
            return render_template('index.html', 
                                 error="Review is empty after processing!")
        
        # Transform to TF-IDF features
        review_tfidf = vectorizer.transform([processed_review])
        
        # Predict
        prediction = model.predict(review_tfidf)[0]
        confidence = model.predict_proba(review_tfidf)[0]
        
        # Map prediction to sentiment
        sentiment = "Positive ✅" if prediction == 1 else "Negative ❌"
        confidence_pct = confidence[prediction] * 100
        
        return render_template('index.html',
                             review=review,
                             sentiment=sentiment,
                             confidence=f"{confidence_pct:.2f}%",
                             processed_text=processed_review)
    
    except Exception as e:
        return render_template('index.html', 
                             error=f"Error during prediction: {str(e)}")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        review = data.get('review', '')
        
        if not review:
            return jsonify({'error': 'No review provided'}), 400
        
        # Preprocess and predict
        processed_review = preprocess_review(review)
        review_tfidf = vectorizer.transform([processed_review])
        prediction = model.predict(review_tfidf)[0]
        confidence = model.predict_proba(review_tfidf)[0]
        
        return jsonify({
            'review': review,
            'sentiment': 'Positive' if prediction == 1 else 'Negative',
            'confidence': float(confidence[prediction]),
            'processed_text': processed_review
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
