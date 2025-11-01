
import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import joblib
import warnings
warnings.filterwarnings('ignore')

class IndianReviewSentimentAnalyzer:
    def __init__(self):
        """
        Initialize the sentiment analyzer for Indian customer reviews
        """
        self.tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.models = {}
        self.vader_analyzer = None
        self.is_trained = False

        # Download required NLTK data
        try:
            nltk.download('vader_lexicon', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            self.vader_analyzer = SentimentIntensityAnalyzer()
        except:
            print("NLTK resources download failed. VADER analysis may not work.")

        # Indian English specific preprocessing patterns
        self.indian_contractions = {
            "won't": "will not",
            "can't": "cannot",
            "n't": " not",
            "'re": " are",
            "'ve": " have",
            "'ll": " will",
            "'d": " would",
            "'m": " am",
            "it's": "it is",
            "that's": "that is",
            "what's": "what is",
            "where's": "where is",
            "how's": "how is",
            "there's": "there is",
            "here's": "here is"
        }

    def preprocess_text(self, text):
        """
        Preprocess text data with focus on Indian English patterns
        """
        if pd.isna(text) or not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Handle Indian English contractions
        for contraction, expansion in self.indian_contractions.items():
            text = text.replace(contraction, expansion)

        # Remove URLs, mentions, and hashtags
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+|#\w+', '', text)

        # Remove extra whitespace and special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()

        # Handle common Indian English expressions
        text = re.sub(r'\bvery very\b', 'extremely', text)
        text = re.sub(r'\bgood good\b', 'very good', text)
        text = re.sub(r'\bnice nice\b', 'very nice', text)

        return text

    def prepare_sample_data(self):
        """
        Create sample Indian product review data for training
        """
        sample_data = [
            # Positive reviews (Indian context)
            ("This product is absolutely fantastic! Worth every rupee spent.", "positive"),
            ("Amazing quality and fast delivery. Highly recommended for everyone.", "positive"),
            ("Excellent product! My family loves it. Great value for money.", "positive"),
            ("Outstanding service and product quality. Will definitely buy again.", "positive"),
            ("Perfect for Indian weather conditions. Really happy with purchase.", "positive"),
            ("Superb build quality and works perfectly. Great for daily use.", "positive"),
            ("Loved this product! Exactly as described and delivered on time.", "positive"),
            ("Excellent customer service and product quality. Five stars!", "positive"),
            ("This is the best product I have bought online. Highly satisfied.", "positive"),
            ("Great product for the price. Working perfectly for months now.", "positive"),
            ("Amazing features and user-friendly design. Totally worth it.", "positive"),
            ("Perfect size and quality. Fits perfectly in Indian homes.", "positive"),
            ("Excellent packaging and fast delivery. Product works great.", "positive"),
            ("Very good quality product. My whole family is using it happily.", "positive"),
            ("Outstanding performance and durability. Recommend to friends.", "positive"),

            # Negative reviews (Indian context)
            ("Very poor quality product. Complete waste of money and time.", "negative"),
            ("Terrible experience. Product broke within a week of purchase.", "negative"),
            ("Worst product ever bought. Does not work as advertised at all.", "negative"),
            ("Poor quality material and very bad customer service experience.", "negative"),
            ("Not suitable for Indian conditions. Stopped working in summers.", "negative"),
            ("Overpriced for such low quality. Better options available.", "negative"),
            ("Product arrived damaged and replacement process was horrible.", "negative"),
            ("Very disappointing purchase. Does not match product description.", "negative"),
            ("Poor build quality and materials used. Not worth the money.", "negative"),
            ("Bad experience with delivery and product quality both.", "negative"),
            ("Product failed after just few uses. Very unreliable.", "negative"),
            ("Not working properly and customer support is not helpful.", "negative"),
            ("Poor packaging led to damaged product. Very frustrating experience.", "negative"),
            ("Quality is very poor for the price paid. Not recommended.", "negative"),
            ("Completely useless product. Total waste of hard earned money.", "negative"),

            # Neutral reviews (Indian context)
            ("Product is okay but nothing special. Average quality for price.", "neutral"),
            ("Decent product but delivery took longer than expected time.", "neutral"),
            ("Product works fine but packaging could be much better.", "neutral"),
            ("Average quality product. Neither good nor bad experience.", "neutral"),
            ("Product is as described but expected better quality overall.", "neutral"),
            ("Okay product for the price range. Nothing extraordinary though.", "neutral"),
            ("Product works but instructions could be clearer for users.", "neutral"),
            ("Received the product but it's different from what expected.", "neutral"),
            ("Product quality is acceptable but not exceptional at all.", "neutral"),
            ("Average experience overall. Product works but not impressive.", "neutral"),
            ("Product is fine but customer service could be improved.", "neutral"),
            ("Decent product but availability of spare parts is unclear.", "neutral"),
            ("Product works as expected but shipping was quite slow.", "neutral"),
            ("Okay product but better options might be available elsewhere.", "neutral"),
            ("Product is functional but design could be much better.", "neutral")
        ]

        return pd.DataFrame(sample_data, columns=['review', 'sentiment'])

    def load_data(self, data_path=None):
        """
        Load data from file or create sample data
        """
        if data_path and os.path.exists(data_path):
            try:
                if data_path.endswith('.csv'):
                    self.df = pd.read_csv(data_path)
                elif data_path.endswith('.json'):
                    self.df = pd.read_json(data_path)
                else:
                    print("Unsupported file format. Using sample data.")
                    self.df = self.prepare_sample_data()
            except Exception as e:
                print(f"Error loading data: {e}. Using sample data.")
                self.df = self.prepare_sample_data()
        else:
            print("Using sample Indian product review data for training.")
            self.df = self.prepare_sample_data()

        return self.df

    def train_models(self, data_path=None):
        """
        Train multiple sentiment analysis models
        """
        # Load and prepare data
        self.load_data(data_path)

        print(f"Training on {len(self.df)} reviews...")

        # Preprocess reviews
        self.df['processed_review'] = self.df['review'].apply(self.preprocess_text)

        # Remove empty reviews
        self.df = self.df[self.df['processed_review'].str.len() > 0]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.df['processed_review'], 
            self.df['sentiment'], 
            test_size=0.2, 
            random_state=42,
            stratify=self.df['sentiment']
        )

        # Vectorize text
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = self.tfidf_vectorizer.transform(X_test)

        # Train multiple models
        models_config = {
            'Naive Bayes': MultinomialNB(alpha=1.0),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }

        results = {}

        for model_name, model in models_config.items():
            print(f"Training {model_name}...")
            model.fit(X_train_tfidf, y_train)
            y_pred = model.predict(X_test_tfidf)
            accuracy = accuracy_score(y_test, y_pred)

            self.models[model_name] = model
            results[model_name] = {
                'accuracy': accuracy,
                'y_test': y_test,
                'y_pred': y_pred
            }

            print(f"{model_name} Accuracy: {accuracy:.4f}")

        # Find best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
        self.best_model = self.models[best_model_name]
        self.best_model_name = best_model_name

        print(f"\nBest Model: {best_model_name} (Accuracy: {results[best_model_name]['accuracy']:.4f})")

        self.is_trained = True
        return results

    def predict_sentiment_ml(self, text):
        """
        Predict sentiment using machine learning models
        """
        if not self.is_trained:
            print("Model not trained yet. Please train the model first.")
            return None

        processed_text = self.preprocess_text(text)
        text_tfidf = self.tfidf_vectorizer.transform([processed_text])

        prediction = self.best_model.predict(text_tfidf)[0]
        probabilities = self.best_model.predict_proba(text_tfidf)[0]

        # Get class names
        classes = self.best_model.classes_
        prob_dict = {classes[i]: probabilities[i] for i in range(len(classes))}

        return {
            'prediction': prediction,
            'confidence': max(probabilities),
            'probabilities': prob_dict,
            'method': f'Machine Learning ({self.best_model_name})'
        }

    def predict_sentiment_vader(self, text):
        """
        Predict sentiment using VADER
        """
        if not self.vader_analyzer:
            return None

        scores = self.vader_analyzer.polarity_scores(text)

        # Convert compound score to sentiment label
        if scores['compound'] >= 0.05:
            sentiment = 'positive'
        elif scores['compound'] <= -0.05:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        return {
            'prediction': sentiment,
            'confidence': abs(scores['compound']),
            'scores': scores,
            'method': 'VADER (Rule-based)'
        }

    def predict_sentiment(self, text, method='best'):
        """
        Predict sentiment using specified method
        """
        if method == 'vader' or method == 'VADER':
            return self.predict_sentiment_vader(text)
        elif method == 'ml' or method == 'machine_learning':
            return self.predict_sentiment_ml(text)
        else:
            # Use both methods and return best result
            ml_result = self.predict_sentiment_ml(text)
            vader_result = self.predict_sentiment_vader(text)

            if ml_result and vader_result:
                # Return result with higher confidence
                if ml_result['confidence'] > vader_result['confidence']:
                    return ml_result
                else:
                    return vader_result
            elif ml_result:
                return ml_result
            elif vader_result:
                return vader_result
            else:
                return {'prediction': 'neutral', 'confidence': 0.0, 'method': 'Default'}

    def save_model(self, filename='indian_sentiment_model.pkl'):
        """
        Save trained model to file
        """
        if not self.is_trained:
            print("No trained model to save.")
            return False

        model_data = {
            'vectorizer': self.tfidf_vectorizer,
            'models': self.models,
            'best_model': self.best_model,
            'best_model_name': self.best_model_name
        }

        joblib.dump(model_data, filename)
        print(f"Model saved to {filename}")
        return True

    def load_model(self, filename='indian_sentiment_model.pkl'):
        """
        Load trained model from file
        """
        try:
            model_data = joblib.load(filename)
            self.tfidf_vectorizer = model_data['vectorizer']
            self.models = model_data['models']
            self.best_model = model_data['best_model']
            self.best_model_name = model_data['best_model_name']
            self.is_trained = True
            print(f"Model loaded from {filename}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

# Example usage and testing
if __name__ == "__main__":
    # Initialize the analyzer
    analyzer = IndianReviewSentimentAnalyzer()

    # Train the models
    results = analyzer.train_models()

    # Test with sample reviews
    test_reviews = [
        "This product is amazing! Love it so much, great value for money",
        "Terrible quality, waste of money, very disappointed",
        "Product is okay, nothing special but works fine",
        "Excellent service and delivery, highly recommended for everyone",
        "Poor quality materials, not suitable for Indian weather"
    ]

    print("\n" + "="*60)
    print("TESTING SENTIMENT PREDICTIONS")
    print("="*60)

    for review in test_reviews:
        result = analyzer.predict_sentiment(review)
        print(f"\nReview: {review}")
        print(f"Prediction: {result['prediction'].upper()}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Method: {result['method']}")

    # Save the model
    analyzer.save_model()
