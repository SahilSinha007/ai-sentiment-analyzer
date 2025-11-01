
from flask import Flask, render_template, request, jsonify, flash
import os
import sys
from datetime import datetime
import json

# Add current directory to path to import sentiment analyzer
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the sentiment analyzer
try:
    from sentiment_analyzer import IndianReviewSentimentAnalyzer
except ImportError as e:
    print(f"Error importing sentiment analyzer: {e}")
    print("Make sure sentiment_analyzer.py is in the same directory")

app = Flask(__name__)
app.secret_key = 'your_secret_key_change_this_in_production'

# Initialize the sentiment analyzer globally
analyzer = None

def initialize_analyzer():
    """Initialize and train the sentiment analyzer"""
    global analyzer
    try:
        analyzer = IndianReviewSentimentAnalyzer()

        # Try to load existing model, if not found, train new one
        model_path = 'indian_sentiment_model.pkl'
        if os.path.exists(model_path):
            print("Loading existing model...")
            analyzer.load_model(model_path)
        else:
            print("No existing model found. Training new model...")
            analyzer.train_models()
            analyzer.save_model(model_path)

        print("Sentiment analyzer initialized successfully!")
        return True
    except Exception as e:
        print(f"Error initializing analyzer: {e}")
        return False

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    """Analyze sentiment of submitted review"""
    try:
        if not analyzer:
            return jsonify({
                'error': 'Sentiment analyzer not initialized. Please check server logs.'
            })

        # Get review text from form
        review_text = request.form.get('review_text', '').strip()

        if not review_text:
            return jsonify({
                'error': 'Please enter a review to analyze.'
            })

        if len(review_text) < 5:
            return jsonify({
                'error': 'Please enter a review with at least 5 characters.'
            })

        # Get analysis method preference
        method = request.form.get('method', 'best')

        # Analyze sentiment
        result = analyzer.predict_sentiment(review_text, method=method)

        if result:
            # Prepare response
            response = {
                'review': review_text,
                'sentiment': result['prediction'],
                'confidence': round(result['confidence'], 4),
                'method': result.get('method', 'Unknown'),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

            # Add additional details based on method
            if 'probabilities' in result:
                response['probabilities'] = {
                    k: round(v, 4) for k, v in result['probabilities'].items()
                }

            if 'scores' in result:
                response['scores'] = {
                    k: round(v, 4) for k, v in result['scores'].items()
                }

            return jsonify(response)
        else:
            return jsonify({
                'error': 'Failed to analyze sentiment. Please try again.'
            })

    except Exception as e:
        print(f"Error in sentiment analysis: {e}")
        return jsonify({
            'error': f'An error occurred during analysis: {str(e)}'
        })

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'analyzer_ready': analyzer is not None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })

@app.route('/api/sample-reviews')
def get_sample_reviews():
    """Get sample reviews for testing"""
    sample_reviews = [
        {
            'text': 'This product is absolutely fantastic! Worth every rupee spent and great quality.',
            'expected': 'positive'
        },
        {
            'text': 'Very poor quality product. Complete waste of money and time.',
            'expected': 'negative'
        },
        {
            'text': 'Product is okay but nothing special. Average quality for the price.',
            'expected': 'neutral'
        },
        {
            'text': 'Amazing quality and fast delivery. Highly recommended for everyone!',
            'expected': 'positive'
        },
        {
            'text': 'Terrible experience. Product broke within a week of purchase.',
            'expected': 'negative'
        },
        {
            'text': 'Decent product but delivery took longer than expected time.',
            'expected': 'neutral'
        }
    ]

    return jsonify(sample_reviews)

@app.errorhandler(404)
def page_not_found(error):
    """Handle 404 errors"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(error):
    """Handle 500 errors"""
    return render_template('500.html'), 500

if __name__ == '__main__':
    print("Initializing AI Sentiment Analyzer for Indian Product Reviews...")
    print("="*60)

    if initialize_analyzer():
        print("Starting Flask web application...")
        print("Navigate to http://localhost:5000 to use the application")
        print("="*60)
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to initialize sentiment analyzer. Exiting.")
        sys.exit(1)
