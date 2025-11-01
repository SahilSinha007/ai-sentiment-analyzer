#!/usr/bin/env python3
"""
Demo script for AI Sentiment Analyzer
This script demonstrates the sentiment analysis capabilities without running the web interface
Perfect for testing and understanding how the system works
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_demo():
    """Run a comprehensive demo of the sentiment analyzer"""
    print("="*70)
    print("🤖 AI SENTIMENT ANALYZER FOR INDIAN PRODUCT REVIEWS")
    print("="*70)
    print("Demo Script - Testing Sentiment Analysis Capabilities")
    print("="*70)

    try:
        # Import the sentiment analyzer
        from sentiment_analyzer import IndianReviewSentimentAnalyzer

        # Initialize analyzer
        print("\n📚 Initializing AI Sentiment Analyzer...")
        analyzer = IndianReviewSentimentAnalyzer()

        # Train models
        print("🎯 Training machine learning models...")
        results = analyzer.train_models()

        print(f"\n✅ Training completed! Best model: {analyzer.best_model_name}")

        # Demo reviews (Indian context)
        demo_reviews = [
            {
                'text': 'This product is absolutely fantastic! Worth every rupee spent and great quality for Indian homes.',
                'expected': 'positive'
            },
            {
                'text': 'Amazing service and fast delivery. Highly recommended for everyone. Five stars!',
                'expected': 'positive'
            },
            {
                'text': 'Perfect product for Indian weather conditions. My family loves it.',
                'expected': 'positive'
            },
            {
                'text': 'Very poor quality product. Complete waste of hard-earned money.',
                'expected': 'negative'
            },
            {
                'text': 'Terrible experience with customer service. Product broke in one week only.',
                'expected': 'negative'
            },
            {
                'text': 'Not suitable for Indian conditions. Stopped working in Mumbai summers.',
                'expected': 'negative'
            },
            {
                'text': 'Product is okay but nothing special. Average quality for the price range.',
                'expected': 'neutral'
            },
            {
                'text': 'Decent product but delivery took longer than expected. Works fine though.',
                'expected': 'neutral'
            },
            {
                'text': 'Product works as described but packaging could be much better.',
                'expected': 'neutral'
            }
        ]

        print("\n" + "="*70)
        print("🧪 TESTING SENTIMENT PREDICTIONS")
        print("="*70)

        correct_predictions = 0
        total_predictions = len(demo_reviews)

        for i, review_data in enumerate(demo_reviews, 1):
            review = review_data['text']
            expected = review_data['expected']

            print(f"\n📝 Test {i}/{total_predictions}")
            print(f"Review: {review}")
            print("-" * 50)

            # Test different methods
            methods = ['best', 'ml', 'vader']

            for method in methods:
                result = analyzer.predict_sentiment(review, method=method)

                if result:
                    prediction = result['prediction']
                    confidence = result['confidence']
                    method_name = result.get('method', method)

                    # Check if prediction is correct
                    is_correct = prediction.lower() == expected.lower()
                    if method == 'best' and is_correct:
                        correct_predictions += 1

                    # Status icon
                    status_icon = "✅" if is_correct else "❌"

                    print(f"{method_name:25} | {prediction.upper():8} | {confidence:.3f} | {status_icon}")
                else:
                    print(f"{method:25} | ERROR    | 0.000 | ❌")

            print(f"Expected: {expected.upper()}")

        # Calculate accuracy
        accuracy = (correct_predictions / total_predictions) * 100
        print("\n" + "="*70)
        print("📊 DEMO RESULTS SUMMARY")
        print("="*70)
        print(f"Total Reviews Tested: {total_predictions}")
        print(f"Correct Predictions: {correct_predictions}")
        print(f"Overall Accuracy: {accuracy:.1f}%")

        if accuracy >= 80:
            print("🎉 Excellent performance! The model is working very well.")
        elif accuracy >= 60:
            print("👍 Good performance! The model is working reasonably well.")
        else:
            print("⚠️  Model needs improvement. Consider retraining with more data.")

        # Interactive testing
        print("\n" + "="*70)
        print("🔄 INTERACTIVE TESTING")
        print("="*70)
        print("Now you can test with your own reviews!")
        print("(Press Enter with empty input to exit)\n")

        while True:
            try:
                user_review = input("Enter a product review to analyze: ").strip()

                if not user_review:
                    print("Exiting interactive mode...")
                    break

                if len(user_review) < 5:
                    print("⚠️  Please enter at least 5 characters for better analysis.")
                    continue

                result = analyzer.predict_sentiment(user_review)

                if result:
                    print("\n📊 Analysis Result:")
                    print(f"Sentiment: {result['prediction'].upper()}")
                    print(f"Confidence: {result['confidence']:.3f}")
                    print(f"Method: {result.get('method', 'Unknown')}")

                    # Show probabilities if available
                    if 'probabilities' in result:
                        print("\nProbability Breakdown:")
                        for sentiment, prob in result['probabilities'].items():
                            print(f"  {sentiment.capitalize()}: {prob:.3f}")

                    # Show VADER scores if available
                    if 'scores' in result:
                        print("\nVADER Scores:")
                        for score_type, score in result['scores'].items():
                            print(f"  {score_type.capitalize()}: {score:.3f}")

                    print("-" * 50)
                else:
                    print("❌ Failed to analyze sentiment. Please try again.")

            except KeyboardInterrupt:
                print("\n\nExiting demo...")
                break
            except Exception as e:
                print(f"❌ Error: {e}")

        # Save model
        print("\n💾 Saving trained model for future use...")
        analyzer.save_model()
        print("✅ Model saved successfully!")

        print("\n" + "="*70)
        print("🎯 DEMO COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("Next steps:")
        print("1. Run 'python app.py' to start the web interface")
        print("2. Open http://localhost:5000 in your browser")
        print("3. Start analyzing product reviews with the AI!")
        print("="*70)

    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\nSolution:")
        print("1. Make sure all required packages are installed: pip install -r requirements.txt")
        print("2. Ensure sentiment_analyzer.py is in the same directory")

    except Exception as e:
        print(f"❌ Unexpected Error: {e}")
        print("\nPlease check the error message above and ensure all dependencies are installed.")

if __name__ == "__main__":
    run_demo()
