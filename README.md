
# AI Sentiment Analyzer for Indian Product Reviews

## Complete Setup Guide for Beginners

### Prerequisites
- Python 3.8 or higher installed on your system
- Basic knowledge of command line/terminal operations
- Text editor or IDE (VS Code recommended)

### Step 1: Download and Extract Project Files
1. Extract all project files to a folder (e.g., `sentiment_analyzer_project`)
2. Open command prompt/terminal and navigate to the project folder:
   ```bash
   cd path/to/sentiment_analyzer_project
   ```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Required Libraries
```bash
# Install all required packages
pip install -r requirements.txt

# If you encounter any issues, install packages individually:
pip install flask scikit-learn pandas numpy nltk textblob matplotlib seaborn joblib
```

### Step 4: Download NLTK Data
Run this command to download required NLTK datasets:
```bash
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords'); nltk.download('punkt')"
```

### Step 5: Run the Application
```bash
# Start the Flask application
python app.py
```

### Step 6: Access the Application
1. Open your web browser
2. Go to: `http://localhost:5000`
3. Start analyzing product reviews!

## File Structure
```
sentiment_analyzer_project/
│
├── app.py                  # Main Flask application
├── sentiment_analyzer.py   # Core sentiment analysis engine
├── requirements.txt        # Python dependencies
├── README.md              # This file
│
├── templates/             # HTML templates
│   ├── base.html         # Base template with styling
│   ├── index.html        # Main application page
│   ├── about.html        # About page
│   ├── 404.html          # 404 error page
│   └── 500.html          # 500 error page
│
└── indian_sentiment_model.pkl  # Trained model (created automatically)
```

## How to Use

### Basic Usage
1. **Enter Review**: Type or paste a product review in the text area
2. **Choose Method**: Select analysis method (Best Available recommended)
3. **Analyze**: Click "Analyze Sentiment" button
4. **Review Results**: See sentiment classification, confidence score, and probabilities

### Analysis Methods
- **Best Available**: Automatically selects most confident prediction
- **Machine Learning**: Uses trained scikit-learn models
- **VADER**: Uses rule-based sentiment analysis

### Sample Reviews to Test
Try these sample reviews to test the system:

**Positive:**
- "This product is absolutely fantastic! Worth every rupee spent and amazing quality."
- "Excellent service and delivery, highly recommended for everyone in India!"

**Negative:**
- "Very poor quality product. Complete waste of money and time."
- "Terrible experience. Product broke within a week of purchase."

**Neutral:**
- "Product is okay but nothing special. Average quality for the price."
- "Decent product but delivery took longer than expected time."

## Technical Details

### Machine Learning Models Used
1. **Naive Bayes Classifier**: Fast and effective for text classification
2. **Logistic Regression**: Good baseline with interpretable results
3. **Random Forest**: Ensemble method for robust predictions
4. **VADER**: Rule-based sentiment analysis specifically for social media text

### Features
- ✅ Real-time sentiment analysis
- ✅ Confidence scores and probability distributions
- ✅ Indian English context awareness
- ✅ Multiple analysis methods
- ✅ Responsive web interface
- ✅ Sample reviews for testing
- ✅ Model persistence (saves/loads trained models)

### Indian Context Adaptations
- Handles Indian English contractions and expressions
- Processes cultural references and regional terms
- Optimized for e-commerce review patterns
- Considers value-for-money sentiment expressions

## Troubleshooting

### Common Issues and Solutions

**Issue: ImportError or ModuleNotFoundError**
```bash
# Solution: Install missing packages
pip install [package_name]
```

**Issue: NLTK download errors**
```bash
# Solution: Download NLTK data manually
python
>>> import nltk
>>> nltk.download('vader_lexicon')
>>> nltk.download('stopwords')
>>> nltk.download('punkt')
>>> exit()
```

**Issue: Port 5000 already in use**
- Change port in app.py: `app.run(debug=True, port=5001)`
- Or kill the process using port 5000

**Issue: Model training takes too long**
- The initial model training might take 1-2 minutes
- Subsequent runs will be faster as the model is saved

## Project Customization

### Adding Your Own Data
1. Prepare CSV file with columns: 'review', 'sentiment'
2. Modify `load_data()` method in `sentiment_analyzer.py`
3. Retrain the model with your data

### Modifying the Interface
- Edit HTML templates in `templates/` folder
- Customize CSS styling in `templates/base.html`
- Add new routes in `app.py`

### Extending Functionality
- Add more machine learning models
- Implement aspect-based sentiment analysis
- Add support for other languages
- Create data visualization features

## Performance Optimization

### For Better Accuracy
- Increase training data size
- Fine-tune model hyperparameters
- Use more sophisticated preprocessing
- Implement ensemble methods

### For Production Deployment
```bash
# Install production server
pip install gunicorn

# Run with gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## Educational Value

### Learning Outcomes
Students will learn:
- Natural Language Processing fundamentals
- Machine Learning model training and evaluation
- Web application development with Flask
- Data preprocessing and feature engineering
- Model persistence and deployment
- Frontend-backend integration

### Key Concepts Covered
- Sentiment Analysis
- Text Classification
- TF-IDF Vectorization
- Cross-validation
- Model Selection
- Web Development
- API Design
- User Interface Design

## Future Enhancements

### Possible Improvements
1. **Database Integration**: Store reviews and analysis results
2. **User Authentication**: Allow users to save their analyses
3. **Batch Processing**: Analyze multiple reviews at once
4. **Advanced Models**: Implement BERT or other transformer models
5. **Multilingual Support**: Add Hindi and regional language support
6. **API Endpoints**: Create RESTful API for external integration
7. **Analytics Dashboard**: Visualize sentiment trends over time

### Advanced Features
- Real-time model retraining
- A/B testing for different models
- Sentiment trend analysis
- Aspect-based sentiment analysis
- Emotion detection beyond sentiment

## Support and Resources

### Documentation
- Flask: https://flask.palletsprojects.com/
- Scikit-learn: https://scikit-learn.org/
- NLTK: https://www.nltk.org/
- Bootstrap: https://getbootstrap.com/

### Helpful Commands
```bash
# Check Python version
python --version

# List installed packages
pip list

# Update pip
python -m pip install --upgrade pip

# Freeze current environment
pip freeze > requirements.txt

# Run tests (if implemented)
python -m pytest

# Check Flask routes
flask routes
```

## Project Success Criteria

Your project is working correctly if:
- ✅ Web application starts without errors
- ✅ Sentiment analysis produces reasonable results
- ✅ All sample reviews work correctly
- ✅ Confidence scores are displayed
- ✅ Multiple analysis methods function
- ✅ Web interface is responsive and user-friendly

## Conclusion

This project demonstrates a complete end-to-end machine learning application, from data preprocessing and model training to web deployment. It's designed to be educational while solving a practical problem in e-commerce sentiment analysis.

The system is specifically optimized for Indian customer reviews, making it more relevant and accurate for the local market context.

## Contact and Support

For questions, issues, or improvements:
1. Check the troubleshooting section above
2. Review Flask and scikit-learn documentation
3. Experiment with different sample reviews
4. Try modifying the code to understand how it works

Remember: The best way to learn is by experimenting and breaking things (safely)!
