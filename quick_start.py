
#!/usr/bin/env python3
"""
Quick Start Script for AI Sentiment Analyzer
This script sets up everything automatically and starts the web application
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required Python packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Packages installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install packages. Please run manually: pip install -r requirements.txt")
        return False

def download_nltk_data():
    """Download required NLTK data"""
    print("📚 Downloading NLTK data...")
    try:
        import nltk
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('stopwords', quiet=True) 
        nltk.download('punkt', quiet=True)
        print("✅ NLTK data downloaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Failed to download NLTK data: {e}")
        return False

def main():
    """Main setup and start function"""
    print("🚀 AI Sentiment Analyzer - Quick Start")
    print("=" * 50)

    # Check if requirements.txt exists
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found. Please ensure all project files are present.")
        return

    # Install requirements
    if not install_requirements():
        return

    # Download NLTK data
    if not download_nltk_data():
        return

    # Start the application
    print("🎯 Starting AI Sentiment Analyzer...")
    print("Navigate to http://localhost:5000 in your browser")
    print("Press Ctrl+C to stop the application")
    print("=" * 50)

    try:
        import app
    except ImportError as e:
        print(f"❌ Failed to import application: {e}")
        print("Please ensure all project files are in the same directory.")

if __name__ == "__main__":
    main()
