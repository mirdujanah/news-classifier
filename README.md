# News Classification using NLP

This project classifies news articles as fake or true using Natural Language Processing and machine learning.

## Project Structure
- `news_classifier/` - Core modules for data loading, preprocessing, and modeling
- `main.py` - Main script to run the pipeline
- `Data Sets/` - Place your `Fake News Data Set.xlsx` and `True News Data Set.xlsx` here

## Setup
1. Ensure you have Python 3.7+
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn nltk openpyxl
   ```

## Usage
Run the main script:
```bash
python main.py
```

## How it works
- Loads and merges fake/true news datasets
- Preprocesses text (cleaning, stopword removal, lemmatization)
- Trains a Logistic Regression classifier
- Evaluates accuracy and prints a classification report

## Customization
- You can modify the model or preprocessing steps in `news_classifier/`

## License
MIT
