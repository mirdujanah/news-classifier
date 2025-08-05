"""
Project Initialization Note:
This project was initialized to classify news articles as fake or true using Natural Language Processing and machine learning techniques. It loads datasets, preprocesses text, trains a classifier, and evaluates its performance.

Code Explanation Note:
The code loads fake and true news datasets, preprocesses the text (cleaning, stopword removal, lemmatization), splits the data, trains a Logistic Regression model, and evaluates its accuracy. The pipeline is modular for easy extension.

Creator: mirdujanah
"""
import os
from news_classifier.data_loader import load_data
from news_classifier.preprocessing import preprocess_text
from news_classifier.model import NewsClassifier
from sklearn.model_selection import train_test_split

FAKE_PATH = os.path.join('Data Sets', 'Fake News Data Set.csv')
TRUE_PATH = os.path.join('Data Sets', 'True News Data Set.csv')

def main():
    df = load_data(FAKE_PATH, TRUE_PATH)
    print('Columns:', df.columns.tolist())
    df['text'] = df['text'].apply(preprocess_text)
    X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)
    clf = NewsClassifier()
    clf.train(X_train, y_train)
    print('Evaluation on test set:')
    clf.evaluate(X_test, y_test)

if __name__ == '__main__':
    main()
