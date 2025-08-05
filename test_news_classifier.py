import os
from news_classifier.data_loader import load_data
from news_classifier.preprocessing import preprocess_text
from news_classifier.model import NewsClassifier
from sklearn.model_selection import train_test_split


FAKE_PATH = os.path.join('Data Sets', 'Fake News Data Set.csv')
TRUE_PATH = os.path.join('Data Sets', 'True News Data Set.csv')

def test_data_loading():
    df = load_data(FAKE_PATH, TRUE_PATH)
    assert 'text' in df.columns, "Missing 'text' column in loaded data."
    assert 'label' in df.columns, "Missing 'label' column in loaded data."
    assert len(df) > 0, "Loaded DataFrame is empty."
    print("test_data_loading passed.")

def test_preprocessing():
    sample = "This is a TEST sentence, with punctuation!"
    processed = preprocess_text(sample)
    assert processed.islower(), "Preprocessing should lowercase text."
    assert all(c.isalpha() or c.isspace() for c in processed), "Preprocessing should remove punctuation."
    print("test_preprocessing passed.")

def test_model_training_and_prediction():
    df = load_data(FAKE_PATH, TRUE_PATH)
    df['text'] = df['text'].apply(preprocess_text)
    X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)
    clf = NewsClassifier()
    clf.train(X_train, y_train)
    preds = clf.predict(X_test)
    assert len(preds) == len(y_test), "Prediction length mismatch."
    acc = clf.model.score(clf.vectorizer.transform(X_test), y_test)
    assert acc > 0.5, f"Model accuracy too low: {acc}"
    print(f"test_model_training_and_prediction passed. Accuracy: {acc}")

def test_empty_input():
    clf = NewsClassifier()
    try:
        preds = clf.predict([""])
    except Exception as e:
        print(f"test_empty_input raised exception as expected: {e}")
    else:
        print("test_empty_input passed (no exception raised).")

if __name__ == "__main__":
    test_data_loading()
    test_preprocessing()
    test_model_training_and_prediction()
    test_empty_input()
