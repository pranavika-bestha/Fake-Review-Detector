import os
import pickle
import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

MODEL_FILE = "model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
DATASET_FILE = "reviews_dataset.csv"  # make sure this CSV is in your project folder

# Check if model and vectorizer exist; if not, train and save
if not (os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE)):
    print("Training model and vectorizer...")

    # Load dataset
    df = pd.read_csv(DATASET_FILE)

    # Convert labels to 0 (genuine) and 1 (fake)
    df['label'] = df['label'].map({'genuine': 0, 'fake': 1})

    # Vectorize text
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['review'])
    y = df['label']

    # Train model
    model = LogisticRegression()
    model.fit(X, y)

    # Save model and vectorizer
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    print("Model and vectorizer trained and saved!")
else:
    # Load existing model and vectorizer
    model = pickle.load(open(MODEL_FILE, "rb"))
    vectorizer = pickle.load(open(VECTORIZER_FILE, "rb"))


# Routes

@app.route('/')
def index():
    return render_template('main.html')


@app.route('/contact', methods=['GET', 'POST'])
def contact():
    thank_you_message = None
    if request.method == 'POST':
        name = request.form.get('name')
        message = request.form.get('message')
        thank_you_message = f"Thank you, {name}. Your message has been received!"
    return render_template('main.html', thank_you_message=thank_you_message)


@app.route('/review', methods=['GET', 'POST'])
def review():
    prediction = None
    review_text = None
    if request.method == 'POST':
        review_text = request.form.get('review')
        if review_text:
            review_vector = vectorizer.transform([review_text])
            pred = model.predict(review_vector)[0]
            prediction = "Fake Review" if pred == 1 else "Genuine Review"
    return render_template('main.html', prediction=prediction, review_text=review_text)


if __name__ == '__main__':
    app.run(debug=True)
