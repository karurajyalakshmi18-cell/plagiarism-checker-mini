from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/check', methods=['POST'])
def check():
    text1 = request.form['text1']
    text2 = request.form['text2']

    texts = [text1, text2]

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(texts)

    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])
    percentage = round(float(similarity[0][0]) * 100, 2)

    return render_template('index.html', result=percentage)

if __name__ == '__main__':
    app.run(debug=True)