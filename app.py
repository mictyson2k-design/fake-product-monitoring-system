from flask import Flask, render_template, request
import pickle
import mysql.connector

app = Flask(__name__)

# -----------------------------
# Load Machine Learning Model
# -----------------------------
with open("model.pkl", "rb") as file:
    model, vectorizer = pickle.load(file)

# -----------------------------
# Connect to MySQL Database
# -----------------------------
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="steve4273",   # change if needed
    database="fake_product_db"
)

cursor = db.cursor()

# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]

    # Convert review text into vector
    review_vector = vectorizer.transform([review])

    # Predict using ML model
    prediction = model.predict(review_vector)

    if prediction[0] == 1:
        result = "Real Review ✅"
    else:
        result = "Fake Review ❌"

    # Save to MySQL
    sql = "INSERT INTO reviews (review, prediction) VALUES (%s, %s)"
    values = (review, result)
    cursor.execute(sql, values)
    db.commit()

    return render_template("result.html", result=result)


# -----------------------------
# Dashboard Route
# -----------------------------
@app.route("/dashboard")
def dashboard():

    # Total reviews
    cursor.execute("SELECT COUNT(*) FROM reviews")
    total = cursor.fetchone()[0]

    # Fake reviews count
    cursor.execute("SELECT COUNT(*) FROM reviews WHERE prediction='Fake Review ❌'")
    fake = cursor.fetchone()[0]

    # Real reviews count
    cursor.execute("SELECT COUNT(*) FROM reviews WHERE prediction='Real Review ✅'")
    real = cursor.fetchone()[0]

    return render_template(
        "dashboard.html",
        total=total,
        fake=fake,
        real=real
    )


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)