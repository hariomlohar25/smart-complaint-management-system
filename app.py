from flask import Flask, render_template, request, redirect, url_for, session
import sqlite3
import joblib
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = "smart-complaint-secret-key"  # required for session

# =========================
# PATH SETUP
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "database", "complaints.db")

VECTORIZER_PATH = os.path.join(BASE_DIR, "ml", "models", "vectorizer.joblib")
CATEGORY_MODEL_PATH = os.path.join(BASE_DIR, "ml", "models", "category_model.joblib")
PRIORITY_MODEL_PATH = os.path.join(BASE_DIR, "ml", "models", "priority_model.joblib")

# =========================
# LOAD ML MODELS (LOCKED)
# =========================
vectorizer = joblib.load(VECTORIZER_PATH)
category_model = joblib.load(CATEGORY_MODEL_PATH)
priority_model = joblib.load(PRIORITY_MODEL_PATH)

# =========================
# DATABASE INIT
# =========================
def init_db():
    os.makedirs(os.path.join(BASE_DIR, "database"), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            contact TEXT NOT NULL,
            complaint TEXT NOT NULL,
            category TEXT NOT NULL,
            priority TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()

init_db()

# =========================
# USER ROUTE
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    predicted_category = None
    predicted_priority = None
    success = False

    if request.method == "POST":
        name = request.form["name"]
        contact = request.form["contact"]
        complaint_text = request.form["complaint"]

        vector = vectorizer.transform([complaint_text])
        predicted_category = category_model.predict(vector)[0]
        predicted_priority = priority_model.predict(vector)[0]

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO complaints
            (name, contact, complaint, category, priority, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            name,
            contact,
            complaint_text,
            predicted_category,
            predicted_priority,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        conn.commit()
        conn.close()

        success = True

    return render_template(
        "index.html",
        category=predicted_category,
        priority=predicted_priority,
        success=success
    )

# =========================
# ADMIN LOGIN
# =========================
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = None

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin123":
            session["admin_logged_in"] = True
            return redirect(url_for("admin_dashboard"))
        else:
            error = "Invalid username or password"

    return render_template("admin_login.html", error=error)

# =========================
# ADMIN DASHBOARD (PROTECTED)
# =========================
@app.route("/admin")
def admin_dashboard():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, name, contact, complaint, category, priority, created_at
        FROM complaints
        ORDER BY id DESC
    """)
    complaints = cursor.fetchall()
    conn.close()

    return render_template("admin.html", complaints=complaints)

# =========================
# ADMIN LOGOUT
# =========================
@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    return redirect(url_for("admin_login"))

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)
