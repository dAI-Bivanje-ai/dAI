import threading
import time
import logging
import secrets

from flask import Flask, jsonify, render_template, request, redirect, session

from src.config import WEB_HOST, WEB_PORT
from src.realtime.main_rt import run_pipeline
from src.realtime.serial_reader import LiveSerialReader
from src.web.database import add_user, create_tables, check_user

current_state = {
    "imu": None,
    "mic": None,
    "rms": 0,
    "time": 0,
    "error": False,
    "connected": False,
}


def website_save(imu, mic, rms):
    current_state["imu"] = imu
    current_state["mic"] = mic
    current_state["rms"] = rms
    current_state["time"] = time.time()


def pipeline_runner(reader):
    try:
        run_pipeline(website_save, reader)
    except Exception:
        logging.exception("Pipeline se je ustavil")
        current_state["error"] = True


app = Flask(__name__)

app.secret_key = secrets.token_hex()


@app.route("/")
def run_app():
    return render_template("index.html")


@app.route("/api/state")
def get_state():
    current_state["connected"] = reader.is_connected()
    return jsonify(current_state)


@app.route("/twin")
def run_twin():
    return render_template("twin.html")


@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        if not username or not password:
            return render_template(
                "register.html", error="Vpiši uporabniško ime in geslo"
            )

        if not add_user(username, password):
            return render_template(
                "register.html", error="To uporabniško ime je že zasedeno"
            )

        return redirect("/login")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        if not username or not password:
            return render_template("login.html", error="Vpiši uporabniško ime in geslo")

        user_id = check_user(username, password)

        if user_id is None:
            return render_template(
                "login.html", error="Napačno uporabniško ime ali geslo"
            )

        session["user_id"] = user_id
        return redirect("/twin")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


if __name__ == "__main__":
    create_tables()
    reader = LiveSerialReader()

    pipeline_thread = threading.Thread(target=pipeline_runner, args=(reader,))
    pipeline_thread.start()

    app.run(host=WEB_HOST, port=WEB_PORT)

    reader.running = False
    pipeline_thread.join()
