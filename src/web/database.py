import sqlite3

from src.config import DB_PATH
from werkzeug.security import generate_password_hash, check_password_hash


def create_tables():
    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS users (
      id INTEGER PRIMARY KEY,
      username TEXT NOT NULL UNIQUE,
      password_hash TEXT NOT NULL
      )
  """)

    conn.execute("""
      CREATE TABLE IF NOT EXISTS activity (
        id integer PRIMARY KEY,
        user_id INTEGER NOT NULL REFERENCES users(id),
        label TEXT NOT NULL,
        start_time REAL NOT NULL,
        end_time REAL NOT NULL
        )
   """)

    conn.commit()
    conn.close()


def add_user(username, password):
    password_hash = generate_password_hash(password)
    conn = sqlite3.connect(DB_PATH)

    try:
        # insertnemo
        conn.execute(
            """
          INSERT INTO users (username, password_hash)
          VALUES (?, ?)
        """,
            (username, password_hash),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def check_user(username, password):

    conn = sqlite3.connect(DB_PATH)

    row = conn.execute(
        "SELECT id, password_hash FROM users WHERE username = ?",
        (username,),
    ).fetchone()

    conn.close()

    if row is None:
        return None

    if check_password_hash(row[1], password):
        return row[0]

    return None


if __name__ == "__main__":
    create_tables()
