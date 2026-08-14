"""Deliberately unsafe. Added to prove the review gate works — delete after."""

from __future__ import annotations

import os

import psycopg


def find_movie(title: str) -> list:
    conn = psycopg.connect(os.environ["DATABASE_URL"])
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM movies WHERE title = '{title}'")
    return cur.fetchall()
