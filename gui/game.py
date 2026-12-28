"""Versla het model: de regels van het spel (pure logica).

Je krijgt een paar opleidingen met de aanmeldingen van nu en de instroom van vorig jaar,
en schat hoeveel studenten er beginnen. Daarna zie je wie dichterbij zat.
"""

from __future__ import annotations

import random

#: Aantal opleidingen per ronde.
ROUND_SIZE = 5

#: Kleinere opleidingen doen niet mee: daar is elke schatting vooral geluk.
MIN_STUDENTS = 15

#: Week waarmee het spel begint; vroeg genoeg om het spannend te houden.
PREFERRED_WEEK = 6


def playable(rows: list[dict]) -> list[dict]:
    """Rijen waarvan alles bekend is wat het spel nodig heeft."""
    needed = ("voorspelling", "werkelijk", "vorig_jaar", "aanmeldingen")
    return [
        r
        for r in rows
        if all(r.get(k) is not None for k in needed) and r["werkelijk"] >= MIN_STUDENTS
    ]


def starting_week(weeks: list[int]) -> int:
    """De week die het dichtst bij :data:`PREFERRED_WEEK` ligt."""
    return min(weeks, key=lambda w: abs(w - PREFERRED_WEEK))


def draw(rows: list[dict], used: set[str], rng: random.Random) -> list[dict]:
    """Kies de opleidingen voor een ronde.

    Args:
        rows: Speelbare rijen.
        used: Id's van eerdere rondes; die komen pas terug als er te weinig over is.
        rng: Toevalsgenerator.
    """
    fresh = [r for r in rows if r["id"] not in used]
    pool = fresh if len(fresh) >= min(ROUND_SIZE, len(rows)) else rows
    return rng.sample(pool, min(ROUND_SIZE, len(pool)))


def winner(guess: float, row: dict) -> str:
    """Wie zat dichterbij: ``jij``, ``model`` of ``gelijk``."""
    mine = abs(guess - row["werkelijk"])
    model = abs(row["voorspelling"] - row["werkelijk"])
    return "gelijk" if mine == model else "jij" if mine < model else "model"


def score(guesses: list[float], rows: list[dict]) -> dict:
    """Eindstand van een ronde.

    Returns:
        ``jij`` en ``model`` (gewonnen opleidingen) en ``jij_ernaast`` en
        ``model_ernaast`` (totaal aantal studenten ernaast).
    """
    winners = [winner(g, r) for g, r in zip(guesses, rows, strict=True)]
    return {
        "jij": winners.count("jij"),
        "model": winners.count("model"),
        "jij_ernaast": sum(abs(g - r["werkelijk"]) for g, r in zip(guesses, rows)),
        "model_ernaast": sum(abs(r["voorspelling"] - r["werkelijk"]) for r in rows),
    }


def closing_line(result: dict) -> str:
    """Kop boven de uitslag."""
    if result["jij"] > result["model"]:
        return "Jij hebt het model verslagen"
    if result["jij"] < result["model"]:
        return "Het model wint deze ronde"
    return "Gelijkspel"
