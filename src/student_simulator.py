"""Member 1: simulated learner, answer probability, and true mastery updates."""

import random
from .exercise_bank import SKILLS, DIFFICULTIES, get_exercises

SEED = 42

PROBABILITY_ANCHORS = {
    "Easy":   (0.55, 0.85, 0.98),
    "Medium": (0.30, 0.65, 0.90),
    "Hard":   (0.10, 0.35, 0.75)
}

def probability_correct(mastery, difficulty):
    if not 0 <= mastery <= 1:
        raise ValueError("Mastery must be between 0 and 1")
    if difficulty not in DIFFICULTIES:
        raise ValueError("Invalid difficulty")

    low, mid, high = PROBABILITY_ANCHORS[difficulty]
    if mastery <= 0.5:
        return low + (mid - low) * (mastery / 0.5)
    return mid + (high - mid) * ((mastery - 0.5) / 0.5)

LEARNING_RATES = {"Easy": 0.03, "Medium": 0.05, "Hard": 0.07}
ERROR_RATES = {"Easy": 0.03, "Medium": 0.02, "Hard": 0.01}

def update_mastery(mastery, difficulty, correct):
    if not 0 <= mastery <= 1:
        raise ValueError("Mastery must be between 0 and 1")
    if difficulty not in DIFFICULTIES:
        raise ValueError("Invalid difficulty")

    if correct:
        mastery += LEARNING_RATES[difficulty] * (1 - mastery)
    else:
        mastery -= ERROR_RATES[difficulty] * mastery
    return max(0.0, min(1.0, mastery))

class StudentSimulator:
    def __init__(self, initial_mastery=None, seed=SEED):
        if initial_mastery is None:
            initial_mastery = {skill: 0.4 for skill in SKILLS}

        if set(initial_mastery) != set(SKILLS):
            raise ValueError("Provide one mastery value for each skill")
        if any(not 0 <= value <= 1 for value in initial_mastery.values()):
            raise ValueError("All mastery values must be between 0 and 1")

        self._mastery = dict(initial_mastery)
        self._exercise_rng = random.Random(seed)
        self._answer_rng = random.Random(seed + 1)

    def get_mastery(self):
        return self._mastery.copy()

    def sample_exercise(self, skill, difficulty):
        return self._exercise_rng.choice(get_exercises(skill, difficulty))

    def step(self, skill, difficulty):
        exercise = self.sample_exercise(skill, difficulty)
        before = self._mastery[skill]
        probability = probability_correct(before, difficulty)

        correct = self._answer_rng.random() < probability
        after = update_mastery(before, difficulty, correct)
        self._mastery[skill] = after

        return {
            "skill": skill,
            "difficulty": difficulty,
            "exercise": exercise,
            "correct": correct,
            "probability_correct": probability,
            "mastery_before": before,
            "mastery_after": after
        }
