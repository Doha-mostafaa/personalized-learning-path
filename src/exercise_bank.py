"""Member 1: reproducible exercise bank."""

from fractions import Fraction

SKILLS = ("Fractions", "Algebra", "Geometry")
DIFFICULTIES = ("Easy", "Medium", "Hard")

def build_exercise_bank():
    bank = []

    def add(skill, difficulty, number, question, answer):
        bank.append({
            "id": f"{skill[:3].upper()}-{difficulty[0]}-{number:02d}",
            "skill": skill,
            "difficulty": difficulty,
            "question": question,
            "answer": str(answer)
        })

    for i in range(1, 11):
        # Fractions: same denominator, different denominators, combined operations
        d = i + 3
        add("Fractions", "Easy", i,
            f"Simplify 1/{d} + 2/{d}.", Fraction(3, d))

        add("Fractions", "Medium", i,
            f"Simplify 1/{d} + 2/{d+1}.",
            Fraction(1, d) + Fraction(2, d+1))

        add("Fractions", "Hard", i,
            f"Simplify (1/{d} + 2/{d+1}) * 3/{d+2}.",
            (Fraction(1, d) + Fraction(2, d+1)) * Fraction(3, d+2))

        # Algebra: one-step, two-step, variables on both sides
        x = i + 1
        b = i + 2
        a = i + 2
        add("Algebra", "Easy", i,
            f"Solve x + {b} = {x+b}.", x)

        add("Algebra", "Medium", i,
            f"Solve {a}x + {b} = {a*x+b}.", x)

        rhs = 2*x + b
        add("Algebra", "Hard", i,
            f"Solve {a+2}x + {b} = {a}x + {rhs}.", x)

        # Geometry: perimeter, triangle area, composite area
        length, width = i + 5, i + 2
        add("Geometry", "Easy", i,
            f"A rectangle is {length} cm long and {width} cm wide. "
            "Find its perimeter in cm.", 2*(length + width))

        add("Geometry", "Medium", i,
            f"A triangle has base {length} cm and height {width} cm. "
            "Find its area in square cm.", Fraction(length*width, 2))

        add("Geometry", "Hard", i,
            f"A {length} cm by {width} cm rectangle has a 2 cm by 2 cm "
            "square cut out. Find the remaining area in square cm.",
            length*width - 4)

    return bank


EXERCISE_BANK = build_exercise_bank()

def get_exercises(skill, difficulty):
    if skill not in SKILLS or difficulty not in DIFFICULTIES:
        raise ValueError("Invalid skill or difficulty")
    return [q.copy() for q in EXERCISE_BANK
            if q["skill"] == skill and q["difficulty"] == difficulty]
