"""Member 1 tests. Run from the project root: python -m unittest discover -s tests -v"""
import unittest

from src.exercise_bank import EXERCISE_BANK, SKILLS, DIFFICULTIES, get_exercises
from src.student_simulator import StudentSimulator, probability_correct, update_mastery


class SimulatorTests(unittest.TestCase):
    def test_exercise_bank(self):
        self.assertEqual(len(EXERCISE_BANK), 90)
        self.assertEqual(len({q["id"] for q in EXERCISE_BANK}), 90)
        self.assertEqual(len({q["question"] for q in EXERCISE_BANK}), 90)
        for skill in SKILLS:
            for difficulty in DIFFICULTIES:
                self.assertEqual(len(get_exercises(skill, difficulty)), 10)

    def test_probability_bounds_and_difficulty_order(self):
        for i in range(101):
            easy, medium, hard = [probability_correct(i/100, d) for d in DIFFICULTIES]
            self.assertTrue(0 <= hard <= medium <= easy <= 1)

    def test_probability_grows_with_mastery(self):
        for d in DIFFICULTIES:
            values = [probability_correct(i/100, d) for i in range(101)]
            self.assertTrue(all(a <= b for a, b in zip(values, values[1:])))

    def test_mastery_update(self):
        for m in (0.0, 0.4, 1.0):
            for d in DIFFICULTIES:
                self.assertTrue(m <= update_mastery(m, d, True) <= 1)
                self.assertTrue(0 <= update_mastery(m, d, False) <= m)

    def test_reproducibility(self):
        a, b = StudentSimulator(seed=42), StudentSimulator(seed=42)
        actions = [(s, d) for s in SKILLS for d in DIFFICULTIES]
        self.assertEqual([a.step(*action) for action in actions],
                         [b.step(*action) for action in actions])

    def test_skill_isolation(self):
        student = StudentSimulator(seed=42)
        before = student.get_mastery()
        result = student.step("Algebra", "Medium")
        after = student.get_mastery()
        self.assertEqual(before["Fractions"], after["Fractions"])
        self.assertEqual(before["Geometry"], after["Geometry"])
        self.assertEqual(after["Algebra"], result["mastery_after"])
        self.assertIs(type(result["correct"]), bool)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            probability_correct(-0.1, "Easy")
        with self.assertRaises(ValueError):
            get_exercises("History", "Easy")
        with self.assertRaises(ValueError):
            StudentSimulator({"Fractions": 0.5})

    def test_empirical_probability(self):
        n = 3000
        observed = sum(StudentSimulator(seed=i).step("Algebra", "Medium")["correct"]
                       for i in range(n)) / n
        expected = probability_correct(0.4, "Medium")
        self.assertLess(abs(observed - expected), 0.04)


if __name__ == "__main__":
    unittest.main()
