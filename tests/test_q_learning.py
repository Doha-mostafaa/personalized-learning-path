import unittest
import numpy as np

from src.q_learning import QLearningAgent, train_single_skill, practice_step
from src.student_simulator import StudentSimulator
from src.student_state import StudentState
from src.reward import compute_reward


class TestQLearning(unittest.TestCase):

    # Test Q-Table
    def test_table(self):

        agent = QLearningAgent("Algebra")

        self.assertEqual(agent.q_table.shape, (6, 3))
        self.assertTrue(np.all(agent.q_table == 0))


    # Test Q-Learning Update
    def test_update(self):

        agent = QLearningAgent("Algebra")

        agent.q_table[3, 1] = 0.5
        agent.q_table[2, 1] = 0.8

        value = agent.update(
            ("Medium", "Incorrect"),
            "Medium",
            1,
            ("Medium", "Correct")
        )

        self.assertAlmostEqual(value, 0.622)


    # Test Best Action
    def test_best_action(self):

        agent = QLearningAgent("Algebra", epsilon=0)

        agent.q_table[3] = [0.2, 0.8, 0.1]

        action = agent.choose_action(("Medium", "Incorrect"))

        self.assertEqual(action, "Medium")


    # Test Exploration
    def test_exploration(self):

        agent = QLearningAgent("Algebra")
        actions = set()

        for i in range(100):
            actions.add(agent.choose_action(("Medium", "Incorrect")))

        self.assertEqual(actions, {"Easy", "Medium", "Hard"})


    # Test Epsilon Decay
    def test_epsilon(self):

        agent = QLearningAgent("Algebra")

        agent.decay_epsilon()

        self.assertAlmostEqual(agent.epsilon, 0.995)

        for i in range(1000):
            agent.decay_epsilon()

        self.assertAlmostEqual(agent.epsilon, 0.05)


    # Test Training All Skills
    def test_training(self):

        for skill in ["Fractions", "Algebra", "Geometry"]:

            agent = QLearningAgent(skill)

            history = train_single_skill(agent)

            self.assertEqual(len(history), 1000)
            self.assertEqual(agent.visit_counts.sum(), 30000)
            self.assertTrue(np.all(agent.visit_counts > 0))
            self.assertTrue(np.any(agent.q_table != 0))


    # Test Independent Agents
    def test_independent_agents(self):

        a = QLearningAgent("Algebra")
        b = QLearningAgent("Geometry")

        a.q_table[0, 0] = 1

        self.assertEqual(b.q_table[0, 0], 0)


    # Test Practice Step
    def test_practice(self):

        agent = QLearningAgent("Algebra")
        student = StudentSimulator(seed=42)
        tracker = StudentState()

        before = agent.q_table.copy()

        result = practice_step(
            agent, student, tracker,
            explore=False, learn=False
        )

        reward = compute_reward(
            result["state"][0],
            result["difficulty"],
            result["correct"]
        )

        self.assertEqual(result["reward"], reward)
        self.assertEqual(result["next_state"], tracker.get_state("Algebra"))
        self.assertTrue(np.array_equal(before, agent.q_table))


if __name__ == "__main__":
    unittest.main()
