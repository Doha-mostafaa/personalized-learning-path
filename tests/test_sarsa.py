import unittest
import numpy as np
from src.sarsa import SARSAAgent, train_single_skill
from src.q_learning import QLearningAgent
from src.exercise_bank import SKILLS


class TestSARSA(unittest.TestCase):
    def test_table(self):
        self.assertEqual(SARSAAgent('Algebra').q_table.shape, (6, 3))

    def test_on_policy_update(self):
        agent = SARSAAgent('Algebra')
        agent.q_table[2] = [0.2, 0.8, 0.1]
        agent.q_table[3, 1] = 0.5
        self.assertAlmostEqual(agent.update(('Medium','Incorrect'), 'Medium', 1, ('Medium','Correct'), 'Easy'), 0.568)

    def test_terminal(self):
        for cls in (SARSAAgent, QLearningAgent):
            agent = cls('Algebra')
            agent.q_table[2] = 10
            self.assertAlmostEqual(agent.update(('Medium','Incorrect'), 'Medium', 1, ('Medium','Correct'), done=True), 0.1)

    def test_independent(self):
        a, b = SARSAAgent('Algebra'), SARSAAgent('Geometry')
        a.q_table[0,0] = 5
        self.assertEqual(b.q_table[0,0], 0)

    def test_training(self):
        for skill in SKILLS:
            agent = SARSAAgent(skill)
            history = train_single_skill(agent, episodes=100)
            self.assertEqual(len(history), 100)
            self.assertEqual(agent.visit_counts.sum(), 3000)
            self.assertTrue(np.any(agent.q_table != 0))

    def test_reproducible(self):
        a, b = SARSAAgent('Algebra'), SARSAAgent('Algebra')
        self.assertEqual(train_single_skill(a, 10), train_single_skill(b, 10))
        np.testing.assert_array_equal(a.q_table, b.q_table)
