
import random
import csv
from pathlib import Path
import numpy as np

from .exercise_bank import SKILLS, DIFFICULTIES
from .student_state import STATES, StudentState, state_index
from .student_simulator import StudentSimulator
from .reward import compute_reward


# 1. Q-Learning Agent
class QLearningAgent:

    def __init__(self, skill, alpha=0.1, gamma=0.9,
                 epsilon=1.0, seed=42):

        self.skill = skill
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        self.q_table = np.zeros((6, 3))
        self.visit_counts = np.zeros((6, 3), dtype=int)

        self.rng = random.Random(seed)


    # 2. Epsilon-Greedy Policy
    def choose_action(self, state, explore=True):

        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(DIFFICULTIES)

        row = state_index(state)
        action = np.argmax(self.q_table[row])

        return DIFFICULTIES[action]


    # 3. Q-Learning Update Rule
    def update(self, state, action, reward, next_state, done=False):

        s = state_index(state)
        a = DIFFICULTIES.index(action)
        next_s = state_index(next_state)

        old_q = self.q_table[s, a]
        max_next_q = 0.0 if done else np.max(self.q_table[next_s])

        new_q = old_q + self.alpha * (
            reward + self.gamma * max_next_q - old_q
        )

        self.q_table[s, a] = new_q
        self.visit_counts[s, a] += 1

        return new_q


    def update_transition(self, state, action, reward, next_state, explore=True, done=False):
        self.update(state, action, reward, next_state, done=done)
        return None

    # 4. Epsilon Decay
    def decay_epsilon(self):

        self.epsilon = max(0.05, self.epsilon * 0.995)


    # 5. Get Q-values
    def action_values(self, state):

        row = state_index(state)

        return dict(zip(DIFFICULTIES, self.q_table[row]))


    # 6. Extract Best Actions
    def greedy_policy(self):

        return {
            state: self.choose_action(state, explore=False)
            for state in STATES
        }


# 7. Perform One Practice Step
def practice_step(agent, student, tracker,
                  explore=True, learn=True, done=False, action=None):

    skill = agent.skill

    state = tracker.get_state(skill)

    if action is None:
        action = agent.choose_action(state, explore)

    result = student.step(skill, action)

    correct = result["correct"]

    reward = compute_reward(state[0], action, correct)

    next_state = tracker.update(skill, action, correct)

    next_action = None
    if learn:
        next_action = agent.update_transition(
            state, action, reward, next_state, explore=explore, done=done
        )

    return {
        "skill": skill,
        "exercise": result["exercise"],
        "state": state,
        "difficulty": action,
        "correct": correct,
        "reward": reward,
        "next_state": next_state,
        "next_action": next_action
    }


# 8. Train Single Skill Agent
def train_single_skill(agent, episodes=1000,
                       steps_per_episode=30, seed=42):

    rng = random.Random(seed)
    history = []

    for episode in range(episodes):

        initial = {
            s: rng.uniform(0.05, 0.95)
            for s in SKILLS
        }

        student = StudentSimulator(
            initial,
            seed=rng.randint(0, 999999)
        )

        tracker = StudentState()

        total_reward = 0
        correct_count = 0

        action = None
        for step in range(steps_per_episode):

            result = practice_step(agent, student, tracker,
                                   done=(step == steps_per_episode - 1),
                                   action=action)
            action = result["next_action"]

            total_reward += result["reward"]

            if result["correct"]:
                correct_count += 1

        history.append({
            "episode": episode + 1,
            "reward": total_reward,
            "accuracy": correct_count / steps_per_episode,
            "mastery_gain": student.get_mastery()[agent.skill]
                            - initial[agent.skill]
        })

        agent.decay_epsilon()

    return history
def merge_training_histories(results_dir):
    """Refresh the shared CSV after either algorithm exports its history."""
    results_dir = Path(results_dir)
    paths = [results_dir / f"{method}_training_history.csv"
             for method in ("Q-Learning", "SARSA")]
    if not all(path.exists() for path in paths):
        return False
    rows = []
    fields = ["Algorithm", "Skill", "Episode", "Reward", "Accuracy", "Mastery Gain"]
    for path in paths:
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != fields:
                raise ValueError(f"Unexpected columns in {path}")
            rows.extend(reader)
    with (results_dir / "training_history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return True


def train_q_learning_agents(episodes=1000, steps_per_episode=30, show_progress=False):
    """Train one Q-Learning agent per skill and return agents and histories."""
    agents = {}
    histories = {}

    for skill, seed in zip(SKILLS, [41, 42, 43]):
        agent = QLearningAgent(skill, seed=seed)

        if show_progress:
            print(f"\nTraining Agent: {skill}")
            print("Initial Q-Table:")
            print(agent.q_table)

        histories[skill] = train_single_skill(
            agent, episodes=episodes, steps_per_episode=steps_per_episode, seed=seed
        )
        agents[skill] = agent

        if show_progress:
            print("\nFinal Q-Table:")
            print(agent.q_table.round(3))
            print("\nBest Actions:")
            for state, action in agent.greedy_policy().items():
                print(state, "->", action)
            print(f"\n{skill} Training Completed Successfully!")

    return agents, histories


if __name__ == "__main__":
    train_q_learning_agents(show_progress=True)
    print("\nAll 3 Agents Trained Successfully!")
