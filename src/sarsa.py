"""On-policy SARSA using the same environment and policy as Q-Learning."""
from .q_learning import QLearningAgent, train_single_skill
from .exercise_bank import SKILLS, DIFFICULTIES
from .student_state import state_index


class SARSAAgent(QLearningAgent):
    def update(self, state, action, reward, next_state, next_action=None, done=False):
        s = state_index(state)
        a = DIFFICULTIES.index(action)
        old_q = self.q_table[s, a]
        future = 0.0 if done else self.q_table[state_index(next_state), DIFFICULTIES.index(next_action)]
        new_q = old_q + self.alpha * (reward + self.gamma * future - old_q)
        self.q_table[s, a] = new_q
        self.visit_counts[s, a] += 1
        return new_q


    def update_transition(self, state, action, reward, next_state, explore=True, done=False):
        next_action = None if done else self.choose_action(next_state, explore)
        self.update(state, action, reward, next_state, next_action, done)
        return next_action


def train_sarsa_agents(episodes=1000, steps_per_episode=30, show_progress=False):
    """Train one SARSA agent per skill and return agents and histories."""
    agents = {}
    histories = {}

    for skill, seed in zip(SKILLS, [41, 42, 43]):
        agent = SARSAAgent(skill, seed=seed)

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
    train_sarsa_agents(show_progress=True)
    print("\nAll 3 Agents Trained Successfully!")
