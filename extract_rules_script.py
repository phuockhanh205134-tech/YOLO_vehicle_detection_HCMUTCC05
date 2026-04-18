"""
Extract decision rules from the trained DQN agent.
"""

import os
from rl.dqn_agent import DQNAgent
from explainability.rule_extractor import RuleExtractor
from config import MODEL_SAVE_DIR

def run():
    model_path = os.path.join(MODEL_SAVE_DIR, "dqn_best.pt")
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Train the model first.")
        return
    
    # Load agent
    agent = DQNAgent()
    agent.load(model_path)
    
    # Extract rules
    extractor = RuleExtractor(agent)
    extractor.extract_rules(max_depth=4)
    extractor.print_rules(top_n=5)
    extractor.save_rules()

if __name__ == "__main__":
    run()
