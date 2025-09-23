MULTI_TASK_TRADE = True
SAFE_TRADE_ON_ZERO = False

RL_PLANNER = {
    "enable_two_stage_negotiation": True,
    "trade_success_reward": 5.0,
    "trade_failure_penalty": 1.0,
    "distance_improvement_weight": 0.1,
    "slack_improvement_weight": 0.1,
    "improvement_reward_clip": 1.0,
    "negotiate_decision_epsilon": 0.2,
    "negotiate_value_threshold": 0.0,
    "boltzmann_temperature": 1.0,
}
