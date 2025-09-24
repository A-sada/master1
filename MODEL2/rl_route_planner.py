"""Reinforcement-learning based routing support for VRPTW negotiation agents."""
from __future__ import annotations

import math
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # Optional dependency
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical
except ImportError:  # pragma: no cover - torch might not be installed on all setups
    torch = None
    nn = None
    optim = None
    Categorical = None

from classes import Task
from rl import features as feature_utils


def _euclidean_xy(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


@dataclass
class PlannerConfig:
    max_tasks: int
    gamma: float = 0.99
    hidden_size: int = 128
    learning_rate: float = 1e-3
    epsilon_start: float = 1.0
    epsilon_min: float = 0.1
    epsilon_decay: float = 0.995
    replay_size: int = 50000
    batch_size: int = 64
    warmup: int = 512
    target_sync: int = 250
    wait_penalty: float = 0.1
    late_penalty: float = 5.0
    completion_bonus: float = 10.0
    infeasible_penalty: float = 25.0
    trade_success_reward: float = 5.0
    trade_failure_penalty: float = 1.0
    distance_improvement_weight: float = 0.1
    slack_improvement_weight: float = 0.1
    improvement_reward_clip: float = 1.0
    enable_two_stage_negotiation: bool = True
    negotiate_decision_epsilon: float = 0.2
    negotiate_value_threshold: float = 0.0
    boltzmann_temperature: float = 1.0


class VRPTWRoutingEnv:
    """Environment that scores routes for a single vehicle."""

    def __init__(self, config: PlannerConfig):
        self.config = config
        self.state_dim = 7
        base_action_dim = 8
        self.action_dim = base_action_dim + (
            4 if feature_utils.ENABLE_RL_FEATURE_EXT else 0
        )
        self._tasks: List[Task] = []
        self._remaining: List[Task] = []
        self._feasible_indices: List[int] = []
        self.capacity: float = 0.0
        self.remaining_capacity: float = 0.0
        self.depot: Tuple[float, float] = (0.0, 0.0)
        self.current_x: float = 0.0
        self.current_y: float = 0.0
        self.current_time: float = 0.0
        self._time_scale: float = 1.0
        self._distance_scale: float = 1.0
        self.route: List[Task] = []
        self.total_reward: float = 0.0
        self.total_distance: float = 0.0
        self.total_lateness: float = 0.0
        self._baseline_distance: Optional[float] = None
        self._baseline_slack: Optional[float] = None
        self._baseline_lateness: Optional[float] = None
        self._scenario_id: Optional[str] = None

    def reset(self, tasks: Sequence[Task], capacity: float, dep_x: float, dep_y: float) -> Tuple[np.ndarray, np.ndarray]:
        scenario_ids = {
            getattr(task, "scenario_id")
            for task in tasks
            if hasattr(task, "scenario_id")
        }
        if len(scenario_ids) > 1:
            raise ValueError(
                "VRPTW environment received tasks from multiple scenarios within a single route."
            )
        self._scenario_id = next(iter(scenario_ids)) if scenario_ids else None

        self._tasks = list(tasks)
        self._remaining = list(tasks)
        self.capacity = capacity
        self.remaining_capacity = capacity
        self.depot = (dep_x, dep_y)
        self.current_x, self.current_y = dep_x, dep_y
        self.current_time = 0.0
        self.route = []
        self.total_reward = 0.0
        self.total_distance = 0.0
        self.total_lateness = 0.0
        (
            self._baseline_distance,
            self._baseline_slack,
            self._baseline_lateness,
        ) = self._evaluate_route(self._tasks)
        if not self._tasks:
            self._time_scale = 1.0
            self._distance_scale = 1.0
        else:
            due_dates = [task.due_date for task in self._tasks]
            ready_times = [task.ready_time for task in self._tasks]
            self._time_scale = max(max(due_dates), max(ready_times), 1.0)
            xs = [task.x_coordinate for task in self._tasks]
            ys = [task.y_coordinate for task in self._tasks]
            xs.append(dep_x)
            ys.append(dep_y)
            span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            self._distance_scale = max(span, 1.0)
        return self._state_vector(), self._candidate_matrix()

    def step(self, candidate_index: int) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, float]]:
        if candidate_index < 0:
            penalty = -self.config.trade_failure_penalty if self.config.trade_failure_penalty > 0 else 0.0
            self.total_reward += penalty
            info = self._info_snapshot()
            info["trade_outcome"] = 0.0
            info["total_reward"] = self.total_reward
            return self._state_vector(), np.zeros((0, self.action_dim), dtype=np.float32), penalty, True, info

        if candidate_index >= len(self._feasible_indices):
            penalty = -self.config.infeasible_penalty
            self.total_reward += penalty
            info = self._info_snapshot()
            info["trade_outcome"] = 0.0
            info["total_reward"] = self.total_reward
            return self._state_vector(), np.zeros((0, self.action_dim), dtype=np.float32), penalty, True, info
        task_idx = self._feasible_indices[candidate_index]
        task = self._remaining.pop(task_idx)
        travel_distance = _euclidean_xy(self.current_x, self.current_y, task.x_coordinate, task.y_coordinate)
        arrival_time = self.current_time + travel_distance
        wait_time = max(0.0, task.ready_time - arrival_time)
        start_service = arrival_time + wait_time
        finish_time = start_service + task.service_time
        lateness = max(0.0, finish_time - task.due_date)

        reward = -travel_distance - self.config.wait_penalty * wait_time - self.config.late_penalty * lateness
        self.total_distance += travel_distance
        self.total_lateness += lateness

        self.current_x = task.x_coordinate
        self.current_y = task.y_coordinate
        self.current_time = finish_time
        self.remaining_capacity -= task.weight
        self.route.append(task)

        info = self._info_snapshot()
        info["trade_outcome"] = math.nan

        if not self._remaining:
            final_distance, final_slack, final_lateness = self._evaluate_route(self.route)
            info.update(
                {
                    "final_distance": final_distance,
                    "final_slack": final_slack,
                    "final_lateness": final_lateness,
                }
            )
            reward += self.config.completion_bonus
            baseline_distance = self._baseline_distance if self._baseline_distance is not None else final_distance
            baseline_slack = self._baseline_slack if self._baseline_slack is not None else final_slack
            distance_improvement = max(0.0, baseline_distance - final_distance)
            slack_improvement = max(0.0, final_slack - baseline_slack)
            info["distance_improvement"] = distance_improvement
            info["slack_improvement"] = slack_improvement
            distance_bonus = min(
                self.config.improvement_reward_clip,
                self.config.distance_improvement_weight * distance_improvement,
            )
            slack_bonus = min(
                self.config.improvement_reward_clip,
                self.config.slack_improvement_weight * slack_improvement,
            )
            shaping_reward = distance_bonus + slack_bonus
            success_flag = distance_improvement > 0.0 or slack_improvement > 0.0
            if success_flag:
                shaping_reward += self.config.trade_success_reward
                info["trade_outcome"] = 1.0
            else:
                shaping_reward -= self.config.trade_failure_penalty
                info["trade_outcome"] = 0.0
            reward += shaping_reward

        self.total_reward += reward
        info["total_reward"] = self.total_reward
        next_candidates = self._candidate_matrix()
        done = len(next_candidates) == 0
        next_state = self._state_vector()
        return next_state, next_candidates, reward, done, info

    def _candidate_matrix(self) -> np.ndarray:
        self._feasible_indices = []

        if not self._remaining:
            return np.zeros((0, self.action_dim), dtype=np.float32)

        tasks_lookup = {task.id: task for task in self._remaining}
        travel_matrix = self._build_travel_matrix(tasks_lookup)
        time_windows = {
            task_id: (task.ready_time, task.due_date) for task_id, task in tasks_lookup.items()
        }
        service_times = {task_id: task.service_time for task_id, task in tasks_lookup.items()}
        task_demand = {task_id: task.weight for task_id, task in tasks_lookup.items()}
        routing_data = feature_utils.RoutingData(
            tasks=tasks_lookup,
            travel_matrix=travel_matrix,
            time_windows=time_windows,
            service_times=service_times,
            task_demand=task_demand,
            start_node=feature_utils.CURRENT_NODE_LABEL,
            start_time=self.current_time,
            waiting_penalty=self.config.wait_penalty,
            late_penalty=self.config.late_penalty,
            capacity=self.capacity,
            remaining_capacity=self.remaining_capacity,
            time_scale=self._time_scale,
            distance_scale=self._distance_scale,
            depot_coord=self.depot,
        )

        state_vec = self._state_vector()
        features: List[np.ndarray] = []
        route_context = [task.id for task in self.route]

        for idx, task in enumerate(self._remaining):
            if task.weight > self.remaining_capacity:
                continue
            travel_distance = travel_matrix[feature_utils.CURRENT_NODE_LABEL][task.id]
            arrival_time = self.current_time + travel_distance
            start_service = max(arrival_time, task.ready_time)
            finish_time = start_service + task.service_time
            if finish_time > task.due_date and lateness_exceeds_window(finish_time, task.due_date):
                continue
            feature_vec = feature_utils.build_candidate_features(
                state_vec,
                route_context,
                task.id,
                routing_data,
            )
            features.append(feature_vec)
            self._feasible_indices.append(idx)
        if not features:
            return np.zeros((0, self.action_dim), dtype=np.float32)
        return np.asarray(features, dtype=np.float32)

    def _build_travel_matrix(self, tasks: Dict[int, Task]) -> Dict[Any, Dict[Any, float]]:
        """Construct a symmetric travel matrix including the current position."""

        nodes: Dict[Any, Tuple[float, float]] = {
            feature_utils.CURRENT_NODE_LABEL: (self.current_x, self.current_y)
        }
        for task_id, task in tasks.items():
            nodes[task_id] = (task.x_coordinate, task.y_coordinate)

        matrix: Dict[Any, Dict[Any, float]] = {}
        for origin, (ox, oy) in nodes.items():
            row: Dict[Any, float] = {}
            for destination, (dx, dy) in nodes.items():
                row[destination] = _euclidean_xy(ox, oy, dx, dy)
            matrix[origin] = row
        return matrix

    def _state_vector(self) -> np.ndarray:
        remaining = len(self._remaining)
        capacity_ratio = self.remaining_capacity / max(self.capacity, 1.0)
        time_ratio = self.current_time / max(self._time_scale, 1.0)
        tasks_ratio = remaining / max(self.config.max_tasks, 1)
        if remaining:
            ready_times = np.array([t.ready_time for t in self._remaining], dtype=np.float32)
            due_dates = np.array([t.due_date for t in self._remaining], dtype=np.float32)
            weights = np.array([t.weight for t in self._remaining], dtype=np.float32)
            ready_mean = float(ready_times.mean() / max(self._time_scale, 1.0))
            due_mean = float(due_dates.mean() / max(self._time_scale, 1.0))
            weight_mean = float(weights.mean() / max(self.capacity, 1.0))
        else:
            ready_mean = 0.0
            due_mean = 0.0
            weight_mean = 0.0
        dist_home = _euclidean_xy(self.current_x, self.current_y, *self.depot) / max(self._distance_scale, 1.0)
        return np.asarray(
            [capacity_ratio, time_ratio, tasks_ratio, ready_mean, due_mean, weight_mean, dist_home], dtype=np.float32
        )

    def candidate_count(self) -> int:
        return len(self._feasible_indices)

    def _evaluate_route(self, route: Sequence[Task]) -> Tuple[float, float, float]:
        if not route:
            return 0.0, 0.0, 0.0
        total_distance = 0.0
        total_slack = 0.0
        total_lateness = 0.0
        current_x, current_y = self.depot
        current_time = 0.0
        for task in route:
            travel = _euclidean_xy(current_x, current_y, task.x_coordinate, task.y_coordinate)
            arrival = current_time + travel
            wait = max(0.0, task.ready_time - arrival)
            start_service = arrival + wait
            finish_time = start_service + task.service_time
            slack = max(0.0, task.due_date - finish_time)
            lateness = max(0.0, finish_time - task.due_date)
            total_distance += travel
            total_slack += slack
            total_lateness += lateness
            current_x, current_y = task.x_coordinate, task.y_coordinate
            current_time = finish_time
        total_distance += _euclidean_xy(current_x, current_y, *self.depot)
        return total_distance, total_slack, total_lateness

    def _info_snapshot(self) -> Dict[str, float]:
        return {
            "total_distance": self.total_distance,
            "total_lateness": self.total_lateness,
        }


def wait_ratio(arrival: float, ready: float, scale: float) -> float:
    if scale <= 0:
        scale = 1.0
    return max(0.0, ready - arrival) / scale


def lateness_exceeds_window(finish_time: float, due_date: float, tolerance: float = 0.0) -> bool:
    return finish_time - due_date > tolerance


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: Deque[Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        next_candidates: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, next_candidates, done))

    def sample(self, batch_size: int):
        indices = random.sample(range(len(self.buffer)), batch_size)
        batch = [self.buffer[idx] for idx in indices]
        state, action, reward, next_state, next_candidates, done = zip(*batch)
        return (
            np.asarray(state, dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            np.asarray(reward, dtype=np.float32),
            np.asarray(next_state, dtype=np.float32),
            next_candidates,
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


if torch is not None:

    class RouteValueNetwork(nn.Module):  # type: ignore[misc]
        def __init__(self, input_dim: int, hidden_size: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            return self.layers(x).squeeze(-1)


    class DQNRoutePlanner:
        """Deep-Q-learning agent that proposes routes for a vehicle."""

        def __init__(self, env: VRPTWRoutingEnv, config: Optional[PlannerConfig] = None):
            self.env = env
            self.config = config or env.config
            input_dim = env.state_dim + env.action_dim
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.policy_net = RouteValueNetwork(input_dim, self.config.hidden_size).to(self.device)
            self.target_net = RouteValueNetwork(input_dim, self.config.hidden_size).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.config.learning_rate)
            self.replay_buffer = ReplayBuffer(self.config.replay_size)
            self.steps_done = 0
            self.epsilon = self.config.epsilon_start

        def select_action(
            self, state: np.ndarray, candidates: np.ndarray, exploration: bool = True
        ) -> Tuple[int, Optional[np.ndarray]]:
            if candidates.size == 0:
                return -1, None
            state_tensor = torch.from_numpy(state).float().to(self.device)
            candidates_tensor = torch.from_numpy(candidates).float().to(self.device)
            state_repeat = state_tensor.unsqueeze(0).repeat(candidates_tensor.size(0), 1)
            q_values = self.policy_net(torch.cat([state_repeat, candidates_tensor], dim=1)).detach()

            if self.config.enable_two_stage_negotiation:
                if not self._should_negotiate(q_values, exploration):
                    return -1, None
                index = self._boltzmann_select(q_values, exploration)
            else:
                if exploration and random.random() < self.epsilon:
                    index = random.randrange(len(candidates))
                else:
                    index = int(torch.argmax(q_values).item())
            if index < 0:
                return -1, None
            return index, candidates[index]

        def _should_negotiate(self, q_values: torch.Tensor, exploration: bool) -> bool:
            if q_values.numel() == 0:
                return False
            max_q = float(torch.max(q_values).item())
            if exploration and random.random() < self.config.negotiate_decision_epsilon:
                return random.random() < 0.5
            return max_q > self.config.negotiate_value_threshold

        def _boltzmann_select(self, q_values: torch.Tensor, exploration: bool) -> int:
            if not exploration or self.config.boltzmann_temperature <= 0 or Categorical is None:
                return int(torch.argmax(q_values).item())
            temperature = max(self.config.boltzmann_temperature, 1e-6)
            scaled = q_values / temperature
            probs = torch.softmax(scaled, dim=0)
            if torch.isnan(probs).any() or probs.sum().item() <= 0.0:
                return int(torch.argmax(q_values).item())
            return int(Categorical(probs=probs).sample().item())

        def train_episode(
            self,
            tasks: Sequence[Task],
            capacity: float,
            dep_x: float,
            dep_y: float,
        ) -> float:
            state, candidates = self.env.reset(tasks, capacity, dep_x, dep_y)
            done = False
            episode_reward = 0.0
            while not done and candidates.size:
                action_index, action_feat = self.select_action(state, candidates, exploration=True)
                next_state, next_candidates, reward, done, _ = self.env.step(action_index)
                if action_feat is not None:
                    self.replay_buffer.push(state, action_feat, reward, next_state, next_candidates, done)
                state = next_state
                candidates = next_candidates
                episode_reward += reward
                self.steps_done += 1
                if len(self.replay_buffer) >= self.config.warmup:
                    self._learn_step()
                if self.steps_done % self.config.target_sync == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())
            self._decay_epsilon()
            return episode_reward

        def _learn_step(self) -> None:
            if len(self.replay_buffer) < self.config.batch_size:
                return
            state_batch, action_batch, reward_batch, next_state_batch, next_candidates_batch, done_batch = (
                self.replay_buffer.sample(self.config.batch_size)
            )
            state_tensor = torch.from_numpy(state_batch).float().to(self.device)
            action_tensor = torch.from_numpy(action_batch).float().to(self.device)
            reward_tensor = torch.from_numpy(reward_batch).float().to(self.device)
            next_state_tensor = torch.from_numpy(next_state_batch).float().to(self.device)
            done_tensor = torch.from_numpy(done_batch).float().to(self.device)

            inputs = torch.cat([state_tensor, action_tensor], dim=1)
            current_q = self.policy_net(inputs)

            target_q_list: List[torch.Tensor] = []
            for i, candidates in enumerate(next_candidates_batch):
                if len(candidates) == 0 or done_tensor[i].item() > 0.5:
                    target_q_list.append(torch.zeros(1, device=self.device))
                    continue
                candidate_tensor = torch.from_numpy(np.asarray(candidates, dtype=np.float32)).float().to(self.device)
                state_rep = next_state_tensor[i].unsqueeze(0).repeat(candidate_tensor.size(0), 1)
                q_values = self.target_net(torch.cat([state_rep, candidate_tensor], dim=1))
                target_q_list.append(q_values.max().unsqueeze(0))
            if target_q_list:
                max_next_q = torch.cat(target_q_list)
            else:
                max_next_q = torch.zeros(len(state_batch), device=self.device)
            expected_q = reward_tensor + self.config.gamma * (1.0 - done_tensor) * max_next_q

            loss = nn.functional.mse_loss(current_q, expected_q.detach())
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
            self.optimizer.step()

        def _decay_epsilon(self) -> None:
            if self.epsilon > self.config.epsilon_min:
                self.epsilon *= self.config.epsilon_decay
                self.epsilon = max(self.epsilon, self.config.epsilon_min)

        def plan_route(
            self,
            tasks: Sequence[Task],
            capacity: float,
            dep_x: float,
            dep_y: float,
            greedy: bool = True,
        ) -> Tuple[List[Task], Dict[str, float]]:
            state, candidates = self.env.reset(tasks, capacity, dep_x, dep_y)
            done = False
            while not done and candidates.size:
                action_index, _ = self.select_action(state, candidates, exploration=not greedy)
                state, candidates, _, done, info = self.env.step(action_index)
            route = list(self.env.route)
            remaining_ids = {task.id for task in tasks} - {task.id for task in route}
            info = {
                "total_reward": self.env.total_reward,
                "total_distance": self.env.total_distance,
                "total_lateness": self.env.total_lateness,
                "unassigned_tasks": len(remaining_ids),
            }
            if remaining_ids:
                leftovers = [task for task in tasks if task.id in remaining_ids]
                route.extend(leftovers)
            return route, info

        def save(self, path: str) -> None:
            torch.save(
                {
                    "policy_state_dict": self.policy_net.state_dict(),
                    "target_state_dict": self.target_net.state_dict(),
                    "epsilon": self.epsilon,
                    "steps_done": self.steps_done,
                },
                path,
            )

        def load(self, path: str) -> None:
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
            self.target_net.load_state_dict(checkpoint["target_state_dict"])
            self.epsilon = checkpoint.get("epsilon", self.config.epsilon_min)
            self.steps_done = checkpoint.get("steps_done", 0)
            self.target_net.load_state_dict(self.policy_net.state_dict())


else:

    class DQNRoutePlanner:
        """Placeholder when PyTorch is unavailable."""

        def __init__(self, env: VRPTWRoutingEnv, config: Optional[PlannerConfig] = None):
            raise ImportError("PyTorch is required for DQNRoutePlanner. Install torch to enable RL routing.")


def build_default_planner(
    max_tasks: int,
    checkpoint_path: Optional[str] = None,
    load_if_exists: bool = True,
) -> Tuple[VRPTWRoutingEnv, DQNRoutePlanner]:
    overrides: Dict[str, Any] = {}
    try:  # Lazy import to keep module usable without the project config
        from config import RL_PLANNER as _RL_PLANNER
    except ImportError:
        _RL_PLANNER = None
    if isinstance(_RL_PLANNER, dict):
        overrides = dict(_RL_PLANNER)
        overrides.pop("max_tasks", None)
    planner_config = PlannerConfig(max_tasks=max_tasks, **overrides)
    env = VRPTWRoutingEnv(planner_config)
    planner = DQNRoutePlanner(env, planner_config)
    if checkpoint_path and load_if_exists and os.path.isfile(checkpoint_path):
        try:
            planner.load(checkpoint_path)
        except Exception:
            pass
    return env, planner
