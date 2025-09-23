from negmas import AspirationNegotiator, ResponseType,SAONegotiator
from negmas.negotiators import Controller
from negmas.outcomes import Outcome
from negmas.preferences.base_ufun import BaseUtilityFunction
from negmas.preferences.preferences import Preferences
from negmas.sao import SAOState
from negmas.sao.common import ResponseType
from negmas.situated import Agent
from VRPTW_functions import euclidean_distance, calculate_cost_saving, calculate_differ_slack
from classes import Task
from datetime import datetime
import copy
from utils.nego_log import open_csv_logger
from negotiation.offer import Offer
from negotiation.bundle_ops import simulate_swap
from vrptw.feasibility import feasible_both_sides, format_feasibility_entry
"""
class negotiator(SAONegotiator):
    def __init__(self, owner : Vehicle_Base  ,List : list,neg_flag):
        self.owner = owner
        self.offer_flag = 0 #自分がタスク交換を希望した側かを判断
        self.Negotiate_list = List # 交渉に投げるようのリスト，このリストの先頭からタスクを提案していく（自分が交渉時車両B側でのみつかう）
        self.neg_flag = neg_flag #自分が交渉においてどちらが和なのかを示す　ー＞
    
    def propose(self, state: SAOState) -> Outcome | None:
        return super().propose(state)
    
    def respond(self, state: SAOState, offer: Outcome, source: str) -> ResponseType:
        return super().respond(state, offer, source)
  """  
import random
from typing import Optional, Sequence

# VehicleNegotiatorクラスの定義（NegMASのSAONegotiatorの代わりに基本的なPythonクラスを使用）
class VehicleNegotiator(SAONegotiator):
    def __init__(self, vehicle_id, tasks, is_vehicle_a, task_a, preferences: Preferences | None = None, ufun: BaseUtilityFunction | None = None, name: str | None = None, parent: Controller | None = None, owner: Agent | None = None, id: str | None = None, type_name: str | None = None, can_propose: bool = True):
        self.vehicle_id = vehicle_id  # 車両ID
        self.tasks = tasks            # タスクのリスト（ルート）
        self.is_vehicle_a = is_vehicle_a  # 車両Aかどうかを示すフラグ
        self.task_a = task_a          # taskA（車両Aの場合のみ）
        self.initial_offer_received = None  # 初回に受け取った提案
        self.n_steps=0
        self.bulletin_board = None
        self.remove_list=[]
        self.arrival_time_list=[]
        self.flag = 0
        self.current_weight = 0
        self.max_weight = 100
        self.offer_log_path = None
        self.negotiation_step = None
        self.negotiation_id = None
        self.negotiation_partner_id = None
        super().__init__( preferences, ufun, name, parent, owner, id, type_name, can_propose)
        #self.add_capabilities(dict(propose_for_self=True))

    def propose(self, state: SAOState, dest: Optional[str] = None):
        self._sync_negotiation_step(state)
        self._log_negotiation_event(
            offer_type="propose_enter",
            decision=None,
            proposer=self.vehicle_id,
            responder=self.negotiation_partner_id,
            offer=None,
        )
        task_a = None
        offer = None
        if self.is_vehicle_a:
            # 車両Aの場合、taskAの提案のみ行う
            offer = {"taskA": self.task_a, "taskB": None}
        else:
            if self.n_steps == 1:
                # 車両Bの場合、初回に受け取った提案からtaskAを取得
                if not self.initial_offer_received:
                    self._log_negotiation_event(
                        offer_type="propose_return",
                        decision="NO_PROPOSAL",
                        proposer=self.vehicle_id,
                        responder=self.negotiation_partner_id,
                        offer=None,
                    )
                    return None
                task_a = self.initial_offer_received["taskA"]
                self.make_remove_list(task_a)
                self.flag = 1
            # 車両Bの場合、初回に受け取った提案からtaskAを取得
            if not self.initial_offer_received:
                self._log_negotiation_event(
                    offer_type="propose_return",
                    decision="NO_PROPOSAL",
                    proposer=self.vehicle_id,
                    responder=self.negotiation_partner_id,
                    offer=None,
                )
                return None
            task_a = self.initial_offer_received["taskA"]
            task_b = None
            if self.tasks:
                if self.remove_list:
                    task_b = self.remove_list.pop(0)
                    if task_b == "0":
                        task_b = None
            offer = {"taskA": task_a, "taskB": task_b}
        self._log_offer(offer)
        self._log_negotiation_event(
            offer_type="propose_return",
            decision="PROPOSE" if offer is not None else "NO_PROPOSAL",
            proposer=self.vehicle_id,
            responder=self.negotiation_partner_id,
            offer=offer,
        )
        return offer
    
    def respond(
        self,
        state: SAOState,
        offer: Outcome | None = None,
        source: str | None = None,
    ):
        self._sync_negotiation_step(state)
        offer_obj = self._ensure_offer(offer)
        self._log_negotiation_event(
            offer_type="respond_enter",
            decision=None,
            proposer=self.negotiation_partner_id,
            responder=self.vehicle_id,
            offer=offer_obj,
            sim_reason=None,
            accept_prob=None,
        )
        if offer_obj is None:
            return self._finalize_response(
                None,
                ResponseType.REJECT_OFFER,
                feasible=False,
                reject_reason="unknown",
                feasibility_reason="unknown",
                sim_reason="no_offer",
                accept_prob=None,
            )
        if not self.initial_offer_received:
            self.initial_offer_received = {"taskA": offer_obj.taskA, "taskB": offer_obj.taskB}

        partner = getattr(self, "partner_negotiator", None)
        if partner is None:
            return self._finalize_response(
                offer_obj,
                ResponseType.REJECT_OFFER,
                feasible=False,
                reject_reason="unknown",
                feasibility_reason="unknown",
                sim_reason="missing_partner",
                accept_prob=None,
            )

        depot_self = self._get_depot_task()
        depot_partner = partner._get_depot_task() if hasattr(partner, "_get_depot_task") else depot_self

        simulated_self, simulated_partner, sim_reason = simulate_swap(
            list(self.tasks),
            list(getattr(partner, "tasks", [])),
            offer_obj,
            euclidean_distance,
            depot_self,
            depot_partner,
        )

        if sim_reason != "ok" or simulated_self is None or simulated_partner is None:
            return self._finalize_response(
                offer_obj,
                ResponseType.REJECT_OFFER,
                feasible=False,
                reject_reason=sim_reason,
                feasibility_reason=sim_reason,
                sim_reason=sim_reason,
                accept_prob=None,
            )

        self_distance_before, self_slack_before = self._compute_route_metrics(list(self.tasks), depot_self)
        self_distance_after, self_slack_after = self._compute_route_metrics(simulated_self, depot_self)

        partner_tasks = list(getattr(partner, "tasks", []))
        partner_distance_before, partner_slack_before = self._compute_route_metrics(partner_tasks, depot_partner)
        partner_distance_after, partner_slack_after = self._compute_route_metrics(simulated_partner, depot_partner)

        delta_cost_self = self_distance_after - self_distance_before
        delta_slack_self = self_slack_after - self_slack_before
        delta_cost_other = partner_distance_after - partner_distance_before
        delta_total = delta_cost_self + delta_cost_other

        return self._attempt_accept(
            offer_obj,
            delta_cost=delta_cost_self,
            delta_slack=delta_slack_self,
            delta_cost_other=delta_cost_other,
            delta_total=delta_total,
            sim_reason="ok",
            accept_prob=None,
        )
    
    def make_remove_list(self,taskA):
        remove_list = []
        for task_pac in self.arrival_time_list:
            if task_pac.earliest_start_time > task_pac.task.due_date:
                remove_list.append(task_pac.task)
        pac_list = copy.deepcopy(self.arrival_time_list)
        #pac_listから要素を1つずつ削除して，コストの減少が大きい順に並べる
        #remove_listにあるタスクは前に来るようにする
        #pac_listからi番目のタスクを削除したときのコストの増減を計算する
        cost={}
        rt_list = []
        for pac in self.arrival_time_list:
            cost[pac.task] =calculate_cost_saving(self.arrival_time_list,pac.task,taskA,self.tasks,self.bulletin_board)
        cost["0"] = calculate_cost_saving(self.arrival_time_list,None,taskA,self.tasks,self.bulletin_board)
        sorted_cost = sorted(cost.items(), key=lambda x:x[1])
        for i in sorted_cost:
            if i[0] in remove_list:
                remove_list.remove(i[0])
                rt_list.append(i[0])
        for i in sorted_cost:
            if i[0] not in remove_list:
                rt_list.append(i[0])
        self.remove_list = rt_list

    def check_task(self,new_task):
        # 車両の開始位置から新しいタスクまでの距離を計算
        start_task = Task(0, 0, 0, 0, 0, 0, 0)  # 仮の開始位置
        travel_time_from_start = euclidean_distance(start_task, new_task)
        if travel_time_from_start <= new_task.due_date :
            if travel_time_from_start + new_task.service_time + euclidean_distance(new_task, self.tasks[0]) <= self.tasks[0].due_date: 
                return True

        # 各タスク間での新しいタスクの挿入を試みる
        for i in range(len(self.tasks) - 1):
            current_task = self.tasks[i]
            next_task = self.tasks[i + 1]

            # 現在のタスクの終了時間を計算
            current_task_end_time = current_task.ready_time + current_task.service_time

            # 新しいタスクへの移動に必要な時間を計算
            travel_time_to_new_task = euclidean_distance(current_task, new_task)

            # 新しいタスクのサービス終了時間を計算
            new_task_end_time = current_task_end_time + travel_time_to_new_task + new_task.service_time

            # 次のタスクへの移動に必要な時間を計算
            travel_time_to_next_task = euclidean_distance(new_task, next_task)

            # 次のタスクの開始時間を計算
            next_task_start_time = new_task_end_time + travel_time_to_next_task

            # 新しいタスクがdue_date前に終了し、次のタスクが時間内に開始できるかどうかを確認
            if current_task_end_time + travel_time_to_new_task <= new_task.due_date and next_task_start_time <= next_task.due_date:
                return True

        # すべてのタスクの後に新しいタスクを追加する場合の判定
        last_task = self.tasks[-1]
        last_task_end_time = last_task.ready_time + last_task.service_time
        travel_time_to_new_task = euclidean_distance(last_task, new_task)
        if last_task_end_time + travel_time_to_new_task <= new_task.due_date:
            return True
        return False
    


    @property
    def capabilities(self):
        # ここで _capabilities を返すロジックを実装します
        return self._capabilities

    @capabilities.setter
    def capabilities(self, value):
        # ここで _capabilities を設定するロジックを実装します
        self._capabilities = value

    def _sync_negotiation_step(self, state: SAOState | None) -> int:
        current_round: Optional[int] = None
        try:
            if state is not None:
                raw_step = getattr(state, "step", None)
                if raw_step is not None:
                    current_round = int(raw_step) + 1
        except Exception:
            current_round = None

        if current_round is None and self.bulletin_board is not None:
            board_step = getattr(self.bulletin_board, "n_steps", None)
            try:
                if board_step is not None:
                    board_value = int(board_step)
                    if board_value >= 1 and (self.n_steps <= 0 or board_value > self.n_steps):
                        current_round = board_value
            except Exception:
                current_round = None

        if current_round is None:
            next_step = self.n_steps + 1 if self.n_steps >= 0 else 1
            current_round = next_step

        self.n_steps = current_round

        if self.bulletin_board is not None:
            try:
                self.bulletin_board.n_steps = self.n_steps
            except Exception:
                pass

        return self.n_steps

    def _get_depot_task(self) -> Task:
        if self.bulletin_board is not None:
            return Task(0, self.bulletin_board.dep_x, self.bulletin_board.dep_y, 0, 0, 0, 0)
        return Task(0, 0, 0, 0, 0, 0, 0)

    def _lin_threshold(self, current_step: int, max_steps: int, hi: float, lo: float) -> float:
        if max_steps is None or max_steps <= 1:
            return lo
        current = max(1, min(max_steps, current_step))
        ratio = (current - 1) / (max_steps - 1)
        return hi + (lo - hi) * ratio

    def _estimate_self_cost_change(self, offer: dict[str, Task | None]) -> float:
        task_a = offer.get("taskA")
        task_b = offer.get("taskB")
        try:
            return calculate_cost_saving(self.arrival_time_list, task_a, task_b, self.tasks, self.bulletin_board)
        except Exception:
            return 0.0

    def _estimate_slack_change(self, offer: dict[str, Task | None]) -> float:
        task_a = offer.get("taskA")
        task_b = offer.get("taskB")
        try:
            return calculate_differ_slack(self.arrival_time_list, task_a, task_b, self.tasks, self.bulletin_board)
        except Exception:
            return 0.0

    def _estimate_partner_delta_cost(self, offer: dict[str, Task | None]) -> Optional[float]:
        partner = getattr(self, "partner_negotiator", None)
        if partner is None:
            return None

        board = getattr(partner, "bulletin_board", None) or self.bulletin_board
        if board is None:
            return None

        dep_x = getattr(board, "dep_x", 0)
        dep_y = getattr(board, "dep_y", 0)

        route = list(getattr(partner, "tasks", []))
        remove_tasks = [offer.get("taskB")] if offer.get("taskB") is not None else []
        add_tasks = [offer.get("taskA")] if offer.get("taskA") is not None else []

        return self._estimate_route_distance_change(route, remove_tasks, add_tasks, dep_x, dep_y)

    def _estimate_route_distance_change(
        self,
        route: list[Task],
        remove_tasks: list[Task],
        add_tasks: list[Task],
        dep_x: float,
        dep_y: float,
    ) -> float:
        original_route = list(route or [])
        distance_before = self._route_distance(original_route, dep_x, dep_y)

        modified_route = list(original_route)
        for task in remove_tasks:
            if task in modified_route:
                modified_route.remove(task)

        for task in add_tasks:
            index, _ = self._best_insertion_point(modified_route, task, dep_x, dep_y)
            modified_route.insert(index, task)

        distance_after = self._route_distance(modified_route, dep_x, dep_y)
        return distance_after - distance_before

    def _route_distance(self, route: list[Task], dep_x: float, dep_y: float) -> float:
        if not route:
            return 0.0
        depot = Task(0, dep_x, dep_y, 0, 0, 0, 0)
        total = 0.0
        prev = depot
        for task in route:
            total += euclidean_distance(prev, task)
            prev = task
        total += euclidean_distance(prev, depot)
        return total

    def _best_insertion_point(self, route: list[Task], task: Task, dep_x: float, dep_y: float) -> tuple[int, float]:
        if task is None:
            return len(route), 0.0
        depot = Task(0, dep_x, dep_y, 0, 0, 0, 0)
        best_delta = None
        best_index = len(route)
        for idx in range(len(route) + 1):
            prev = route[idx - 1] if idx > 0 else depot
            next_task = route[idx] if idx < len(route) else depot
            delta = (
                euclidean_distance(prev, task)
                + euclidean_distance(task, next_task)
                - euclidean_distance(prev, next_task)
            )
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_index = idx
        return best_index, best_delta if best_delta is not None else 0.0

    def _check_offer_feasibility(self, offer: Offer) -> tuple[bool, Optional[str], Optional[str]]:
        partner = getattr(self, "partner_negotiator", None)
        if partner is None:
            return True, None, None

        task_a = offer.taskA
        task_b = offer.taskB

        remove_from_self = [task for task in offer.bundle_A if task is not None]
        add_to_self = [task for task in offer.bundle_B if task is not None]

        remove_from_partner = [task for task in offer.bundle_B if task is not None]
        add_to_partner = [task for task in offer.bundle_A if task is not None]

        depot_self = self._get_depot_task()
        if hasattr(partner, "_get_depot_task"):
            depot_partner = partner._get_depot_task()
        else:
            depot_partner = depot_self

        ok, reason_self, reason_partner = feasible_both_sides(
            list(self.tasks),
            list(getattr(partner, "tasks", [])),
            remove_from_a=remove_from_self,
            add_to_a=add_to_self,
            remove_from_b=remove_from_partner,
            add_to_b=add_to_partner,
            capacity_a=self.max_weight,
            capacity_b=getattr(partner, "max_weight", None),
            current_load_a=self.current_weight,
            current_load_b=getattr(partner, "current_weight", None),
            depot_a=depot_self,
            depot_b=depot_partner,
            travel_time_fn=euclidean_distance,
        )
        return ok, reason_self, reason_partner

    def _attempt_accept(
        self,
        offer: Offer,
        *,
        delta_cost=None,
        delta_slack=None,
        delta_cost_other=None,
        delta_total=None,
        sim_reason=None,
        accept_prob=None,
    ):
        ok, reason_self, reason_partner = self._check_offer_feasibility(offer)

        current_step = self.n_steps if isinstance(self.n_steps, (int, float)) and self.n_steps else 1
        board_max = getattr(self.bulletin_board, "max_steps", None) if self.bulletin_board else None
        if board_max is None or board_max <= 0:
            board_max = max(current_step, 1)
        tau_self = self._lin_threshold(current_step, board_max, 0.5, 2.0)
        tau_total = self._lin_threshold(current_step, board_max, -0.5, 0.0)
        slack_threshold = self._lin_threshold(current_step, board_max, 0.0, 5.0)

        self_delta = delta_cost if delta_cost is not None else self._estimate_self_cost_change({"taskA": offer.taskA, "taskB": offer.taskB})
        slack_delta = delta_slack if delta_slack is not None else self._estimate_slack_change({"taskA": offer.taskA, "taskB": offer.taskB})
        other_delta = delta_cost_other if delta_cost_other is not None else self._estimate_partner_delta_cost({"taskA": offer.taskA, "taskB": offer.taskB})
        total_delta = delta_total if delta_total is not None else (None if other_delta is None else self_delta + other_delta)

        if not ok:
            rejection_reason = reason_self or reason_partner or "infeasible"
            return self._finalize_response(
                offer,
                ResponseType.REJECT_OFFER,
                delta_cost=self_delta,
                delta_slack=slack_delta,
                delta_cost_other=other_delta,
                delta_total=total_delta,
                feasible=False,
                reject_reason=rejection_reason,
                feasibility_reason=rejection_reason,
                sim_reason=sim_reason,
                accept_prob=accept_prob,
            )

        accepts_self = self_delta <= tau_self
        accepts_total = total_delta is None or total_delta <= tau_total
        accepts_slack = slack_delta >= -slack_threshold

        if accepts_self and accepts_total and accepts_slack:
            return self._finalize_response(
                offer,
                ResponseType.ACCEPT_OFFER,
                delta_cost=self_delta,
                delta_slack=slack_delta,
                delta_cost_other=other_delta,
                delta_total=total_delta,
                feasible=True,
                sim_reason=sim_reason,
                accept_prob=accept_prob,
            )

        return self._finalize_response(
            offer,
            ResponseType.REJECT_OFFER,
            delta_cost=self_delta,
            delta_slack=slack_delta,
            delta_cost_other=other_delta,
            delta_total=total_delta,
            feasible=True,
            reject_reason="threshold",
            sim_reason=sim_reason,
            accept_prob=accept_prob,
        )

    def _format_feasibility_state(self, feasible_flag, reason):
        return format_feasibility_entry(feasible_flag, reason)

    def _ensure_offer(self, offer) -> Optional[Offer]:
        if offer is None:
            return None
        if isinstance(offer, Offer):
            return offer
        if isinstance(offer, dict):
            task_a = offer.get("taskA")
            task_b = offer.get("taskB")
            bundle_a = (task_a,) if task_a is not None else tuple()
            bundle_b = (task_b,) if task_b is not None else tuple()
            meta = {k: v for k, v in offer.items() if k not in ("taskA", "taskB")}
            return Offer(bundle_a, bundle_b, meta=meta)
        raise TypeError(f"Unsupported offer type: {type(offer)}")

    def _bundle_to_label(self, bundle) -> Optional[str]:
        if bundle is None:
            return None
        ids = [self._task_to_label(task) for task in bundle]
        return f"[{','.join(ids)}]" if ids else "[]"

    def _compute_route_metrics(self, tasks: Sequence[Task], depot: Task) -> tuple[float, float]:
        distance = 0.0
        slack = 0.0
        prev = depot
        current_time = 0.0
        for task in tasks:
            travel = euclidean_distance(prev, task)
            distance += travel
            arrival = current_time + travel
            ready = getattr(task, "ready_time", 0.0)
            due = getattr(task, "due_date", float("inf"))
            start = max(arrival, ready)
            slack += max(0.0, due - start)
            current_time = start + getattr(task, "service_time", 0.0)
            prev = task
        distance += euclidean_distance(prev, depot)
        return distance, slack

    def _task_to_label(self, task):
        if isinstance(task, Task):
            return task.id
        if hasattr(task, "id"):
            return getattr(task, "id")
        if task is None:
            return None
        return str(task)

    def _log_negotiation_event(
        self,
        *,
        offer_type: str,
        decision: str | None,
        proposer: str | None,
        responder: str | None,
        offer: dict | None,
        delta_cost_self=None,
        delta_cost_other_est=None,
        delta_total=None,
        delta_slack_self=None,
        feasible_at_response=None,
        reject_reason=None,
        feasible_at_contract=None,
        contract_applied=None,
        sim_reason=None,
        accept_prob=None,
    ) -> None:
        try:
            offer_obj = None
            if isinstance(offer, Offer):
                offer_obj = offer
            elif isinstance(offer, dict):
                offer_obj = self._ensure_offer(offer)
            bundle = offer_obj if offer_obj else {}
            if accept_prob is None and isinstance(bundle, Offer):
                accept_prob = bundle.meta.get("accept_prob")
            with open_csv_logger("logs/negotiation.csv") as writer:
                writer.writerow(
                    {
                        "episode": getattr(self, "negotiation_step", None),
                        "round": self.n_steps,
                        "proposer": proposer,
                        "responder": responder,
                        "offer_type": offer_type,
                        "bundle_A": self._bundle_to_label(bundle.bundle_A) if isinstance(bundle, Offer) else None,
                        "bundle_B": self._bundle_to_label(bundle.bundle_B) if isinstance(bundle, Offer) else None,
                        "delta_cost_self": delta_cost_self,
                        "delta_cost_other_est": delta_cost_other_est,
                        "delta_total": delta_total,
                        "delta_slack_self": delta_slack_self,
                        "feasible_at_response": feasible_at_response,
                        "decision": decision,
                        "reject_reason": reject_reason,
                        "feasible_at_contract": feasible_at_contract,
                        "contract_applied": contract_applied,
                        "safety_net_applied": 0,
                        "sim_reason": sim_reason,
                        "accept_prob": accept_prob,
                        "timestamp": datetime.now().isoformat(),
                        "negotiation_id": getattr(self, "negotiation_id", None),
                    }
                )
        except Exception:
            pass

    def _finalize_response(
        self,
        offer,
        response: ResponseType,
        *,
        delta_cost=None,
        feasible=None,
        reject_reason=None,
        delta_slack=None,
        delta_cost_other=None,
        delta_total=None,
        feasibility_reason=None,
        sim_reason=None,
        accept_prob=None,
    ):
        decision_label = None
        feasible_flag = feasible
        reject_reason_label = reject_reason
        if response == ResponseType.ACCEPT_OFFER:
            decision_label = "ACCEPT"
            if feasible_flag is None:
                feasible_flag = True
            reject_reason_label = None
        elif response == ResponseType.REJECT_OFFER:
            decision_label = "REJECT"
            if feasible_flag is None:
                feasible_flag = False
            if reject_reason_label is None:
                reject_reason_label = "unknown"
        else:
            decision_label = response.name
        reason_for_feasible = feasibility_reason
        if reason_for_feasible is None and not feasible_flag:
            reason_for_feasible = reject_reason_label
        self._log_negotiation_event(
            offer_type="respond_return",
            decision=decision_label,
            proposer=self.negotiation_partner_id,
            responder=self.vehicle_id,
            offer=offer,
            delta_cost_self=delta_cost,
            delta_cost_other_est=delta_cost_other,
            delta_total=delta_total,
            delta_slack_self=delta_slack,
            feasible_at_response=self._format_feasibility_state(feasible_flag, reason_for_feasible),
            reject_reason=reject_reason_label,
            sim_reason=sim_reason,
            accept_prob=accept_prob,
        )
        return response

    def _log_offer(self, offer):
        if not self.offer_log_path or offer is None:
            return
        task_a = offer.get("taskA")
        task_b = offer.get("taskB")
        if isinstance(task_a, Task):
            task_a_id = task_a.id
        else:
            task_a_id = "None" if task_a is None else str(task_a)
        if isinstance(task_b, Task):
            task_b_id = task_b.id
        else:
            task_b_id = "None" if task_b is None else str(task_b)
        role = "vehicleA" if self.is_vehicle_a else "vehicleB"
        timestamp = datetime.now().isoformat()
        proposal_round = self.n_steps
        with open(self.offer_log_path, 'a') as log_file:
            log_file.write(
                f"{timestamp},{self.negotiation_step},{self.negotiation_id},{self.vehicle_id},{role},{proposal_round},{task_a_id},{task_b_id}\n"
            )
