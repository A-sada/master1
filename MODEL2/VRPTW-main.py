import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from classes import *
import random
from datetime import datetime
from Negotiator import Nego1
import math
import pandas as pd
import copy
import time
from balletin_are_search import create_time_zones
from fun_for_test import route_check,check_arriva_list
from VRPTW_functions import *
from initialsolution import *
from rl_route_planner import build_default_planner
from utils.nego_log import open_csv_logger
from vrptw.feasibility import feasible_both_sides, format_feasibility_entry

ENABLE_RL_ROUTING = True
RL_TRAINING_EPISODES = 200
RL_MODEL_DIR = os.path.join("MODEL2", "trained_models")
RL_MODEL_PATH = os.path.join(RL_MODEL_DIR, "dqn_route_planner.pt")


def classify_contract_failure(agent, task):
    if task is None:
        return "unknown"
    try:
        if agent.current_weight + getattr(task, "weight", 0) > agent.max_weight:
            return "capacity"
        if hasattr(agent, "check_task") and callable(agent.check_task):
            if not agent.check_task(task):
                return "time_window"
    except Exception:
        return "unknown"
    return "insertion_fail"


def determine_contract_failure_reason(taskA, taskB, remove_a_ok, remove_b_ok, add_a_ok, add_b_ok, agentA, agentB):
    if not remove_a_ok:
        return "unknown"
    if taskB is not None and not remove_b_ok:
        return "unknown"
    if taskB is None:
        if not add_b_ok:
            return classify_contract_failure(agentB, taskA)
        return "unknown"
    if not add_a_ok:
        return classify_contract_failure(agentA, taskB)
    if not add_b_ok:
        return classify_contract_failure(agentB, taskA)
    return "unknown"
# from initial_ver2 import *
# from initial_ver2 import *
run_num = 0
tasks = []  # タスクを保存するためのリスト
vehicles = []
no_runs=[]
N=50

#時間に関する掲示板
b_board = pd.DataFrame({
    'id': pd.Series(dtype='int'),
    'slack_time': pd.Series(dtype='int'),
    'departure_time': pd.Series(dtype='int'),
    'return_time': pd.Series(dtype='int')
})
#滞在エリアに関する掲示板
# 初期データフレームの作成
stay_areas_bb = pd.DataFrame({
    'id': pd.Series(dtype='int'),
    'A': pd.Series(dtype='str'),
    'B': pd.Series(dtype='str'),
    'C': pd.Series(dtype='str'),
    'D': pd.Series(dtype='str'),
    'E': pd.Series(dtype='str'),
    'F': pd.Series(dtype='str'),
    'G': pd.Series(dtype='str')
})

# taskのリスト化
# ディレクトリの名前を指定
base_directory_name = "output_files"

# 現在の日時を取得して、文字列形式に変換
current_time_str = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

#if not os.path.exists(base_directory_name):
#    os.makedirs(base_directory_name)
# 実行日時を名前とするフォルダのパスを生成
directory_name = os.path.join(base_directory_name, current_time_str)


# ディレクトリが存在しない場合、作成（親ディレクトリも含めて）
os.makedirs(directory_name, exist_ok=True)
exchange_log_path = os.path.join(directory_name, "exchange_log.txt")
with open(exchange_log_path, 'w') as exchange_log_file:
    exchange_log_file.write("timestamp,step,vehicleA,vehicleB,action,taskA,taskB,vehicleA_weight,vehicleB_weight\n")
offer_log_path = os.path.join(directory_name, "negotiation_offers_log.txt")
with open(offer_log_path, 'w') as offer_log_file:
    offer_log_file.write("timestamp,step,negotiation_id,vehicle_id,role,proposal_round,taskA,taskB\n")
ll=[]
ll=read_task("r101.txt",tasks)
max_xy = ll[0]
max_time = ll[1]
#n = (int)(max_xy /25)
n =(int)(math.sqrt((len(tasks) / 10)))
n_zones = 7
zones = create_time_zones(max_time,n_zones)
#print(max_xy)
dep_x = tasks[0].x_coordinate
dep_y = tasks[0].y_coordinate
tasks.pop(0)
random.shuffle(tasks)
bulletin_board = Balletin(False,b_board,stay_areas_bb, max_xy,n,zones)
# タスクを車両に割り当て（時間制約を含む）
bulletin_board.dep_x = dep_x
bulletin_board.dep_y = dep_y
run_num = assign_tasks_to_vehicles_with_insert(tasks, vehicles,run_num,dep_x, dep_y)
for car in vehicles:
    car.set_balletin(bulletin_board)

route_planner = None
if ENABLE_RL_ROUTING and vehicles:
    try:
        max_route_tasks = max(len(vehicle.tasks) for vehicle in vehicles)
        if max_route_tasks > 1:
            os.makedirs(RL_MODEL_DIR, exist_ok=True)
            env, route_planner = build_default_planner(
                max_route_tasks,
                checkpoint_path=RL_MODEL_PATH,
            )
            training_population = [vehicle for vehicle in vehicles if len(vehicle.tasks) > 1]
            if training_population:
                for _ in range(RL_TRAINING_EPISODES):
                    random.shuffle(training_population)
                    for vehicle in training_population:
                        route_planner.train_episode(
                            list(vehicle.tasks),
                            vehicle.max_weight,
                            vehicle.dep_x,
                            vehicle.dep_y,
                        )
                route_planner.save(RL_MODEL_PATH)
            for vehicle in vehicles:
                vehicle.set_route_planner(route_planner)
    except ImportError as exc:
        print(f"RL route planner disabled: {exc}")
    except Exception as exc:
        print(f"Failed to initialise RL route planner: {exc}")


#車両とIDの紐付け＿辞書
cars_id = {}
for vehicle in vehicles:
    cars_id[vehicle.id] = vehicle

count =0
# 結果を表示（テスト用）
i=0
filename = os.path.join(directory_name, f"Step-0.txt") 
with open(filename, 'w') as f:
    for vehicle in vehicles:
        vehicle.bulletin_update(max_xy,max_time,zones,n)
        task_ids = [task.id for task in vehicle.tasks]
        # ファイル名を生成
        f.write(f"Vehicle {vehicle.id} has tasks {task_ids} with total weight {vehicle.current_weight}.\n")
    f.write(f"CVN {len(vehicles)} CRT {sum_travel_time(vehicles)}\n")
        # if len(task_ids) == 1:
        #     count += 1
# plot_vehicle_routes(vehicles)
#車両routeの適正比較
from collections import deque
log_CVN=[]
log_CRT=[]
log_CVN.append(len(vehicles))
log_CRT.append(sum_travel_time(vehicles))
log_nego=[0]
Go_flag = False
bulletin_board.max_steps = N
filename = os.path.join(directory_name, "1log_main.txt")
with open(filename, 'w') as f:
    # for i in range(len(log_nego)):
        # ファイル名を生成
    f.write(f"steps {0} CVN {log_CVN[0]} CRT {log_CRT[i]} n_neg {log_nego[0]}.\n")
MMM = int(N/2 + 1)
for negotiate_steps in range(MMM):
    start = time.time()
    for car in vehicles:
        car.first_step()
#        print(f"車両{car.id}のルート：{car.tasks}")
#        for task in car.tasks:
#            print(task.ready_time)
#            print(task.due_date)
    end = time.time()
    time_diff = end - start
    #print(f"first_step関数の実行時間: {time_diff} 秒")
    bulletin_board.n_steps += 1
#全車両から交渉の提案を受け付ける
    Offer_list = deque()
    offer_id=0
    start = time.time()

    for vehicle in vehicles:
        lst=vehicle.offer_on_negotiation(vehicles,offer_id,vehicles)
        Offer_list.append(lst)
        offer_id += len(lst)
    end = time.time()
    time_diff = end - start
    #print(f"offer_on_negotiation関数の実行時間: {time_diff} 秒")
    # 交渉リストを初期化
    negotiation_list = []
    negotiation_id = 0
    # Offer_list内の各リストをループで処理
    for lst in Offer_list:
        
        # 各リスト内のオファーをループで処理
        for offer in lst:
            
            # オファーに含まれる車両IDをキーとして、対応する車両オブジェクトを取得
            cars_A = cars_id[offer.vehicleA]
            cars_B = cars_id[offer.vehicleB]
            
            # 車両Bがオファーのタスクを受け入れられるかどうかをチェック
            if cars_B.check_offer(offer.task) == True:
                
                # 車両Bがオファーを受け入れることができる場合、オファーを交渉リストに追加
                negotiation_list.append(Nego(negotiation_id,cars_A,cars_B))
                
                # 車両Aにオファーの受け入れを通知
                cars_A.accept_offer(offer,negotiation_id)
                negotiation_id += 1
    # print(f"交渉リストの長さ：{len(negotiation_list)}")
    agreements=[]
    start = time.time()
    for neg in negotiation_list:
        neg.vehicleA.start_negotiation(neg.id)
        negA=neg.vehicleA.make_neg_agent(step=negotiate_steps + 1, negotiation_id=neg.id, offer_log_path=offer_log_path)
        negA.current_weight = neg.vehicleA.current_weight
        negB=neg.vehicleB.make_neg_agent(step=negotiate_steps + 1, negotiation_id=neg.id, offer_log_path=offer_log_path)
        negA.negotiation_partner_id = neg.vehicleB.id
        negB.negotiation_partner_id = neg.vehicleA.id
        negA.partner_negotiator = negB
        negB.partner_negotiator = negA
        negA.max_weight = neg.vehicleA.max_weight
        negB.max_weight = neg.vehicleB.max_weight
        negB.current_weight = neg.vehicleB.current_weight
        result=Nego1(neg.vehicleA,neg.vehicleB,negA,negB)
        ##print(result)
        # 交渉が成功した場合には合意内容をリストに追加
        if result.agreement != None:
            agreement = result.agreement
            taskA = agreement['taskA']if 'taskA' in agreement else None
            taskB = agreement['taskB']if 'taskB' in agreement else None
            agreement_obj = Agree(neg.vehicleA,neg.vehicleB,taskA,taskB)
            agreement_obj.negotiation_id = neg.id
            agreement_obj.negotiation_round = max(
                getattr(negA, "n_steps", 0),
                getattr(negB, "n_steps", 0),
            )
            agreements.append(agreement_obj)
        neg.vehicleA.end_negotiation()
    # print(f"合意リストの長さ：{len(agreements)}")
    end = time.time()
    time_diff = end - start
    #print(f"Nego1関数の実行時間: {time_diff} 秒")
    signed = []
    # 各車両ごとに関連する契約を格納するための辞書
    vehicle_agreements = {vehicle: [] for vehicle in vehicles}
    # 各契約をループし、関連する車両に契約を追加
    for agreement in agreements:
        if agreement.vehicleA in vehicle_agreements:
            vehicle_agreements[agreement.vehicleA].append(agreement)
        if agreement.vehicleB in vehicle_agreements:
            vehicle_agreements[agreement.vehicleB].append(agreement)
    

    
    contracts_signed = {}
    start = time.time()
    #署名の実施
    for vehicle in vehicle_agreements:
        contracts_signed[vehicle] = vehicle.sign_contracts(vehicle_agreements[vehicle])

    end = time.time()
    time_diff = end - start
    #print(f"sign_contracts関数の実行時間: {time_diff} 秒")
    for contract in agreements:
        if contract in contracts_signed.get(contract.vehicleA, [0]) or \
           contract in contracts_signed.get(contract.vehicleB, [0]):
            A_list= contracts_signed.get(contract.vehicleA, [0])
            B_list= contracts_signed.get(contract.vehicleB, [0])
            if contract in A_list:
                A_cost = A_list.index(contract)/len(A_list)
            else:
                A_cost = 0
            if contract in B_list:
                B_cost = B_list.index(contract)/len(B_list)
            else:
                B_cost = 0
            cost = A_cost + B_cost
            signed.append(cont(contract,cost))
    sorted_signed = sorted(signed, key=lambda x: x.cost)
    signed = []
    signed = [x.agre for x in sorted_signed]    
    count = 0
    #print(f"署名リストの長さ：{len(signed)}")
    start = time.time()
    for sig in signed:
        AgentA = sig.vehicleA
        AgentB = sig.vehicleB
        taskA = sig.taskA
        taskB = sig.taskB
        routeA =[]
        routeB =[]
        if AgentA.exchange_flag == 0 and AgentB.exchange_flag == 0:
            for task in AgentA.tasks:
                routeA.append(task)
            for task in AgentB.tasks:
                routeB.append(task)
            A_weiht = AgentA.current_weight
            B_weiht = AgentB.current_weight

            feasibility_ok, reason_a, reason_b = feasible_both_sides(
                routeA,
                routeB,
                remove_from_a=[taskA] if taskA else [],
                add_to_a=[taskB] if taskB else [],
                remove_from_b=[taskB] if taskB else [],
                add_to_b=[taskA] if taskA else [],
                capacity_a=AgentA.max_weight,
                capacity_b=AgentB.max_weight,
                current_load_a=AgentA.current_weight,
                current_load_b=AgentB.current_weight,
                depot_a=Task(0, AgentA.dep_x, AgentA.dep_y, 0, 0, 0, 0),
                depot_b=Task(0, AgentB.dep_x, AgentB.dep_y, 0, 0, 0, 0),
                travel_time_fn=euclidean_distance,
            )

            remove_a_ok = False
            remove_b_ok = False
            add_a_ok = False
            add_b_ok = False
            exchange_successful = False
            reject_reason = reason_a or reason_b

            if feasibility_ok:
                if taskB is None:
                    remove_a_ok = AgentA.pop(taskA)
                    if remove_a_ok:
                        add_b_ok = AgentB.add(taskA)
                    exchange_successful = remove_a_ok and add_b_ok
                else:
                    remove_a_ok = AgentA.pop(taskA)
                    if remove_a_ok:
                        remove_b_ok = AgentB.pop(taskB)
                    if remove_a_ok and remove_b_ok:
                        add_a_ok = AgentA.add(taskB)
                        if add_a_ok:
                            add_b_ok = AgentB.add(taskA)
                    exchange_successful = remove_a_ok and remove_b_ok and add_a_ok and add_b_ok

            if not exchange_successful:
                AgentA.tasks = []
                AgentB.tasks = []
                AgentA.tasks = routeA
                AgentB.tasks = routeB
                AgentA.current_weight = A_weiht
                AgentB.current_weight = B_weiht
                if reject_reason is None:
                    reject_reason = determine_contract_failure_reason(
                        taskA,
                        taskB,
                        remove_a_ok,
                        remove_b_ok,
                        add_a_ok,
                        add_b_ok,
                        AgentA,
                        AgentB,
                    )
            else:
                AgentA.exchange_flag = 1
                AgentB.exchange_flag = 1
                with open(exchange_log_path, 'a') as exchange_log_file:
                    action = "transfer" if taskB is None else "swap"
                    log_taskA = taskA.id if taskA else "None"
                    log_taskB = taskB.id if taskB else "None"
                    exchange_log_file.write(
                        f"{datetime.now().isoformat()},{negotiate_steps + 1},{AgentA.id},{AgentB.id},{action},{log_taskA},{log_taskB},{AgentA.current_weight},{AgentB.current_weight}\n"
                    )
                count += 1

            try:
                with open_csv_logger("logs/negotiation.csv") as writer:
                    writer.writerow(
                        {
                            "episode": negotiate_steps + 1,
                            "round": getattr(sig, "negotiation_round", None),
                            "proposer": AgentA.id,
                            "responder": AgentB.id,
                            "offer_type": "contract",
                            "bundle_A": taskA.id if taskA else None,
                            "bundle_B": taskB.id if taskB else None,
                            "delta_cost_self": None,
                            "delta_cost_other_est": None,
                            "delta_total": None,
                            "delta_slack_self": None,
                            "feasible_at_response": None,
                            "decision": "ACCEPT" if exchange_successful else "REJECT",
                            "reject_reason": reject_reason,
                            "feasible_at_contract": format_feasibility_entry(exchange_successful, reject_reason),
                            "contract_applied": exchange_successful,
                            "timestamp": datetime.now().isoformat(),
                            "negotiation_id": getattr(sig, "negotiation_id", None),
                        }
                    )
            except Exception:
                pass

    # end = time.time()
    # time_diff = end - start
    #print(f"交換の実行時間: {time_diff} 秒")


   # for cnt in signed:
   #     #print(cnt)
        
    #未稼働車両の削除
    zzz = 0
    for car in vehicles:
        
        if len(car.tasks)== 0:
            no_runs.append(car)
            vehicles.remove(car)
            if car in vehicles:
                print("error")
                            #vehicles.pop(car)
            #del vehicles[zzz]
            #zzz += 1
            # id = 5 の行のインデックスを見つける
            indices_to_drop = bulletin_board.time_board[bulletin_board.time_board.id == car.id].index
            # これらの行を削除する
            bulletin_board.time_board = bulletin_board.time_board.drop(indices_to_drop)
        
            # 'stay_areas_bb' DataFrame についても同様に行う
            indices_to_drop =bulletin_board.area_board[bulletin_board.area_board.id == car.id].index
            bulletin_board.area_board = bulletin_board.area_board.drop(indices_to_drop)
        else:
            car.bulletin_update(max_xy,max_time,zones,n)
        zzz += 1
        flag =0
        # for pac in car.arrival_time_list:
        #     if pac.late_start_time - pac.earliest_start_time <= 0:
        #         flag ==1
        # # if flag == 1:
        #     for task in car.arrival_time_list:
        #         if task.late_start_time < 0:
        #             print(task.late_start_time)
        #             print(car.tasks)
        #             print("car id {seld.id}")
        #             for task_pac in car.arrival_time_list:
        #                 print(task_pac.task.ready_time)
        #                 print(task_pac.task.due_date)
        #                 print(task_pac.task.service_time)
        #                 print(task_pac.task.x_coordinate)
        #                 print(task_pac.task.y_coordinate)
        #                 print("PPPPPP")
    

#掲示板の更新
   # for car in vehicles:
    #    car.bulletin_update(max_xy,max_time,zones,n)

    for car in vehicles:
        car.step()
    filename = os.path.join(directory_name, f"step-{negotiate_steps+1}.txt")
    with open(filename, 'w') as f:
        for vehicle in vehicles:
            task_ids = [task.id for task in vehicle.tasks]
            # ファイル名を生成
            f.write(f"Vehicle {vehicle.id} has tasks {task_ids} with total weight {vehicle.current_weight}.\n")
            if len(task_ids) == 1:
                count += 1
        f.write(f"CVN {len(vehicles)} CRT {sum_travel_time(vehicles)}\n")
    filename = os.path.join(directory_name, f"TimeBoard-{negotiate_steps}.txt")
    bulletin_board.time_board.to_csv(filename,sep='\t',index = False)
    filename = os.path.join(directory_name, f"AreaBoard-{negotiate_steps}.txt")
    bulletin_board.area_board.to_csv(filename,sep='\t',index = False)
    plot_vehicle_routes(vehicles,directory_name,negotiate_steps)
    log_CVN.append(len(vehicles))
    log_CRT.append(sum_travel_time(vehicles))
    log_nego.append(count)
    filename = os.path.join(directory_name, "1log_main.txt")
    with open(filename, 'a') as f:
        # for i in range(len(log_nego)):
            # ファイル名を生成
        f.write(f"steps {negotiate_steps+1} CVN {log_CVN[negotiate_steps+1]} CRT {log_CRT[negotiate_steps+1]} n_neg {log_nego[negotiate_steps+1]}.\n")
