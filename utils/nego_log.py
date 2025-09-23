import csv
import os
from contextlib import contextmanager
from typing import Iterable

LOG_FIELDS = [
    "episode",
    "round",
    "proposer",
    "responder",
    "offer_type",
    "bundle_A",
    "bundle_B",
    "bundle_A_ids",
    "bundle_B_ids",
    "delta_cost_self",
    "delta_cost_other_est",
    "delta_total",
    "delta_slack_self",
    "feasible_at_response",
    "decision",
    "reject_reason",
    "feasible_at_contract",
    "contract_applied",
    "safety_net_applied",
    "accept_prob",
    "sim_reason",
    "timestamp",
]


class _NullWriter:
    def writerow(self, row: dict | Iterable[str]):
        return

    def writerows(self, rows: Iterable[dict] | Iterable[Iterable[str]]):
        return


def ensure_log_dir(path: str = "logs") -> str:
    directory = path or "logs"
    try:
        os.makedirs(directory, exist_ok=True)
    except Exception:
        pass
    return directory


@contextmanager
def open_csv_logger(filename: str):
    if os.environ.get("DEBUG_NEGOTIATION") != "1":
        yield _NullWriter()
        return

    directory = os.path.dirname(filename) or "logs"
    ensure_log_dir(directory)

    try:
        file_exists = os.path.exists(filename)
        handle = open(filename, "a", newline="", encoding="utf-8")
    except Exception:
        yield _NullWriter()
        return

    try:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if not file_exists or handle.tell() == 0:
            writer.writeheader()
        yield writer
    finally:
        handle.close()
