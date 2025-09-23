from dataclasses import dataclass, field
from typing import Tuple, Any, Dict, Optional

TaskId = Any

@dataclass(frozen=True)
class Offer:
    # A→B に動かすタスク集合（Aが手放す）
    bundle_A: Tuple[TaskId, ...]
    # B→A に動かすタスク集合（Bが手放す）
    bundle_B: Tuple[TaskId, ...]
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def taskA(self) -> Optional[TaskId]:
        return self.bundle_A[0] if len(self.bundle_A) == 1 else None

    @property
    def taskB(self) -> Optional[TaskId]:
        return self.bundle_B[0] if len(self.bundle_B) == 1 else None

    @property
    def is_singleton_swap(self) -> bool:
        return len(self.bundle_A) <= 1 and len(self.bundle_B) <= 1
