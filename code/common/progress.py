from __future__ import annotations

import time


class SimpleProgress:
    def __init__(self, total: int, label: str, enabled: bool = True) -> None:
        self.total = max(1, int(total))
        self.label = label
        self.enabled = enabled
        self.current = 0
        self.started_at = time.time()

    def update(self, step: int = 1, detail: str = "") -> None:
        self.current = min(self.total, self.current + step)
        if not self.enabled:
            return
        elapsed = max(1e-6, time.time() - self.started_at)
        rate = self.current / elapsed
        remaining = max(0, self.total - self.current)
        eta = remaining / rate if rate > 0 else 0.0
        suffix = f" | {detail}" if detail else ""
        print(
            f"[{self.label}] {self.current}/{self.total} elapsed={elapsed:.1f}s eta={eta:.1f}s rate={rate:.2f}/s{suffix}"
        )

    def close(self, detail: str = "done") -> None:
        if self.enabled:
            self.update(step=0, detail=detail)
