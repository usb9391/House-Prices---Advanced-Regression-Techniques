from __future__ import annotations

from sklearn.linear_model import Ridge


def make_model(*, alpha: float = 10.0, random_state: int = 42) -> Ridge:
    # Ridge 本身不使用 random_state，但保留参数方便后续替换模型
    _ = random_state
    return Ridge(alpha=alpha)
