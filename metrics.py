"""Summary metrics over the accuracy matrix (owner: Quân).

AccMatrix: T x T list of floats in [0,1]; acc[t][j] = accuracy on task j after training task t.
"""
from common import AccMatrix


def avg_acc(acc: AccMatrix) -> float:
    """Average final accuracy.

    Input:  acc T x T AccMatrix.
    Output: float in [0,1].

    Real spec: mean(acc[-1]) (accuracy on every task after training the last one).

    STUB: returns 0.0.
    """
    # TODO(Quân): real implementation
    return 0.0


def forgetting(acc: AccMatrix) -> list[float]:
    """Per-task forgetting.

    Input:  acc T x T AccMatrix.
    Output: list[float] of length T-1 (the last task cannot be forgotten).

    Real spec: forgetting[j] = max(acc[t][j] for t in range(j, T)) - acc[T-1][j], for j = 0..T-2.

    STUB: returns [0.0]*(T-1).
    """
    # TODO(Quân): real implementation
    return [0.0] * (len(acc) - 1)
