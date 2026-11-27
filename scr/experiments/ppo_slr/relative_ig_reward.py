"""Pure, testable definitions for P3-C35 quality feedback."""

def clipped_relative_gain(j_ig: float, j_residual: float, clip: float = 1.0) -> float:
    denom = 1.0 + abs(float(j_ig))
    value = (float(j_ig) - float(j_residual)) / denom
    return max(-float(clip), min(float(clip), value))


def terminal_quality_reward(j_ig: float, j_policy: float, feasible: bool, explicit_done: bool, truncated: bool, clip: float = 1.0) -> float:
    if not feasible or not explicit_done or truncated:
        return 0.0
    return clipped_relative_gain(j_ig, j_policy, clip)

