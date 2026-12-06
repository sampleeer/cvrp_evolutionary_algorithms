"""Accelerate the supplied routes() method without changing its API or ties.

Only the evaluator uses this data. QD receives a restricted descriptor adapter.
The supplied fitness, ProblemInstance source and both baselines are unchanged.
"""
from .problem import ProblemInstance


class FastRoutesInstance(ProblemInstance):
    def __post_init__(self):
        super().__post_init__()
        from ._split_trace import SplitTrace
        object.__setattr__(self, "_trace", SplitTrace(
            self.depot_dist, self.dist, self.node_q, self.capacity))

    def _optimal_split(self, p):
        return self._trace.split(p)


def accelerate_routes(instance):
    return FastRoutesInstance(instance.name, instance.capacity, instance.node_q,
                              instance.dist, instance.depot_dist)
