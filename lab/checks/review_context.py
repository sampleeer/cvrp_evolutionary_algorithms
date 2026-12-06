"""Retrospective audit; does not change the frozen experiment or its analysis.

Run from lab: python checks/review_context.py --mutation --output checks/context-review.txt
The stratified bound is a sensitivity analysis, not a preregistered replacement test.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(mutation=False):
    out = LAB / "results_v2"
    protocol = json.loads((out / "protocol.json").read_text())
    rows = read_csv(out / "runs.csv")
    comparisons = read_csv(out / "comparisons.csv")
    for name, digest in protocol["source_sha256"].items():
        assert hashlib.sha256((LAB / name).read_bytes()).hexdigest() == digest, name
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["instance"], row["algorithm"]].append(float(row["q_b"]))
        assert int(row["evaluations"]) == int(row["budget"]) == 100 * int(row["n"])
    assert len(rows) == 2000 and len({row["seed"] for row in rows}) == 2000
    assert len(grouped) == 100 and all(len(values) == 20 for values in grouped.values())
    medians = {key: statistics.median(values) for key, values in grouped.items()}
    raw = []
    for row, pair in zip(comparisons, protocol["comparisons"]):
        algorithm, baseline = pair
        assert (row["algorithm"], row["baseline"]) == tuple(pair)
        effects = [100 * (medians[case, baseline] - medians[case, algorithm])
                   / medians[case, baseline] for case in protocol["test"]]
        wins = sum(value > 0 for value in effects)
        losses = sum(value < 0 for value in effects)
        n = wins + losses
        p = Fraction(sum(math.comb(n, k) for k in range(wins, n + 1)), 2 ** n) if n else Fraction(1)
        assert (wins, losses, len(effects) - n) == tuple(int(row[key]) for key in ("wins", "losses", "ties"))
        assert statistics.median(effects) == float(row["median_percent_reduction"])
        assert float(p) == float(row["p_raw"])
        raw.append(p)
    assert len(raw) == len(comparisons) == len(protocol["comparisons"]) == 17
    previous = Fraction(0)
    for rank, index in enumerate(sorted(range(len(raw)), key=raw.__getitem__)):
        previous = max(previous, min(Fraction(1), (len(raw) - rank) * raw[index]))
        assert float(previous) == float(comparisons[index]["p_holm"])

    from CVRP import available_instances
    import random

    rng = random.Random(protocol["selection_seed"])
    pools = []
    selected = []
    for lo, hi in protocol["strata"]:
        pool = sorted(case for case in available_instances()
                      if case not in protocol["training"] + protocol["previous_test_excluded"]
                      and lo <= int(case.split("-")[1][1:]) - 1 <= hi)
        selected.extend(rng.sample(pool, 2))
        pools.append(len(pool))
    assert selected == protocol["test"]
    # For stratum h, let q_hj be the probability of a positive median difference
    # on fixed eligible instance j, and A_h = sum_j q_hj. Conditional on cases,
    # random streams are independent. Sampling two distinct cases gives
    # P(++ in h) = ((sum q)^2 - sum q^2)/(N_h*(N_h-1)) <= (A_h/N_h)^2.
    # Under a uniform-eligible-instance null, sum_h A_h <= N/2. AM-GM gives
    # P(all ten positive) <= ((N/(2*H))^H / prod_h N_h)^2.
    # Ties count as non-wins here; no conditioning on their absence is needed.
    h = len(pools)
    all_win_bound = (Fraction(sum(pools), 2 * h) ** h / math.prod(pools)) ** 2
    report = {
        "date": "2026-12-06",
        "scope": "Retrospective checks; frozen parameters, results and source hashes unchanged",
        "independent_arithmetic": {"medians": len(medians), "comparisons": len(raw),
                                   "exact_sign_p_and_holm": "PASS",
                                   "official_evaluations": sum(int(r["evaluations"]) for r in rows)},
        "stratified_sensitivity": {
            "status": "Retrospective robustness analysis, not the preregistered test",
            "eligible_stratum_sizes": pools,
            "null": "Uniformly chosen eligible instance has unconditional sample-median win probability <= 1/2",
            "assumptions": "Two cases sampled without replacement per stratum; independent run streams conditional on cases",
            "all_ten_wins_probability_upper_bound": float(all_win_bound),
            "bonferroni_17_upper_bound": float(min(Fraction(1), 17 * all_win_bound)),
            "applies_to": [[r["algorithm"], r["baseline"]] for r in comparisons if int(r["wins"]) == 10],
            "scope_limit": "Only 52 eligible cases, n=100..449; no inference to the whole 100-case library",
        },
        "adaptation_analysis": {
            "success_probability_upper_bound": "P(strict improvement | theta) <= 1-exp(-theta)",
            "unclipped_log_drift": "((5*p_success-1)/4)*log(alpha)",
            "theta_below_which_target_one_fifth_is_impossible": -math.log(0.8),
            "success_upper_bound_at_theta_0_1": 1 - math.exp(-0.1),
            "interpretation": "Structural weakness of this strict-success Poisson regulator; not a violation of the lab task",
        },
    }
    if mutation:
        from CVRP import load_instance
        import CVRP.solvers as solvers
        from experiments.revised import configured

        original = solvers._poisson_count
        diagnostics = []
        try:
            for case in protocol["test"]:
                counts = []

                def counted(theta, rng):
                    result = original(theta, rng)
                    counts.append(result)
                    return result

                solvers._poisson_count = counted
                solver = configured("AdaptiveMutationEA", protocol["parameters"]["AdaptiveMutationEA"])(
                    load_instance(case), seed=protocol["seeds"][case]["AdaptiveMutationEA"][0], backend="cpp")
                result = solver.solve()
                saved = next(r for r in rows if r["instance"] == case
                             and r["algorithm"] == "AdaptiveMutationEA" and int(r["repeat"]) == 0)
                assert result.best_cost == float(saved["q_b"])
                assert result.best_permutation == tuple(json.loads(saved["best_permutation"]))
                diagnostics.append({"instance": case, "repeat": 0, "mutations": len(counts),
                                    "zero_inversions": counts.count(0),
                                    "pre_mutation_theta_at_lower_bound": sum(t == 0.1 for t in solver.theta_history[:-1]),
                                    "saved_result_reproduced": True})
        finally:
            solvers._poisson_count = original
        report["adaptation_replays"] = diagnostics
        total = sum(r["mutations"] for r in diagnostics)
        report["adaptation_replay_totals"] = {
            "scope": "Repeat 0 on each of ten cases; not all 200 adaptive runs",
            "mutations": total,
            "zero_inversions": sum(r["zero_inversions"] for r in diagnostics),
            "theta_at_lower_bound": sum(r["pre_mutation_theta_at_lower_bound"] for r in diagnostics),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutation", action="store_true", help="Replay repeat 0 for all ten adaptive cases")
    parser.add_argument("--output", type=Path, help="Write the diagnostic as JSON text to this path")
    args = parser.parse_args()
    result = json.dumps(audit(args.mutation), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")
