"""Repeated runs and their statistical analysis (Experiments tab).

Runs are executed in separate processes (one GP run per job, no display), so
several runs can use several CPU cores at the same time. Every run gets its own
seed; run r of every configuration uses the same seed, so the configurations
see the same random starts.
"""

import io
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

import operators


def cpu_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# --------------------------------------------------------------------------
# One run (executed in a worker process)
# --------------------------------------------------------------------------

def run_one(job):
    """job = (settings without "problem", problem key, seed). Returns a plain dict."""
    settings, key, seed = job
    import gp          # imported in the worker process
    import problems
    settings = dict(settings)
    if key not in problems.REGISTRY and settings.get("problem_entry"):
        problems.register(settings["problem_entry"])   # a custom problem the worker does not know
    settings["problem"] = problems.get(key)
    settings["seed"] = seed
    started = time.time()
    run = gp.GPRun(settings, headless=True)
    run._run()
    snap = run.snapshot()
    kind = settings["problem"].kind
    # the best individual of the run is chosen on the validation set; its test value is the result
    last = lambda values: values[-1] if values else math.nan
    final_train, final_valid, final_test = last(snap.best_training), last(snap.best_validation), last(snap.best_test)
    if kind == "logic":
        success = final_train >= 100.0 - 1e-9
    elif kind == "ps":
        success = final_test >= 100.0 - 1e-9
    else:
        success = None
    return {
        "seed": seed, "kind": kind, "seconds": time.time() - started, "state": snap.state, "error": snap.error,
        "train": list(snap.best_training), "valid": list(snap.best_validation), "test": list(snap.best_test),
        "final_train": final_train, "final_valid": final_valid, "final_test": final_test, "success": success,
        "size": snap.best_size, "expression": snap.best_expression,
        "avg_train": list(snap.avg_training), "avg_valid": list(snap.avg_validation),
        "dynamics": list(snap.dynamics or []),
        "gen_best": [(rec["expression"], rec["size"], rec["depth"]) for rec in run._records],
    }


def job_settings(settings):
    """Settings that can be sent to a worker process (the problem goes by its key)."""
    return {k: v for k, v in settings.items() if k != "problem"}


# --------------------------------------------------------------------------
# Per-generation series of a run (plots and CSV export)
# --------------------------------------------------------------------------

QUANTILES = ("p10", "p25", "median", "p75", "p90")
SERIES_COLUMNS = (
    ["best_training", "best_validation", "best_test", "avg_training", "avg_validation", "gap_best"]
    + [f"fitness_{q}" for q in QUANTILES]
    + [f"size_{q}" for q in QUANTILES] + ["size_max"]
    + [f"depth_{q}" for q in QUANTILES] + ["depth_max"]
    + ["genotypic_diversity", "phenotypic_diversity", "selected_at_least_once", "most_selected_share"]
    + [f"{op}_{effect}" for op in ("crossover", "mutation") for effect in ("better", "equal", "worse")]
    + [f"param_{key}" for key in operators.SWITCHABLE + list(operators.CONTROLLABLE)]
)
CHOICE_COLUMNS = {f"param_{key}" for key in operators.SWITCHABLE}   # names (text), not numbers
CARRIED = ("best_training", "best_validation", "best_test", "gap_best")   # the best found so far stays when a run ends early


def _f(v):
    return math.nan if v is None else float(v)


def generalization_gap(train, test, kind):
    """Generalization gap per generation, positive where the individual is worse on unseen data:
    regression test error − training error, program synthesis % training cases solved − % test cases
    solved. Boolean problems have no separate test set (the full truth table): no gap (NaN)."""
    n = min(len(train), len(test))
    if kind == "logic" or not n:
        return [math.nan] * len(train)
    a = np.asarray(train[:n], dtype=float)
    b = np.asarray(test[:n], dtype=float)
    with np.errstate(invalid="ignore"):
        gap = (b - a) if kind == "sr" else (a - b)
    return [float(v) if np.isfinite(v) else math.nan for v in gap]


def _effect_share(counts, k):
    total = sum(counts) if counts else 0
    return 100.0 * counts[k] / total if total else math.nan


def run_series(r):
    """All per-generation values of one run as {column: list} (computed once per run)."""
    cached = r.get("_series")
    if cached is not None:
        return cached
    dyn = r.get("dynamics") or []
    s = {"best_training": [_f(v) for v in r["train"]], "best_validation": [_f(v) for v in r["valid"]],
         "best_test": [_f(v) for v in r.get("test", [])],
         "avg_training": [_f(v) for v in r.get("avg_train", [])],
         "avg_validation": [_f(v) for v in r.get("avg_valid", [])]}
    kind = r.get("kind", "sr")
    s["gap_best"] = generalization_gap(s["best_training"], s["best_test"], kind)
    for key in ("fitness", "size", "depth"):
        for i, q in enumerate(QUANTILES):
            s[f"{key}_{q}"] = [_f(d[key][i]) for d in dyn]
    for key in ("size", "depth"):
        s[f"{key}_max"] = [_f(d[key][5]) for d in dyn]
    s["genotypic_diversity"] = [_f(d["genotypic"]) for d in dyn]
    s["phenotypic_diversity"] = [_f(d["phenotypic"]) for d in dyn]
    s["selected_at_least_once"] = [_f(d["parents"]) for d in dyn]
    s["most_selected_share"] = [_f(d["top_parent"]) for d in dyn]
    for op, name in (("cx", "crossover"), ("mut", "mutation")):
        for k, effect in enumerate(("better", "equal", "worse")):
            s[f"{name}_{effect}"] = [_effect_share((d["variation"] or {}).get(op), k) for d in dyn]
    for column in SERIES_COLUMNS:   # parameter values in each generation (adaptive control)
        if column in CHOICE_COLUMNS:
            s[column] = [(d.get("params") or {}).get(column[6:]) or "" for d in dyn]
        elif column.startswith("param_"):
            s[column] = [_f((d.get("params") or {}).get(column[6:])) for d in dyn]
    names = set()
    for d in dyn:
        names.update(d["blocks"])
    for name in names:
        s[f"block_{name}"] = [100.0 * d["blocks"].get(name, 0.0) for d in dyn]
    r["_series"] = s
    return s


def block_names(groups):
    names = set()
    for g in groups:
        for r in g:
            names.update(c[6:] for c in run_series(r) if c.startswith("block_"))
    return sorted(names)


def generations_of(groups):
    return max((len(r["train"]) for g in groups for r in g), default=0)


def series_matrix(results, column, length):
    """Runs x generations; a run that ended early keeps its best value, other values are missing."""
    rows = []
    for r in results:
        s = run_series(r)
        values = s.get(column)
        if values is None:   # building block never used in this run
            values = [0.0] * len(s["fitness_median"]) if column.startswith("block_") else []
        values = list(values)[:length]
        if not values:
            continue
        pad = values[-1] if column in CARRIED else math.nan
        rows.append(values + [pad] * (length - len(values)))
    return np.array(rows, dtype=float) if rows else np.empty((0, length))


def success_column(kind):
    return "best_training" if kind == "logic" else "best_test"


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def primary_metric(kind):
    """(name, higher is better) of the value compared between configurations."""
    if kind == "sr":
        return "test error", False
    if kind == "ps":
        return "test cases solved (%)", True
    return "truth-table rows correct (%)", True


EXACT = 1e-10   # regression errors below this are exact solutions (floating-point noise)


def final_values(results, kind):
    key = "final_train" if kind == "logic" else "final_test"
    values = np.array([r[key] for r in results], dtype=float)
    if kind == "sr":
        values[np.abs(values) < EXACT] = 0.0   # so that exact solutions tie in the rank tests
    return values


Z95 = float(stats.norm.ppf(0.975))


def wilson(successes, n, z=Z95):
    """95 % Wilson score interval of a success rate."""
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def a12(x, y, higher_is_better):
    """Vargha-Delaney A12: probability that a run of x beats a run of y (ties count half)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not len(x) or not len(y):
        return math.nan
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    better = gt if higher_is_better else (len(x) * len(y) - gt - eq)
    return (better + 0.5 * eq) / (len(x) * len(y))


def a12_magnitude(a):
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def holm(pvalues):
    """Holm-Bonferroni adjusted p values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


@dataclass
class Analysis:
    metric: str
    higher_is_better: bool
    summary: list = field(default_factory=list)    # one dict per configuration
    pairs: list = field(default_factory=list)      # one dict per pair of configurations
    omnibus: dict = None                           # Kruskal-Wallis for three or more configurations


_BIG = np.finfo(float).max


def _quantiles(v, qs):
    """Percentiles that also work with infinite errors (diverged runs)."""
    if not len(v):
        return [math.nan] * len(qs)
    out = np.percentile(np.where(np.isinf(v), _BIG, v), qs)
    return [math.inf if q >= _BIG / 2 else float(q) for q in out]


def analyse(groups, labels, kind):
    """groups: list (per configuration) of run result dicts.

    Final values: test error of the run's best individual, which is chosen on the validation set (regression; an infinite error counts as the worst value,
    it is kept in the rank tests), % test cases solved (program synthesis) or % truth-table
    rows correct (logic). Pairwise Mann-Whitney U tests (two-sided) with Vargha-Delaney A12;
    for program synthesis and logic additionally Fisher's exact test on the success rates.
    All pairwise p values of the table form one family for the Holm correction, so a pair
    may count as significant if either of its tests is significant. Runs that failed with an
    error (no value) are left out of the rank tests and count as unsuccessful."""
    metric, higher = primary_metric(kind)
    values = [final_values(g, kind) for g in groups]
    usable = [v[~np.isnan(v)] for v in values]
    out = Analysis(metric, higher)
    for label, g, ok in zip(labels, groups, usable):
        q1, median, q3 = _quantiles(ok, [25, 50, 75])
        finite = ok[np.isfinite(ok)]
        row = {"label": label, "n": len(g), "median": median, "q1": q1, "q3": q3,
               "mean": (math.inf if len(finite) < len(ok) else float(ok.mean())) if len(ok) else math.nan,
               "sd": float(ok.std(ddof=1)) if len(ok) > 1 and len(finite) == len(ok) else math.nan,
               "seconds": float(np.mean([r["seconds"] for r in g])) if g else math.nan}
        if kind != "sr":
            n_success = sum(1 for r in g if r["success"])
            row["successes"] = n_success
            row["success_ci"] = wilson(n_success, len(g))
        out.summary.append(row)

    pairs = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            x, y = usable[i], usable[j]
            if len(x) < 2 or len(y) < 2:
                p = math.nan
            elif np.all(x == x[0]) and np.all(y == x[0]):
                p = 1.0   # all values equal: no difference (scipy would return nan)
            else:
                p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
            pair = {"a": labels[i], "b": labels[j], "p": p, "a12": a12(x, y, higher)}
            if kind != "sr":
                si, sj = out.summary[i]["successes"], out.summary[j]["successes"]
                ni, nj = len(groups[i]), len(groups[j])
                pair["fisher_p"] = float(stats.fisher_exact([[si, ni - si], [sj, nj - sj]]).pvalue) \
                    if ni and nj else math.nan
                pair["rate_a"], pair["rate_b"] = (si / ni if ni else math.nan), (sj / nj if nj else math.nan)
            pairs.append(pair)

    if pairs:
        raw = [pp["p"] for pp in pairs] + ([pp["fisher_p"] for pp in pairs] if kind != "sr" else [])
        adjusted = holm([v if math.isfinite(v) else 1.0 for v in raw])
        for k, pair in enumerate(pairs):
            pair["p_holm"] = float(adjusted[k])
            if kind != "sr":
                pair["fisher_p_holm"] = float(adjusted[len(pairs) + k])
            pair["significant"], pair["winner"], pair["verdict"] = _verdict(pair, kind)
    out.pairs = pairs

    if len(groups) >= 3 and all(len(v) >= 2 for v in usable):
        flat = np.concatenate(usable)
        if np.all(flat == flat[0]):
            out.omnibus = {"H": 0.0, "p": 1.0}
        else:
            h, p = stats.kruskal(*usable)
            out.omnibus = {"H": float(h), "p": float(p)}
    return out


ALPHA = 0.05


# --------------------------------------------------------------------------
# Ranks: Friedman test and critical difference (Demšar 2006)
# --------------------------------------------------------------------------

@dataclass
class Ranks:
    labels: list                  # configurations, in their original order
    mean_ranks: list              # mean rank per configuration (1 = best)
    blocks: int                   # number of blocks (paired runs or problems) the ranks come from
    block_name: str               # "runs" or "problems"
    cd: float = math.nan          # critical difference (Nemenyi, ALPHA)
    chi2: float = math.nan        # Friedman statistic (tie-corrected) ...
    p: float = math.nan           # ... and its p value


def friedman_ranks(matrix, labels, block_name, alpha=ALPHA):
    """Ranks of k configurations over N blocks (rows of `matrix`, lower is better; ties share the
    mean rank). Friedman test with tie correction and the critical difference of the Nemenyi test:
    two configurations differ significantly if their mean ranks differ by at least
    CD = q_α · sqrt(k (k + 1) / (6 N)) (Demšar 2006, JMLR 7)."""
    m = np.asarray(matrix, dtype=float)
    k = len(labels)
    m = m[~np.isnan(m).any(axis=1)] if m.size else np.empty((0, k))
    n = len(m)
    out = Ranks(list(labels), [math.nan] * k, n, block_name)
    if n == 0 or k < 2:
        return out
    ranks = np.vstack([stats.rankdata(row) for row in m])   # inf is ranked last, as the worst value
    out.mean_ranks = [float(v) for v in ranks.mean(axis=0)]
    q = float(stats.studentized_range.ppf(1 - alpha, k, np.inf)) / math.sqrt(2)
    out.cd = q * math.sqrt(k * (k + 1) / (6.0 * n))
    rank_sums = ranks.sum(axis=0)
    chi2 = 12.0 / (n * k * (k + 1)) * float(np.sum(rank_sums ** 2)) - 3.0 * n * (k + 1)
    ties = 0.0
    for row in m:
        _, counts = np.unique(row, return_counts=True)
        ties += float(np.sum(counts ** 3 - counts))
    denom = 1.0 - ties / (n * k * (k * k - 1))
    if denom <= 1e-12:      # every block is one big tie: no difference at all
        out.chi2, out.p = 0.0, 1.0
    else:
        out.chi2 = max(0.0, chi2 / denom)
        out.p = float(stats.chi2.sf(out.chi2, k - 1))
    return out


def rank_analysis(groups, labels, kind):
    """Ranks of the configurations on one problem. Run r of every configuration uses the same seed,
    so the runs with the same seed form a block; seeds without a usable value in every configuration
    are left out."""
    higher = primary_metric(kind)[1]
    by_seed = []
    for g in groups:
        values = final_values(g, kind)
        by_seed.append({r["seed"]: v for r, v in zip(g, values)})
    seeds = sorted(set.intersection(*(set(d) for d in by_seed))) if by_seed else []
    matrix = [[(-1 if higher else 1) * d[seed] for d in by_seed] for seed in seeds]
    return friedman_ranks(np.array(matrix, dtype=float).reshape(len(seeds), len(groups)), labels, "runs")


def rank_analysis_problems(sets, labels):
    """Ranks of the configurations over several problems (the classic use of the critical difference
    diagram): per problem the median final value of each configuration is ranked.
    sets: list of (problem name, kind, groups)."""
    matrix = []
    for _, kind, groups in sets:
        if len(groups) != len(labels) or not all(groups):
            continue
        higher = primary_metric(kind)[1]
        medians = []
        for g in groups:
            v = final_values(g, kind)
            v = v[~np.isnan(v)]
            medians.append(_quantiles(v, [50])[0] if len(v) else math.nan)
        matrix.append([(-1 if higher else 1) * v for v in medians])
    return friedman_ranks(np.array(matrix, dtype=float).reshape(len(matrix), len(labels)), labels, "problems")


def _verdict(pair, kind):
    """(significant, winner or None, text) of one pairwise comparison at ALPHA (Holm-adjusted)."""
    winners = []
    if pair["p_holm"] < ALPHA and pair["a12"] != 0.5:
        winners.append(pair["a"] if pair["a12"] > 0.5 else pair["b"])
    if kind != "sr" and pair["fisher_p_holm"] < ALPHA and pair["rate_a"] != pair["rate_b"]:
        winners.append(pair["a"] if pair["rate_a"] > pair["rate_b"] else pair["b"])
    if not winners:
        return False, None, "no significant difference"
    if len(set(winners)) > 1:
        return True, None, "tests disagree"
    return True, winners[0], f"{winners[0]} better"


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def _cell(v):
    if isinstance(v, (float, np.floating)):
        return "" if not math.isfinite(v) else f"{float(v):.10g}"
    return v


def to_csv_raw(sets, labels):
    """Everything recorded: one row per problem, configuration, run and generation.
    sets: list of (problem name, kind, groups)."""
    import csv
    blocks = sorted({b for _, _, groups in sets for b in block_names(groups)})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["problem", "configuration", "run", "seed", "generation"] + SERIES_COLUMNS
               + [f"block_{b}" for b in blocks]
               + ["best_size", "best_depth", "best_expression", "run_success", "run_seconds", "run_state",
                  "run_error"])
    for problem, _, groups in sets:
        for label, g in zip(labels, groups):
            for k, r in enumerate(g, 1):
                s = run_series(r)
                best = r.get("gen_best") or []
                success = "" if r["success"] is None else int(bool(r["success"]))
                for gi in range(len(r["train"])):
                    def at(column):
                        values = s.get(column)
                        if values is None and column.startswith("block_"):
                            return 0.0
                        return values[gi] if values is not None and gi < len(values) else math.nan
                    expr, size, depth = best[gi] if gi < len(best) else ("", "", "")
                    w.writerow([problem, label, k, r["seed"], gi + 1] + [_cell(at(c)) for c in SERIES_COLUMNS]
                               + [_cell(at(f"block_{b}")) for b in blocks]
                               + [size, depth, expr, success, f"{r['seconds']:.3f}", r["state"], r["error"]])
    return buf.getvalue().encode("utf-8")


def to_csv_aggregated(sets, labels):
    """Per problem, configuration, metric and generation: statistics over the runs (long format).
    sets: list of (problem name, kind, groups)."""
    import csv
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["problem", "configuration", "metric", "generation", "runs", "median", "q1", "q3", "mean", "sd",
                "min", "max", "ci_low", "ci_high"])
    for problem, kind, groups in sets:
        length = generations_of(groups)
        columns = SERIES_COLUMNS + [f"block_{b}" for b in block_names(groups)]
        for label, g in zip(labels, groups):
            for column in columns:
                if column in CHOICE_COLUMNS:   # share of the runs using each operator, per generation
                    for gi in range(length):
                        values = [run_series(r)[column][gi] for r in g if gi < len(run_series(r)[column])]
                        values = [v for v in values if v]
                        for value in sorted(set(values)):
                            w.writerow([problem, label, f"{column}={value}", gi + 1, len(values), "", "", "",
                                        _cell(100.0 * values.count(value) / len(values)), "", "", "", "", ""])
                    continue
                m = series_matrix(g, column, length)
                for gi in range(length):
                    v = m[:, gi] if len(m) else np.empty(0)
                    v = v[np.isfinite(v)]
                    if not len(v):
                        w.writerow([problem, label, column, gi + 1, 0] + [""] * 9)
                        continue
                    q1, med, q3 = np.percentile(v, [25, 50, 75])
                    w.writerow([problem, label, column, gi + 1, len(v), _cell(med), _cell(q1), _cell(q3),
                                _cell(v.mean()), _cell(v.std(ddof=1)) if len(v) > 1 else "", _cell(v.min()),
                                _cell(v.max()), "", ""])
            if kind != "sr" and g:
                # share of runs that have found a perfect program by this generation (95 % Wilson CI)
                m = series_matrix(g, success_column(kind), length)
                for gi in range(length):
                    col = m[:, gi]
                    n = int(np.isfinite(col).sum())
                    k = int(np.sum(col >= 100.0 - 1e-9))
                    lo, hi = wilson(k, n)
                    rate = k / n if n else math.nan
                    w.writerow([problem, label, "success_rate", gi + 1, n, "", "", "", _cell(100 * rate), "", "",
                                "", _cell(100 * lo), _cell(100 * hi)])
    return buf.getvalue().encode("utf-8")


# --------------------------------------------------------------------------
# Export as a Python script (runs the batch without the app, e.g. on a server)
# --------------------------------------------------------------------------

def _literal(code):
    """Python code as a readable string literal."""
    if "'''" not in code and not code.endswith("\\"):
        return "r'''" + code + "'''"
    return repr(code)


def python_script(configs, problem_keys, runs, seed, file_stem="experiment"):
    """A Python script that runs this experiment with gpexplore's API: same configurations,
    problems, runs and seeds, hence the same results as in the app. `configs` are the app's
    configurations (label, settings, problem, data: the data settings, config.DATA_SETTING_KEYS, blocks: the
    function set per problem where edited, ps_data: data sizes on program synthesis problems). Custom
    problems, operators and functions are embedded, so the script needs only the GPExplore code."""
    import datetime
    import json
    import config
    import gpexplore as gpx
    import problems

    origins = [c["problem"] for c in configs]
    keys = list(dict.fromkeys(list(problem_keys) + origins))

    def name_of(key):
        p = problems.get(key)
        title = problems.title(p)
        try:
            return title if gpx.find_problem(title) is p else key
        except KeyError:
            return key

    custom_problems = [problems.entry_of(problems.get(k)) for k in keys if problems.get(k).custom]
    used_operators, used_functions = {}, {}
    for c in configs:
        s = c["settings"]
        for kind, code in (s.get("custom_operators") or {}).items():
            used_operators[(kind, operators.check(kind, code))] = code
        for kind, library in (s.get("custom_library") or {}).items():
            for name, code in library.items():
                used_operators.setdefault((kind, name), code)
        for area, codes in (s.get("custom_functions") or {}).items():
            for code in codes:
                used_functions[(area, operators.check_function(area, code)[0])] = code

    allowed = set(gpx.parameters()) - {"seed"}
    lines = []
    for c in configs:
        s = c["settings"]
        values = dict(s, **c["data"])
        baseline = gpx.settings(c["problem"], data_seed=seed)
        # differences from the defaults (they also apply on other problems) and from what the
        # problem sets itself (e.g. a building block switched off)
        params = {k: values[k] for k in sorted(allowed) if k in values
                  and (values[k] != config.DEFAULTS.get(k) or values[k] != baseline.get(k))}
        args = [repr(c["label"]), f"problem={name_of(c['problem'])!r}"]
        if used_functions:
            names = [operators.check_function(area, code)[0]
                     for area, codes in (s.get("custom_functions") or {}).items() for code in codes]
            args.append(f"functions={names!r}")
        blocks = {name_of(k): flags for k, flags in (c.get("blocks") or {}).items() if k in keys and flags}
        if blocks:   # the function set edited for single problems
            args.append(f"blocks={blocks!r}")
        if c.get("ps_data"):   # data sizes on the program synthesis problems
            args.append(f"ps_data={dict(c['ps_data'])!r}")
        args += [f"{k}={v!r}" for k, v in params.items()]
        lines.append("    exp.add(" + (",\n            ".join(args)) + ")")

    out = [
        '"""' + f"GPExplore experiment, exported from the app on {datetime.datetime.now():%Y-%m-%d %H:%M} "
        f"({config.APP_NAME} {config.APP_VERSION}).",
        "",
        "Runs the same configurations, problems, runs and seeds as in the app, without the app (e.g. on a",
        "server), and gives the same results. Put it into the GPExplore folder, or set GPEXPLORE_DIR to",
        "that folder, then:",
        "",
        f"    python {file_stem}.py            # all CPU cores but one",
        f"    python {file_stem}.py 32         # 32 runs in parallel",
        "",
        f"Results: the summary on screen and in the folder {file_stem}_results next to this file",
        "(PDF report, all plots as ZIP, aggregated and raw CSV).",
        '"""',
        "",
        "import json",
        "import os",
        "import sys",
        "import time",
        "",
        "HERE = os.path.dirname(os.path.abspath(__file__))",
        'sys.path.insert(0, os.environ.get("GPEXPLORE_DIR", HERE))',
        "",
        "import gpexplore as gpx  # noqa: E402",
        "",
        "",
        "def duration(seconds):",
        "    seconds = int(round(seconds))",
        '    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"',
        "",
        "",
        "def show_progress(done, total, seconds):",
        '    """In a terminal a bar that updates in place; in a log file (e.g. with nohup) one line',
        '    about every 5 % of the runs."""',
        "    share = done / total",
        '    text = f"{done} / {total} runs ({share:.0%}) | {duration(seconds)} elapsed"',
        "    if done:",
        '        text += f" | about {duration(seconds / done * (total - done))} left"',
        "    if sys.stderr.isatty():",
        "        filled = int(30 * share)",
        '        full, empty = ("\\u2588", "\\u2591") if "utf" in (sys.stderr.encoding or "").lower() else ("#", "-")',
        "        bar = full * filled + empty * (30 - filled)",
        '        print(f"\\r{bar}  {text}", end="\\n" if done == total else "", file=sys.stderr, flush=True)',
        "    elif done == total or done % max(1, total // 20) == 0:",
        '        print(f"{time.strftime(\'%H:%M:%S\')}  {text}", file=sys.stderr, flush=True)',
        "",
        "",
    ]
    if custom_problems:
        out += ["# custom problems of this experiment (available only while the script runs)",
                f"PROBLEMS = json.loads({json.dumps(custom_problems)!r})", ""]
    if used_operators:
        out += ["# custom operators (kind, code)", "OPERATORS = ["]
        out += [f"    ({kind!r}, {_literal(code)})," for (kind, _), code in used_operators.items()]
        out += ["]", ""]
    if used_functions:
        out += ["# custom functions (area, code)", "FUNCTIONS = ["]
        out += [f"    ({area!r}, {_literal(code)})," for (area, _), code in used_functions.items()]
        out += ["]", ""]
    out += ['if __name__ == "__main__":   # needed: the runs happen in several processes']
    if custom_problems:
        out += ["    for entry in PROBLEMS:", "        gpx.use_problem(entry)"]
    if used_operators:
        out += ["    for kind, code in OPERATORS:", "        gpx.use_operator(kind, code)"]
    if used_functions:
        out += ["    for area, code in FUNCTIONS:", "        gpx.use_function(area, code)"]
    out += ["    workers = int(sys.argv[1]) if len(sys.argv) > 1 else None",
            f"    exp = gpx.Experiment({[name_of(k) for k in problem_keys]!r}, runs={int(runs)}, seed={int(seed)},"
            " workers=workers)"]
    out += lines
    out += ["    total = len(exp.problems) * len(exp.configs) * exp.runs",
            '    print(f"{total} runs: {len(exp.configs)} configuration(s) x {len(exp.problems)} problem(s) x "',
            '          f"{exp.runs} runs, {exp.workers} in parallel", file=sys.stderr, flush=True)',
            "    exp.run(progress=show_progress)",
            "    print(exp.summary())",
            f"    results = os.path.join(HERE, {file_stem + '_results'!r})",
            "    os.makedirs(results, exist_ok=True)",
            '    for what, write in (("PDF report", lambda: exp.to_pdf(os.path.join(results, "report.pdf"))),',
            '                        ("plots (ZIP)", lambda: exp.to_zip(os.path.join(results, "plots.zip"))),',
            '                        ("aggregated CSV", lambda: exp.to_csv(os.path.join(results, "aggregated.csv"))),',
            '                        ("raw CSV", lambda: exp.to_csv(os.path.join(results, "raw.csv"), raw=True))):',
            '        print(f"Writing {what} ...", file=sys.stderr, flush=True)',
            "        write()",
            '    print("Results in", results)', ""]
    return "\n".join(out)
