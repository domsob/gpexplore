"""Genetic programming engine for symbolic regression (DEAP based).

A run lives in its own background thread and can be paused, resumed,
advanced generation by generation and stopped. The UI never touches the
DEAP objects directly: it polls `GPRun.snapshot()` which returns a plain,
consistent copy of the run's history.
"""

import itertools
import math
import operator
import random
import re
import sys
from collections import Counter
import threading
import time
from types import SimpleNamespace
from dataclasses import dataclass, field
from functools import partial
from math import sqrt

import numpy as np
from deap import algorithms, base, creator, gp, tools

import config
import deep
import fast
import operators
import problems
import synthesis
from synthesis import Bool, Int, Num, Str, Vec


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------

def protectedDiv(left, right):
    if right != 0:
        return left / right
    return 1.0


def analyticQuotient(left, right):
    return left / sqrt(1 + right * right)


def iflte(a, b, c, d):
    """IFLTE (Koza 1992): c if a <= b, otherwise d. All four arguments are evaluated (as for every
    primitive), so a tree can model piecewise functions, e.g. iflte(x, 0, mul(x, x), sub(1, x))."""
    return c if a <= b else d


# Symbolic regression primitives on floats: (config flag, callable, arity, name).
PRIMITIVES = [
    ("add_func", operator.add, 2, "add"),
    ("sub_func", operator.sub, 2, "sub"),
    ("mul_func", operator.mul, 2, "mul"),
    ("protectedDiv_func", protectedDiv, 2, "protectedDiv"),
    ("analyticQuotient_func", analyticQuotient, 2, "analyticQuotient"),
    ("neg_func", operator.neg, 1, "neg"),
    ("cos_func", math.cos, 1, "cos"),
    ("sin_func", math.sin, 1, "sin"),
    ("iflte_func", iflte, 4, "iflte"),
]
for _flag, _fn, _arity, _name in PRIMITIVES:
    synthesis.register_numeric(_name, _fn)

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)


# Trees up to this height are compiled by DEAP (a Python expression run through eval); Python's
# parser cannot nest much deeper. Deeper trees are evaluated by a loop over their nodes.
EVAL_DEPTH = 80
MAX_DEPTH = 1000   # largest max. tree depth GPExplore accepts
# The interpreters of program synthesis and logic call one function per tree level, and deep
# trees exceed Python's default limit of 1000 nested calls.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10 * MAX_DEPTH))


def compile_individual(expr, pset):
    """A function f(*inputs) of a symbolic regression tree: compiled by DEAP as before for the
    usual depths, a loop over the nodes for deeper trees (the same functions, the same values)."""
    if expr.height <= EVAL_DEPTH:
        return gp.compile(expr, pset)
    index = {name: i for i, name in enumerate(pset.arguments)}
    steps = []   # prefix order backwards: the arguments of a function come before it
    for node in reversed(expr):
        if node.arity:
            steps.append((pset.context[node.name], node.arity))
        elif isinstance(node.value, str) and node.value in index:
            steps.append((None, index[node.value]))      # an input
        elif isinstance(node.value, str):
            steps.append((False, pset.context[node.value]))   # a named constant
        else:
            steps.append((False, node.value))

    def run(*inputs):
        stack = []
        for fn, x in steps:
            if fn is None:
                stack.append(inputs[x])
            elif fn is False:
                stack.append(x)
            else:   # x arguments on top of the stack, the first one topmost
                args = stack[-x:][::-1]
                del stack[-x:]
                stack.append(fn(*args))
        return stack[0]
    return run


def _eager(block):
    """Plain function for gp.compile (symbolic regression has no loops)."""
    if block.kind == "strict":
        return block.fn
    if block.kind == "if":
        default = synthesis.DEFAULTS[block.ret]
        return lambda c, a: a if c else default
    if block.kind == "if_else":
        return lambda c, a, b: a if c else b
    return None


def problem_signature(problem):
    """(argument names, argument types, return type) of the evolved program."""
    if problem.kind != "sr":   # program synthesis and Boolean logic
        return problem.arg_names, problem.arg_types, problem.ret
    names = problem.arg_names if getattr(problem, "dataset", False) else problems.VARIABLES[:problem.inputs]
    return names, (Num,) * problem.inputs, Num


def get_pset(settings):
    """Strongly typed primitive set for symbolic regression and program synthesis.

    Building blocks whose argument or return types cannot occur in the problem are
    left out (e.g. vector loops for a problem without vectors), and every type in
    use gets terminals, so trees can always be completed."""
    problem = settings["problem"]
    names, arg_types, ret = problem_signature(problem)
    pset = gp.PrimitiveSetTyped("MAIN", list(arg_types), ret)
    stamp = time.time_ns()   # DEAP needs unique names for ephemeral constants

    blocks = synthesis.enabled_blocks(settings, problem.kind) + operators.function_blocks(settings, problem.kind)
    available = set(arg_types) | {ret}
    if problem.kind == "ps":
        available.add(Int)                       # integer constants are always there
        if problem.str_constants:
            available.add(Str)
    if any(Bool in b.args or b.ret is Bool for b in blocks):
        available.add(Bool)                      # true / false constants
    chosen = [b for b in blocks if b.ret in available and all(t in available for t in b.args)]
    if problem.kind == "sr":
        chosen = [b for b in chosen if _eager(b) is not None]

    if Num in available:
        for flag, fn, arity, name in PRIMITIVES:
            if settings[flag]:
                pset.addPrimitive(fn, [Num] * arity, Num, name=name)
        for name, arity, fn in operators.numeric_functions(settings):   # custom functions
            pset.addPrimitive(fn, [Num] * arity, Num, name=name)
            synthesis.register_numeric(name, fn)
        if settings["int101_erc"]:
            lo, hi = sorted((int(settings.get("erc_lo", -1)), int(settings.get("erc_hi", 1))))
            pset.addEphemeralConstant(f"erc_{stamp}", partial(random.randint, lo, hi), Num)
    for b in chosen:
        pset.addPrimitive(_eager(b) or (lambda *a: None), list(b.args), b.ret, name=b.name)
    if Int in available and problem.kind == "ps":
        lo, hi = problem.erc_range
        pset.addEphemeralConstant(f"erc_int_{stamp}", partial(random.randint, lo, hi), Int)
        for c in problem.int_constants:
            pset.addTerminal(c, Int)
    if Num in available and problem.kind == "ps":
        for c in getattr(problem, "float_constants", ()):
            pset.addTerminal(c, Num)
    if Bool in available and problem.kind != "logic":   # Boolean problems use only their inputs
        pset.addTerminal(True, Bool)
        pset.addTerminal(False, Bool)
    if Str in available:
        for c in ("",) + tuple(problem.str_constants):
            pset.addTerminal(c, Str)
    if synthesis.uses_loops(chosen):
        pset.addTerminal(synthesis.ELEM, Int, name=synthesis.ELEM)
    pset.renameArguments(**{f"ARG{i}": n for i, n in enumerate(names)})
    return pset


SWITCH_FLAGS = ([flag for flag, *_ in PRIMITIVES] + ["int101_erc"] + synthesis.GROUP_FLAGS
                + synthesis.GATE_FLAGS)


def applicable_flags(settings):
    """Switches of the function tab that can have an effect on the selected problem
    (whether they are on or not): builds the primitive set with every switch on."""
    trial = dict(settings)
    for flag in SWITCH_FLAGS:
        trial[flag] = True
    pset = get_pset(trial)
    names = {p.name for prims in pset.primitives.values() for p in prims}
    result = {flag for flag, _, _, name in PRIMITIVES if name in names}
    if Num in pset.terminals:
        result.add("int101_erc")
    for flag, _, _, blocks in synthesis.GROUPS:
        if any(b.name in names for b in blocks):
            result.add(flag)
    for flag, gate in synthesis.LOGIC_GATES:
        if gate.name in names:
            result.add(flag)
    return result


def _generate(pset, min_, max_, condition, type_=None):
    """gp.generate, but falls back to a terminal when a type has no primitives
    (and to a primitive when it has no terminals) instead of raising."""
    if type_ is None:
        type_ = pset.ret
    expr = []
    height = random.randint(min_, max_)
    stack = [(0, type_)]
    while stack:
        depth, t = stack.pop()
        prims, terms = pset.primitives.get(t, []), pset.terminals.get(t, [])
        if terms and (condition(height, depth) or not prims):
            term = random.choice(terms)
            if type(term) is gp.MetaEphemeral:
                term = term()
            expr.append(term)
        else:
            prim = random.choice(prims)
            expr.append(prim)
            for arg in reversed(prim.args):
                stack.append((depth + 1, arg))
    return expr


def gen_full(pset, min_, max_, type_=None):
    return _generate(pset, min_, max_, lambda height, depth: depth == height, type_)


def gen_grow(pset, min_, max_, type_=None):
    def condition(height, depth):
        return depth == height or (depth >= min_ and random.random() < pset.terminalRatio)
    return _generate(pset, min_, max_, condition, type_)


def gen_half_and_half(pset, min_, max_, type_=None):
    return random.choice((gen_grow, gen_full))(pset, min_, max_, type_)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

# (key, label) of all selection methods, in UI order.
CROSSOVERS = ["One-point", "Leaf-biased"]
MUTATIONS = ["Uniform (subtree)", "Node replacement", "Shrink", "Ephemeral constants", "Mixed"]
BLOAT_CONTROLS = ["Depth limit", "Depth + size limit", "Lexicographic parsimony"]
FITNESS_FUNCTIONS = ["MSE", "MAE", "RMSE", "MSE + linear scaling"]
# program synthesis: how a program's outputs are measured (per case; the fitness is the mean over the cases,
# lower is better): "Solved cases" counts the unsolved cases (the default), the others how far off it is
PS_FITNESS_FUNCTIONS = ["Solved cases", "Mean error", "Mean squared error"]
PS_FITNESS_DEFAULT = "Solved cases"


def ps_case_errors(errors, metric):
    """Per-case errors of a program synthesis run under `metric` (PS_FITNESS_FUNCTIONS), from the
    PSB1-style errors (synthesis.case_error): 0 / 1 (solved or not), as they are, or squared. A solved
    case has error 0 under every metric."""
    if metric == "Solved cases":
        return (errors != 0).astype(float)
    if metric == "Mean squared error":
        return np.minimum(errors * errors, 1e30)
    return errors
FITNESS_TITLES = {"MSE": "Mean squared error", "MAE": "Mean absolute error", "RMSE": "Root mean squared error",
                  "MSE + linear scaling": "Mean squared error (linearly scaled)"}

# Order: the standard method, the lexicase family (plain and ε, then with random
# and informed down-sampling, then ROIDS), finally the baselines. "ROIDS" is the method of the
# paper (ROIDS down-sample + tournament); the ROIDS down-sampling alone works with any other
# method through the down-sampling setting (downsampling="ROIDS").
SELECTION_METHODS = [
    ("Tournament", "Tournament"),
    ("Double tournament", "Double tournament (Luke & Panait)"),
    ("Roulette", "Roulette wheel (fitness-proportionate)"),
    ("Stochastic universal sampling", "Stochastic universal sampling (Baker)"),
    ("Lexicase", "Lexicase (Spector)"),
    ("Batch Tournament", "Batch tournament (de Melo et al.)"),
    ("Batch Lexicase", "Batch (ε-)lexicase (Aenugu & Spector)"),
    ("Epsilon-Lexicase", "ε-Lexicase (La Cava et al.)"),
    ("Fixed Epsilon-Lexicase", "ε-Lexicase with fixed ε"),
    ("DS Lexicase", "Down-sampled lexicase (Hernandez et al.)"),
    ("DS Epsilon-Lexicase", "Down-sampled ε-Lexicase (Geiger et al.)"),
    ("IDS Lexicase", "Informed down-sampled lexicase (Boldi et al.)"),
    ("IDS Epsilon-Lexicase", "Informed down-sampled ε-Lexicase (Geiger et al.)"),
    ("ROIDS", "ROIDS (Geiger et al.)"),
    ("Random", "Random"),
    ("Best", "Best"),
    ("Worst", "Worst"),
]
EPSILON_METHODS = {"Epsilon-Lexicase", "DS Epsilon-Lexicase", "IDS Epsilon-Lexicase", "Fixed Epsilon-Lexicase"}
LEXICASE_METHODS = EPSILON_METHODS | {"Lexicase", "DS Lexicase", "IDS Lexicase"}
DOWNSAMPLED_METHODS = {"DS Epsilon-Lexicase", "IDS Epsilon-Lexicase", "DS Lexicase", "IDS Lexicase", "ROIDS"}
INFORMED_METHODS = {"IDS Epsilon-Lexicase", "IDS Lexicase", "ROIDS"}


def epsilon_lexicase(errors, k, cases, rng, epsilon=True, fixed=None, use_numba=False):
    """ε-lexicase selection (La Cava et al. 2016) on the given training cases.

    errors: (individuals x cases) matrix of squared errors.
    For every selection event the cases are shuffled; on each case all
    candidates with e_t <= e*_t + ε_t survive, where e*_t is the best error
    among the remaining candidates and ε_t = median(|e_t - median(e_t)|),
    the median absolute deviation over the remaining candidates
    (as in Geiger et al. 2024, Eq. 3). With `fixed`, ε is that constant on every case
    (DEAP's selEpsilonLexicase).
    """
    errors = errors[:, cases]
    n, m = errors.shape
    chosen = np.empty(k, dtype=int)
    everyone = np.arange(n)
    if use_numba and fast.AVAILABLE:   # the same selection, the case loop compiled
        errors = np.ascontiguousarray(errors, dtype=np.float64)
        mode = 0 if not epsilon else 2 if fixed is not None else 1
        for i in range(k):
            candidates = fast.lexicase_survivors(errors, everyone, rng.permutation(m), mode,
                                                 float(fixed) if fixed is not None else 0.0)
            chosen[i] = candidates[rng.integers(len(candidates))]
        return chosen
    for i in range(k):
        candidates = everyone
        for case in rng.permutation(m):
            column = errors[candidates, case]
            if epsilon:
                eps = fixed if fixed is not None else np.median(np.abs(column - np.median(column)))
                candidates = candidates[column <= column.min() + eps]
            else:  # standard lexicase (Spector 2012): only the elite on this case survive
                candidates = candidates[column == column.min()]
            if len(candidates) == 1:
                break
        chosen[i] = candidates[rng.integers(len(candidates))]
    return chosen


def farthest_first_traversal(distances, size, rng):
    """Down-sample construction of informed down-sampling (Boldi et al. 2024, Alg. 1).

    Starts with a random case and repeatedly adds the case whose minimum
    distance to the cases already chosen is largest (ties broken randomly).
    Once only zero distances are left, the remaining cases are random.
    """
    n = distances.shape[0]
    size = min(size, n)
    first = int(rng.integers(n))
    chosen = [first]
    min_dist = distances[first].astype(float)
    min_dist[first] = -np.inf
    while len(chosen) < size:
        best = np.flatnonzero(min_dist == min_dist.max())
        nxt = int(best[rng.integers(len(best))])
        chosen.append(nxt)
        min_dist = np.minimum(min_dist, distances[nxt])
        min_dist[chosen] = -np.inf
    return np.array(sorted(chosen))


def case_distances(errors):
    """Euclidean distance between training cases, based on the errors of
    the sampled parents on each case (Geiger et al. 2024 use Euclidean instead
    of Hamming distance for the continuous errors of symbolic regression)."""
    cols = np.minimum(errors, 1e12).T          # cases x sampled parents
    sq = np.sum(cols ** 2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * cols @ cols.T
    return np.sqrt(np.maximum(d2, 0.0))


def solve_distances(errors):
    """Hamming distance between the solve vectors of the cases (error == 0 counts
    as solved), as in informed down-sampled lexicase (Boldi et al. 2024)."""
    solved = (errors == 0).T.astype(float)        # cases x sampled parents
    return solved @ (1 - solved).T + (1 - solved) @ solved.T


def adjusted_fitness(population):
    """Koza's adjusted fitness 1 / (1 + error): positive, larger is better (0 for inf or nan).
    Fitness-proportionate selection needs it, since GPExplore minimizes the error."""
    error = np.array([ind.fitness.values[0] for ind in population], dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = 1.0 / (1.0 + np.maximum(error, 0.0))
    return np.where(np.isfinite(adjusted), adjusted, 0.0)


def roulette(weights, k, rng):
    """Roulette wheel (DEAP selRoulette): k independent spins, each individual's chance
    proportional to its weight."""
    total = weights.sum()
    if total <= 0:
        return rng.integers(len(weights), size=k)
    return rng.choice(len(weights), size=k, p=weights / total)


def stochastic_universal_sampling(weights, k, rng):
    """Stochastic universal sampling (Baker 1987; DEAP selStochasticUniversalSampling): one spin
    with k equally spaced pointers, so the number of copies is close to its expectation."""
    total = weights.sum()
    if total <= 0:
        return rng.integers(len(weights), size=k)
    order = np.argsort(-weights, kind="stable")        # as in DEAP: best first
    edges = np.cumsum(weights[order])
    distance = total / k
    points = rng.uniform(0, distance) + distance * np.arange(k)
    return order[np.minimum(np.searchsorted(edges, points, side="left"), len(order) - 1)]


def tournament_on_cases(errors, k, cases, tourn_size, rng):
    """Tournament selection on the MSE over the given cases (used by ROIDS)."""
    fitness = errors[:, cases].mean(axis=1)
    contestants = rng.integers(len(fitness), size=(k, tourn_size))
    return contestants[np.arange(k), np.argmin(fitness[contestants], axis=1)]


class CaseView:
    """An individual as a selection method sees it on a down-sample: its fitness and errors on the
    down-sampled cases only, its size unchanged."""

    def __init__(self, individual, cases, fitness):
        self.individual = individual
        self.errors = np.asarray(individual.errors)[cases]
        self.fitness = creator.FitnessMin()
        self.fitness.values = (fitness if math.isfinite(fitness) else math.inf,)

    def __len__(self):
        return len(self.individual)


class Selector:
    """Selects parents; keeps the state informed down-sampling needs."""

    def __init__(self, settings):
        self.method = settings["selection_method"]
        self.tourn_size = settings["tourn_size"]
        self.parsimony_size = settings.get("parsimony_size", config.DEFAULTS["parsimony_size"])
        self.fitness_first = settings.get("double_tournament_order", "Fitness first") == "Fitness first"
        self.lexicase_epsilon = settings.get("lexicase_epsilon", config.DEFAULTS["lexicase_epsilon"])
        # for methods without their own: "None" | "Random" | "Informed" | "ROIDS"
        self.downsampling = settings.get("downsampling", "None")
        self.use_numba = bool(settings.get("numba_acceleration", False))
        # fitness of an individual on some training cases (set by the run to match the fitness function)
        self.case_fitness = lambda ind, cases: float(np.mean(ind.errors[cases]))
        self.ds_rate = settings["ds_rate"]
        self.parent_rate = settings["parent_sampling_rate"]
        self.interval = settings["distance_interval"]
        self.outlier_rate = settings["outlier_rate"]
        self.case_batch_size = int(settings.get("case_batch_size", config.DEFAULTS["case_batch_size"]))
        self.batch_order = settings.get("batch_order", config.DEFAULTS["batch_order"])
        self.kind = settings["problem"].kind if settings.get("problem") is not None else "sr"
        self.parsimony = settings.get("bloat_control") == "Lexicographic parsimony"
        seed = settings.get("seed") or None
        self.rng = np.random.default_rng(seed)
        self.last_selected = []
        self.distances = None         # case distances of informed down-sampling / ROIDS ...
        self.distance_kind = None     # ... and which of them they are (they differ in metric and cases)
        self.distance_age = 0         # selections since the distances were computed
        self.kept = None              # ROIDS: case indices that are not excluded as outliers ...
        self.excluded = None          # ... and those excluded (kept between the recomputations)
        self.outliers = None          # the excluded cases of the current generation (ROIDS only, for the plot)
        self.last_downsample = None
        self.selections = 0
        self.settings = settings
        self._customs = {}            # name -> (name, function) of custom selections used so far
        self.py_rng = random.Random(random.getrandbits(64))   # for custom selection (seeded through `random`)

    def __call__(self, population, k):
        chosen = self._select(population, k)
        self.last_selected = chosen
        return chosen

    def _tournament(self, population, k):
        """Tournament; with lexicographic parsimony pressure (Luke & Panait 2002)
        ties in fitness are won by the smaller tree."""
        if not self.parsimony:
            return tools.selTournament(population, k, tournsize=self.tourn_size)
        picks = self.rng.integers(len(population), size=(k, self.tourn_size))
        return [min((population[i] for i in row), key=lambda ind: (ind.fitness.values[0], len(ind)))
                for row in picks]

    def _custom_selection(self, name):
        """(name, function) if `name` is a custom selection (also one switched to during the run)."""
        if name in operators.BUILTIN["selection"]:
            return None
        if name not in self._customs:
            self._customs[name] = operators.resolve(self.settings, "selection", name)
        return self._customs[name]

    def _custom(self, population, k, custom):
        name, fn = custom
        fitness = [float(ind.fitness.values[0]) for ind in population]
        errors = [[float(e) for e in ind.errors] for ind in population]
        sizes = [len(ind) for ind in population]
        chosen = operators.call("selection", name, fn, fitness, errors, sizes, k, self.py_rng)
        try:
            chosen = [int(i) for i in chosen]
        except (TypeError, ValueError):
            operators.fail("selection", name, "must return a list of indices.")
        if len(chosen) != k or any(not 0 <= i < len(population) for i in chosen):
            operators.fail("selection", name, f"must return {k} indices between 0 and {len(population) - 1} "
                                              f"(got {len(chosen)}).")
        return [population[i] for i in chosen]

    def _stale(self, kind):
        """Whether the case distances must be computed (again): every `interval` selections, and
        whenever an adaptive control switched to a method that needs other distances."""
        return self.distances is None or self.distance_kind != kind or self.distance_age >= self.interval

    def _distances_done(self, kind, distances):
        self.distances, self.distance_kind, self.distance_age = distances, kind, 0

    def _batches(self, errors, shuffle):
        """The training cases in batches of case_batch_size: shuffled, or sorted by difficulty (mean error of
        the population, hardest first, as in de Melo et al. 2019)."""
        n_cases = errors.shape[1]
        size = max(1, min(int(self.case_batch_size), n_cases))
        order = (self.rng.permutation(n_cases) if shuffle else
                 np.argsort(-errors.mean(axis=0), kind="stable"))
        return [order[i:i + size] for i in range(0, n_cases, size)]

    def _batch_tournament(self, population, k):
        """Batch tournament selection (de Melo, Vargas & Banzhaf 2019): each tournament compares its
        individuals on one batch of cases (mean error on it), batch after batch; when all batches are used,
        new ones are made. Shuffled cases: BTSS; sorted by difficulty: BTS."""
        errors = np.array([ind.errors for ind in population], dtype=float)
        shuffle = self.batch_order != "By difficulty"
        chosen, batches, b = [], [], 0
        for _ in range(k):
            if b >= len(batches):
                batches, b = self._batches(errors, shuffle), 0
            fit = errors[:, batches[b]].mean(axis=1)
            b += 1
            row = self.rng.integers(len(population), size=self.tourn_size)
            key = (lambda i: (fit[i], len(population[i]))) if self.parsimony else (lambda i: fit[i])
            chosen.append(min(row, key=key))
        return [population[i] for i in chosen]

    def _batch_lexicase(self, population, k):
        """Batch lexicase (Aenugu & Spector 2019; for regression batch-ε-lexicase, Geiger et al. 2024):
        the cases are shuffled into batches each generation, the mean error on each batch is a 'case' of
        (ε-)lexicase selection (ε for symbolic regression)."""
        errors = np.array([ind.errors for ind in population], dtype=float)
        batches = self._batches(errors, True)
        batch_errors = np.stack([errors[:, bt].mean(axis=1) for bt in batches], axis=1)
        self.selections += 1
        chosen = epsilon_lexicase(batch_errors, k, np.arange(len(batches)), self.rng, epsilon=self.kind == "sr",
                                  use_numba=self.use_numba)
        return [population[i] for i in chosen]

    def _select(self, population, k):
        # the method may change between generations (adaptive control): no stale down-sample, and
        # outliers only in generations selected with ROIDS (method or down-sampling)
        self.last_downsample = self.outliers = None
        if self.method == "ROIDS":
            return self._roids(population, k)
        if self.method in DOWNSAMPLED_METHODS:   # (informed) down-sampled (ε-)lexicase
            errors = np.array([ind.errors for ind in population])
            epsilon = self.method in EPSILON_METHODS
            cases = self._downsample(errors, "Random" if self.method.startswith("DS") else "Informed",
                                     "euclidean" if epsilon else "solve")
            self.last_downsample = cases
            self.selections += 1
            return [population[i] for i in epsilon_lexicase(errors, k, cases, self.rng, epsilon=epsilon,
                                                            use_numba=self.use_numba)]
        custom = self._custom_selection(self.method)
        if self.downsampling == "None" or self.method == "Random":
            return self._on_all_cases(population, k, custom)
        # any other method on a (random, informed or ROIDS) down-sample: it sees each individual only
        # through the down-sampled cases (fitness and errors on them)
        errors = np.array([ind.errors for ind in population])
        if self.downsampling == "ROIDS":
            cases = self._roids_downsample(errors)
        else:
            cases = self._downsample(errors, self.downsampling, "solve" if self.method == "Lexicase" else "euclidean")
        self.last_downsample = cases
        views = [CaseView(ind, cases, self.case_fitness(ind, cases)) for ind in population]
        return [view.individual for view in self._on_all_cases(views, k, custom)]

    def _downsample(self, errors, how, kind):
        """Cases of this generation's down-sample: random, or informed (Boldi et al. 2024: farthest-first
        traversal over case distances, measured on a few sampled parents every `interval` generations;
        euclidean distances of the errors, or of the solve vectors for plain lexicase)."""
        n_cases = errors.shape[1]
        ds_size = max(1, int(round(self.ds_rate * n_cases)))
        if how == "Random":
            return np.sort(self.rng.choice(n_cases, size=ds_size, replace=False))
        if self._stale(kind):
            n_parents = min(len(errors), max(2, int(round(self.parent_rate * len(errors)))))
            sample = self.rng.choice(len(errors), size=n_parents, replace=False)
            # In the paper only these parents are evaluated on *all* cases.
            # GPExplore evaluates everyone on everything (for the plots), so
            # their full error vectors are already available.
            self._distances_done(kind, (case_distances if kind == "euclidean" else solve_distances)(errors[sample]))
        cases = farthest_first_traversal(self.distances, ds_size, self.rng)
        self.distance_age += 1
        return cases

    def _on_all_cases(self, population, k, custom):
        """The selection methods without a down-sampling of their own."""
        if custom is not None:
            return self._custom(population, k, custom)
        if self.method == "Double tournament":
            # Luke & Panait (2002): a fitness tournament of tourn_size whose winners meet in size
            # tournaments of two, or the other way round
            return tools.selDoubleTournament(population, k, fitness_size=self.tourn_size,
                                             parsimony_size=self.parsimony_size, fitness_first=self.fitness_first)
        if self.method == "Batch Tournament":
            return self._batch_tournament(population, k)
        if self.method == "Batch Lexicase":
            return self._batch_lexicase(population, k)
        if self.method in ("Roulette", "Stochastic universal sampling"):
            spin = roulette if self.method == "Roulette" else stochastic_universal_sampling
            return [population[i] for i in spin(adjusted_fitness(population), k, self.rng)]
        if self.method in LEXICASE_METHODS:   # Lexicase, Epsilon-Lexicase, Fixed Epsilon-Lexicase
            errors = np.array([ind.errors for ind in population])
            self.selections += 1
            chosen = epsilon_lexicase(errors, k, np.arange(errors.shape[1]), self.rng,
                                      epsilon=self.method in EPSILON_METHODS,
                                      fixed=self.lexicase_epsilon if self.method == "Fixed Epsilon-Lexicase" else None,
                                      use_numba=self.use_numba)
            return [population[i] for i in chosen]
        simple = {
            "Tournament": self._tournament,
            "Random": tools.selRandom,
            "Best": tools.selBest,
            "Worst": tools.selWorst,
        }[self.method]
        return simple(population, k)

    def _roids_downsample(self, errors):
        """Robust outlier-aware informed down-sampling (Geiger et al. 2026, Alg. 1), the down-sampling
        alone (selection method "ROIDS", or downsampling="ROIDS" with any other method).

        Every k generations: sample s·|P| parents, take each case's mean error over
        them, drop the γ·|T| cases with the highest mean error as outliers and
        compute case distances on the rest. Every generation: farthest-first
        traversal over the remaining cases builds a down-sample of size d·|T|.
        """
        n_cases = errors.shape[1]
        if self._stale("roids") or self.kept is None or self.kept.max(initial=-1) >= n_cases:
            n_parents = min(len(errors), max(2, int(round(self.parent_rate * len(errors)))))
            sample = errors[self.rng.choice(len(errors), size=n_parents, replace=False)]
            n_out = min(n_cases - 1, int(round(self.outlier_rate * n_cases)))
            order = np.argsort(sample.mean(axis=0))          # ascending mean error per case
            self.kept = np.sort(order[:n_cases - n_out])
            self.excluded = np.sort(order[n_cases - n_out:])
            self._distances_done("roids", case_distances(sample[:, self.kept]))
        self.outliers = self.excluded
        ds_size = max(1, int(round(self.ds_rate * n_cases)))
        cases = self.kept[farthest_first_traversal(self.distances, ds_size, self.rng)]
        self.distance_age += 1
        return cases

    def _roids(self, population, k):
        """ROIDS as in the paper: the ROIDS down-sample followed by tournament selection on it."""
        errors = np.array([ind.errors for ind in population])
        cases = self._roids_downsample(errors)
        self.last_downsample = cases
        self.selections += 1
        chosen = tournament_on_cases(errors, k, cases, self.tourn_size, self.rng)
        if self.parsimony:   # ties in down-sample fitness: smaller tree wins
            fit = errors[:, cases].mean(axis=1)
            picks = self.rng.integers(len(population), size=(k, self.tourn_size))
            chosen = [min(row, key=lambda i: (fit[i], len(population[i]))) for row in picks]
        return [population[i] for i in chosen]


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------

_MATH_ERRORS = (OverflowError, ValueError, ZeroDivisionError, TypeError)


def _squared_errors(func, X, y):
    out = np.empty(len(y))
    for i, (row, target) in enumerate(zip(X, y)):
        try:
            out[i] = (func(*row) - target) ** 2
        except _MATH_ERRORS:
            out[i] = math.inf
    out[~np.isfinite(out)] = math.inf
    return out


def _outputs_of(func, X):
    out = np.empty(len(X))
    for i, row in enumerate(X):
        try:
            out[i] = func(*row)
        except _MATH_ERRORS:
            out[i] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def _linear_scaling(outputs, y):
    """Keijzer (2003): best a, b for y ≈ a + b·f(x) on the training data."""
    ok = np.isfinite(outputs)
    if ok.sum() < 2:
        return 0.0, 1.0
    o, t = outputs[ok], np.asarray(y, dtype=float)[ok]
    var = float(np.var(o))
    b = float(np.cov(o, t, bias=True)[0, 1] / var) if var > 1e-12 else 0.0
    a = float(t.mean() - b * o.mean())
    return a, b


def _case_errors(outputs, y, metric, scale=(0.0, 1.0)):
    """Per-case errors used by lexicase: absolute for MAE, squared otherwise."""
    a, b = scale
    diff = (a + b * outputs) - np.asarray(y, dtype=float)
    err = np.abs(diff) if metric == "MAE" else diff ** 2
    err[~np.isfinite(err)] = math.inf
    return err


def _aggregate(errors, metric):
    value = float(errors.mean())
    if metric == "RMSE":
        value = math.sqrt(value) if math.isfinite(value) else math.inf
    return value if math.isfinite(value) else math.inf


def _predict(func, problem, data=None, scale=(0.0, 1.0)):
    a, b = scale
    if getattr(problem, "dataset", False):
        # data sets: predictions on the training and on the test rows
        def run(rows):
            out = np.empty(len(rows))
            for i, row in enumerate(rows):
                try:
                    out[i] = func(*row)
                except _MATH_ERRORS:
                    out[i] = np.nan
            out[~np.isfinite(out)] = np.nan
            return a + b * out
        return run(data[0]), run(data[1])
    pts = problems.prediction_points(problem)
    out = np.empty(len(pts))
    for i, row in enumerate(pts):
        try:
            out[i] = func(*map(float, row))
        except _MATH_ERRORS:
            out[i] = np.nan
    out[~np.isfinite(out)] = np.nan
    out = a + b * out
    return out if problem.inputs == 1 else out.reshape(problems.surface_grid(problem)[0].shape)


def _tree_nodes(individual, variables):
    nodes = []
    for node in individual:
        if node.arity > 0:
            block = synthesis.BLOCKS.get(node.name)
            nodes.append((block.symbol if block else node.name, node.arity, "function"))
        else:
            label = node.format()
            kind = "variable" if label in variables else "constant"
            nodes.append((label, 0, kind))
    return nodes


_TOKEN = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|[(),]|[^\s(),]+""")


def tree_nodes_from_string(expression, variables):
    """Prefix node list (as for the tree view) from an individual's string form,
    e.g. for the population browser (only strings are stored per generation)."""
    tokens = [t for t in _TOKEN.findall(expression) if t.strip()]
    nodes = []
    open_calls = []   # [index in nodes, name, children so far] of the functions not closed yet
    pos = 0
    while pos < len(tokens):
        tok = tokens[pos]
        pos += 1
        if tok == ",":
            continue
        if tok == ")":
            index, name, arity = open_calls.pop()
            block = synthesis.BLOCKS.get(name)
            nodes[index] = (block.symbol if block else name, arity, "function")
        elif pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            open_calls.append([len(nodes), tok, 0])
            nodes.append(None)
            continue   # counted as a child once it is closed
        else:
            nodes.append((tok, 0, "variable" if tok in variables else "constant"))
        if open_calls:   # a node is complete: one more child of the enclosing function
            open_calls[-1][2] += 1
    return nodes


def _finite_mean(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.inf


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

@dataclass
class Snapshot:
    state: str                     # "running" | "paused" | "finished" | "stopped" | "error"
    generations: int               # planned number of generations
    # per generation, of the population (avg_*: training and validation) and of the best individual so
    # far (best_*: training, validation and test). The best individual is the one with the best
    # validation value over all generations; only it is evaluated on the test set (the test set never
    # takes part in any choice), so there is no population average on the test set.
    avg_training: list = field(default_factory=list)
    avg_validation: list = field(default_factory=list)
    best_training: list = field(default_factory=list)
    best_validation: list = field(default_factory=list)
    best_test: list = field(default_factory=list)
    best_expression: str = ""
    best_size: int = 0
    best_depth: int = 0
    best_prediction: np.ndarray = None
    best_nodes: list = None        # prefix list of (label, arity, kind) for the tree view
    downsample: np.ndarray = None  # training cases used for the latest selection (DS / IDS / ROIDS)
    outliers: np.ndarray = None    # ROIDS: training cases currently excluded as outliers
    best_solved: np.ndarray = None # program synthesis: training cases solved by the best individual
    best_test_solved: int = 0      # program synthesis: test cases solved by the best individual
    case_share: np.ndarray = None  # program synthesis: share of the population solving each training case
    best_outputs: list = None      # program synthesis: outputs of the best program on the training cases
    best_errors: np.ndarray = None # program synthesis: errors of the best program on the training cases
    best_scale: tuple = None       # linear scaling (a, b) of the best individual, if used
    dynamics: list = None          # per generation: population statistics (dynamics views)
    best_uid: int = None           # id of the best individual in the genealogy (ancestry view)
    population: list = None        # the population of the shown generation (population browser)
    variables: tuple = ()          # input names (for trees built from strings)
    error: str = ""

    @property
    def generation(self):
        return len(self.best_training)


class GPRun:
    """One evolutionary run in a background thread.

    Control flow between generations:
      * running  -> waits `config.inter_gen_pause` seconds (read live)
      * paused   -> waits until resumed, stepped or stopped
      * step()   -> computes exactly one more generation, then pauses again
    """

    _text_of = staticmethod(str)   # replaced in _run (kept texts in the deep-tree mode)
    _deep_eval = None

    def __init__(self, settings, start_paused=False, headless=False):
        self.settings = dict(settings)
        self.headless = headless   # experiments: no display, no pauses
        self._cond = threading.Condition()
        self._paused = start_paused
        self._steps = 0
        self._displayed = -1   # last generation the UI has shown (see ack)
        self._stopped = False
        self._state = "paused" if start_paused else "running"
        self._error = ""
        self._history = {key: [] for key in ("avg_training", "avg_validation",
                                             "best_training", "best_validation", "best_test")}
        # One record per generation (best individual, plot data), so the UI can
        # show any earlier generation again (generation slider).
        self._records = []
        # Genealogy (GUI only): id -> (generation, operator, parent ids, fitness, size, expression)
        self._genealogy = {}
        self._thread = threading.Thread(target=self._run, name="gp-run", daemon=True)

    # ---- control (called from the UI thread) -----------------------------

    def start(self):
        self._thread.start()

    def pause(self):
        with self._cond:
            if self._state == "running":
                self._paused = True
                self._state = "paused"
            self._cond.notify_all()

    def resume(self):
        with self._cond:
            if self._state == "paused":
                self._paused = False
                self._state = "running"
            self._cond.notify_all()

    def step(self):
        with self._cond:
            if self._state == "paused":
                self._steps += 1
            self._cond.notify_all()

    def ack(self, generation):
        """Called by the UI once it has displayed `generation` (1-based count)."""
        with self._cond:
            if generation > self._displayed:
                self._displayed = generation
                self._cond.notify_all()

    def stop(self):
        with self._cond:
            self._stopped = True
            if self._state in ("running", "paused"):
                self._state = "stopped"
            self._cond.notify_all()

    def snapshot(self, generation=None):
        """State of the run, either now or as it was after `generation` (1-based)."""
        with self._cond:
            n = len(self._records)
            g = n if generation is None else max(0, min(int(generation), n))
            rec = self._records[g - 1] if g else {}
            return Snapshot(
                state=self._state,
                generations=self.settings["generations"],
                avg_training=list(self._history["avg_training"][:g]),
                avg_validation=list(self._history["avg_validation"][:g]),
                best_training=list(self._history["best_training"][:g]),
                best_validation=list(self._history["best_validation"][:g]),
                best_test=list(self._history["best_test"][:g]),
                best_expression=rec.get("expression", ""),
                best_size=rec.get("size", 0),
                best_depth=rec.get("depth", 0),
                best_prediction=rec.get("prediction"),
                best_nodes=rec.get("nodes"),
                downsample=rec.get("downsample"),
                outliers=rec.get("outliers"),
                best_solved=rec.get("solved"),
                best_test_solved=rec.get("test_solved", 0),
                case_share=rec.get("share"),
                best_outputs=rec.get("outputs"),
                best_errors=rec.get("errors"),
                best_scale=rec.get("scale"),
                best_uid=rec.get("uid"),
                dynamics=[r["dynamics"] for r in self._records[:g]],
                population=rec.get("population"),
                variables=tuple(getattr(self, "_variables", ())),
                error=self._error,
            )

    def ancestry(self, uid, depth=8):
        """The ancestors of an individual over the last `depth` generations: {id: record}, where a
        record is (generation, operator, parent ids, fitness, size, expression). Operators: "init",
        "copy" (selected unchanged), "elite", "cx" (crossover), "mut" (mutation), "cx+mut"."""
        with self._cond:
            if uid not in self._genealogy:
                return {}
            oldest = self._genealogy[uid][0] - depth
            nodes, frontier = {}, [uid]
            while frontier:
                nxt = []
                for u in frontier:
                    if u in nodes or u not in self._genealogy:
                        continue
                    rec = self._genealogy[u]
                    nodes[u] = rec
                    if rec[0] > oldest:
                        nxt.extend(rec[2])
                frontier = nxt
            return nodes

    @property
    def computed(self):
        """Number of generations computed so far."""
        with self._cond:
            return len(self._records)

    # ---- worker thread ---------------------------------------------------

    ACK_TIMEOUT = 3.0   # never wait longer than this for the display

    def _wait_for_turn(self):
        """Block until the next generation may be computed. False = stop.

        Waits for the inter-generation pause *and* until the UI has displayed the
        current generation. Without the latter a pause of 0 starves the UI: the
        CPU-bound GP thread holds Python's GIL, rendering a frame then takes seconds
        and the animation appears frozen. Rendering now happens while GP waits."""
        if self.headless:
            return not self._stopped
        started = time.monotonic()
        with self._cond:
            while True:
                if self._stopped:
                    return False
                if self._steps > 0:
                    self._steps -= 1
                    return True
                if self._paused:
                    self._cond.wait()
                    continue
                now = time.monotonic()
                recorded = len(self._history["best_training"])
                shown = self._displayed >= recorded or now - started >= self.ACK_TIMEOUT
                remaining = started + config.inter_gen_pause - now
                if remaining <= 0 and shown:
                    return True
                deadline = started + (config.inter_gen_pause if shown else max(config.inter_gen_pause, self.ACK_TIMEOUT))
                self._cond.wait(max(0.001, deadline - now) if shown else
                                max(0.001, min(started + self.ACK_TIMEOUT, deadline) - now))

    def _dynamics(self, population, train_metric, extra):
        """Population statistics of one generation for the dynamics views."""
        q = lambda v: [float(x) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else [math.nan] * 5
        fit = np.asarray(train_metric, dtype=float)
        sizes = np.array([len(ind) for ind in population])
        depths = np.array([ind.height for ind in population])
        genotypes = {self._text_of(ind) for ind in population}
        phenotypes = {np.round(np.asarray(ind.errors, dtype=float), 9).tobytes() for ind in population}
        blocks = Counter()
        for ind in population:
            for node in ind:
                if node.arity > 0:
                    blk = synthesis.BLOCKS.get(node.name)
                    blocks[blk.symbol if blk else node.name] += 1
                elif node.format() in self._variables:
                    blocks["inputs"] += 1
                else:
                    blocks["constants"] += 1
        total = sum(blocks.values()) or 1
        n = len(population)
        return {
            "fitness": q(fit[np.isfinite(fit)]),
            "size": q(sizes) + [int(sizes.max())], "depth": q(depths) + [int(depths.max())],
            "genotypic": 100.0 * len(genotypes) / n, "phenotypic": 100.0 * len(phenotypes) / n,
            "blocks": {k: v / total for k, v in blocks.items()},
            "parents": extra.get("parents"), "top_parent": extra.get("top_parent"),
            "variation": extra.get("variation"),
            "params": extra.get("params"),   # parameter values used for this generation
        }

    def _record(self, population, downsample, outliers=None, extra=None):
        """Values and plot data of one generation. The best individual (self._best) is the one with the
        best validation value so far; its test value is only reported."""
        problem = self.settings["problem"]
        best = self._best
        cases = (None, None, None)
        if problem.kind != "sr":
            # Program synthesis / logic: % of cases solved; the best program is the one solving the most
            # validation cases (ties: more training cases, then lower validation error).
            solved_matrix = np.array([ind.errors for ind in population]) == 0
            share = solved_matrix.mean(axis=0)
            avg_training = 100.0 * float(share.mean())
            val_solved = [100.0 * float(np.mean(self._val_errors(ind) == 0)) for ind in population]
            avg_validation = float(np.mean(val_solved))
            test_errors = self._test_errors(best)
            best_solved = np.asarray(best.errors) == 0
            best_training = 100.0 * float(best_solved.mean())
            best_validation = 100.0 * float(np.mean(self._val_errors(best) == 0))
            best_test = 100.0 * float(np.mean(test_errors == 0))
            prediction = None
            solved = (best_solved, int(np.sum(test_errors == 0)))
            cases = (share, self._outputs(best), np.asarray(best.errors))
            train_metric = [100.0 * float(np.mean(ind.errors == 0)) for ind in population]
            val_metric = val_solved
        else:
            train_metric = [ind.fitness.values[0] for ind in population]
            val_metric = [self._validation_fitness(ind) for ind in population]
            avg_training = _finite_mean(train_metric)
            avg_validation = _finite_mean(val_metric)
            best_training = best.fitness.values[0]
            best_validation = self._validation_fitness(best)
            best_test = self._test_fitness(best)
            prediction = _predict(self._toolbox.compile(expr=best), problem,
                                  (self.settings["training_X"], self.settings["test_X"]),
                                  getattr(best, "scale", (0.0, 1.0)))
            solved = (None, 0)
        dynamics = self._dynamics(population, train_metric, extra or {})
        browser = None if self.headless else [
            (self._text_of(ind), t, v, len(ind), ind.height, getattr(ind, "uid", None))
            for ind, t, v in zip(population, train_metric, val_metric)]
        with self._cond:
            for key, value in (("avg_training", avg_training), ("avg_validation", avg_validation),
                               ("best_training", best_training),
                               ("best_validation", best_validation), ("best_test", best_test)):
                self._history[key].append(value)
            self._records.append({
                "expression": self._text_of(best), "size": len(best), "depth": best.height,
                "prediction": prediction, "nodes": _tree_nodes(best, self._variables),
                "downsample": None if downsample is None else np.array(downsample),
                "outliers": None if outliers is None else np.array(outliers),
                "solved": solved[0], "test_solved": solved[1],
                "share": cases[0], "outputs": cases[1], "errors": cases[2],
                "scale": getattr(best, "scale", None), "dynamics": dynamics, "population": browser,
                "uid": getattr(best, "uid", None),
            })

    def _run(self):
        try:
            self._evolve()
            with self._cond:
                if self._state in ("running", "paused"):
                    self._state = "finished"
        except Exception as exc:  # surface errors in the UI instead of dying silently
            with self._cond:
                self._state = "error"
                self._error = str(exc) if isinstance(exc, operators.OperatorError) else f"{type(exc).__name__}: {exc}"

    def _evolve(self):
        s = self.settings
        problem = s["problem"]
        if s.get("seed"):   # reproducible runs (experiments use one seed per run)
            random.seed(s["seed"])
            np.random.seed(s["seed"] % (2 ** 32))
        pset = get_pset(s)
        toolbox = base.Toolbox()
        self._toolbox = toolbox
        self._variables = set(pset.arguments) | {synthesis.ELEM}

        generators = {"Ramped Half-n-Half": gen_half_and_half, "Full": gen_full, "Grow": gen_grow}
        toolbox.register("expr", generators.get(s["initialization"], gen_half_and_half), pset=pset,
                         min_=s["min_initial_tree_depth"], max_=s["max_initial_tree_depth"])
        toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("compile", compile_individual, pset=pset)

        train_X, train_y = s["training_X"], s["training_y"]
        val_X, val_y = s["validation_X"], s["validation_y"]   # chooses the best individual
        test_X, test_y = s["test_X"], s["test_y"]             # only reported
        val_cache, test_cache = {}, {}

        # Deep-tree acceleration (deep.py) for symbolic regression; off: evaluation as in DEAP.
        deep_wanted = bool(s.get("deep_acceleration", True))
        deep_state = {"on": deep_wanted}

        def text_of(individual):
            """str(individual), kept on the individual while the deep-tree mode is on (a changed
            child is evaluated before anything asks for its text, and evaluate() clears it)."""
            if not deep_state["on"]:
                return str(individual)
            text = getattr(individual, "text", None)
            if text is None:
                text = individual.text = str(individual)
            return text
        self._text_of = text_of

        if problem.kind == "sr" and s.get("numba_acceleration") and fast.AVAILABLE:
            arg_index = {name: i for i, name in enumerate(pset.arguments)}
            n_args = len(pset.arguments)
            arrays = {id(X): np.asarray(X, dtype=np.float64).reshape(len(X), n_args)
                      for X in (train_X, val_X, test_X)}

            def outputs_on(individual, X):
                """Outputs on all rows of X: by the compiled interpreter if the tree has only
                built-in functions, otherwise as without numba."""
                program = fast.tree_program(individual, arg_index)
                if program is None:
                    return _outputs_of(toolbox.compile(expr=individual), X)
                return fast.run_program(program[0], program[1], arrays[id(X)])
        else:
            def outputs_on(individual, X):
                return _outputs_of(toolbox.compile(expr=individual), X)

        if problem.kind != "sr":
            arg_names = pset.arguments
            ret = problem.ret
            # Every individual is evaluated on the full validation set (it chooses the best); only the
            # best individual is evaluated on the (full) test set.
            train_cases = list(zip(train_X, train_y))
            val_cases = list(zip(val_X, val_y))
            all_test = list(zip(test_X, test_y))
            same_validation = problem.kind == "logic"   # the full truth table is all there is
            ps_metric = s.get("synthesis_fitness", PS_FITNESS_DEFAULT) if problem.kind == "ps" else "Mean error"

            def case_errors(individual, cases):
                func = synthesis.compile_tree(individual, arg_names)
                out = np.empty(len(cases))
                for i, (inputs, want) in enumerate(cases):
                    try:
                        out[i] = synthesis.case_error(ret, func(*inputs), want)
                    except Exception:  # crash or step limit
                        out[i] = synthesis.failure_error(ret, want)
                return ps_case_errors(out, ps_metric)

            train_cache = {}

            def evaluate(individual):
                # identical programs appear often after crossover; run each one only once
                individual.text = None
                key = text_of(individual)
                errors = train_cache.get(key)
                if errors is None:
                    errors = case_errors(individual, train_cases)
                    if len(train_cache) > 20_000:
                        train_cache.clear()
                    train_cache[key] = errors
                individual.errors = errors
                return (float(errors.mean()),)

            def validation_errors(individual):
                if same_validation:
                    return np.asarray(individual.errors)
                key = text_of(individual)
                if key not in val_cache:
                    val_cache[key] = case_errors(individual, val_cases)
                return val_cache[key]

            def validation_fitness(individual):
                return float(validation_errors(individual).mean())

            def test_errors(individual):
                key = text_of(individual)
                if key not in test_cache:
                    test_cache[key] = case_errors(individual, all_test)
                return test_cache[key]

            def test_fitness(individual):
                return float(test_errors(individual).mean())

            def outputs(individual):
                func = synthesis.compile_tree(individual, arg_names)
                result = []
                for inputs, _ in train_cases:
                    try:
                        result.append(repr(func(*inputs)))
                    except Exception:
                        result.append("error")
                return result

            self._val_errors = validation_errors
            self._test_errors = test_errors
            self._outputs = outputs
        else:
            metric = s.get("fitness_function", "MSE")
            scaled = metric == "MSE + linear scaling"
            custom_fitness = operators.from_settings(s, "fitness")

            def custom_value(outputs, targets):
                name, fn = custom_fitness
                value = operators.call("fitness", name, fn, [float(o) for o in outputs], [float(t) for t in targets])
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    operators.fail("fitness", name, f"must return a number (got {value!r}).")
                return value if math.isfinite(value) else math.inf

            deep_eval = (deep.DeepEvaluator(pset, {"train": train_X, "val": val_X, "test": test_X},
                                            s.get("numba_acceleration")) if deep_wanted else None)
            self._deep_eval = deep_eval

            def training_outputs(individual):
                """Outputs on the training data; in the deep-tree mode also those on the validation and
                test data (kept on the individual), incrementally from the parent if there is one."""
                parent = getattr(individual, "parent", None)
                individual.parent = None
                individual.deep_out = individual.val_fit = individual.test_fit = individual.text = None
                if deep_state["on"]:
                    result = deep_eval.outputs(individual, parent)
                    if result is not None:
                        individual.deep_out = result
                        return result["train"]
                return outputs_on(individual, train_X)

            def evaluate(individual):
                if custom_fitness is not None:
                    outputs = training_outputs(individual)
                    individual.errors = np.minimum(np.abs(outputs - np.asarray(train_y, dtype=float)), 1e30)
                    individual.errors[~np.isfinite(individual.errors)] = 1e30
                    individual.outputs = outputs   # for the fitness on a down-sample
                    return (custom_value(outputs, train_y),)
                # Per-case errors are kept on the individual for lexicase.
                outputs = training_outputs(individual)
                scale = _linear_scaling(outputs, train_y) if scaled else (0.0, 1.0)
                if scaled:
                    individual.scale = scale
                errors = _case_errors(outputs, train_y, metric, scale)
                individual.errors = np.minimum(errors, 1e30)
                return (_aggregate(errors, metric),)

            holdout_sets = {"val": (val_X, val_y, val_cache), "test": (test_X, test_y, test_cache)}

            def holdout_fitness(individual, which):
                """Fitness on the validation ("val") or test ("test") data, measured like the training
                fitness (with the training data's linear scaling)."""
                X, y, cache = holdout_sets[which]
                scale = getattr(individual, "scale", (0.0, 1.0))
                deep_out = getattr(individual, "deep_out", None)
                attr = which + "_fit"
                if deep_out is not None:   # outputs already known (deep-tree mode)
                    if getattr(individual, attr, None) is None:
                        outputs = deep_out[which]
                        setattr(individual, attr, custom_value(outputs, y) if custom_fitness is not None else
                                _aggregate(_case_errors(outputs, y, metric, scale), metric))
                    return getattr(individual, attr)
                key = (text_of(individual), scale)
                if key not in cache:
                    outputs = outputs_on(individual, X)
                    cache[key] = (custom_value(outputs, y) if custom_fitness is not None else
                                  _aggregate(_case_errors(outputs, y, metric, scale), metric))
                return cache[key]

            def validation_fitness(individual):
                return holdout_fitness(individual, "val")

            def test_fitness(individual):
                return holdout_fitness(individual, "test")

        self._validation_fitness, self._test_fitness = validation_fitness, test_fitness
        selector = Selector(s)
        if problem.kind == "sr":   # fitness on a down-sample, measured like on all cases
            targets = np.asarray(train_y, dtype=float)
            if custom_fitness is not None:
                selector.case_fitness = lambda ind, cases: custom_value(ind.outputs[cases], targets[cases])
            else:
                selector.case_fitness = lambda ind, cases: _aggregate(np.asarray(ind.errors)[cases], metric)
        toolbox.register("evaluate", evaluate)
        toolbox.register("select", selector)
        custom = {kind: operators.from_settings(s, kind) for kind in ("initialization",)}
        op_rng = random.Random(random.getrandbits(64))   # handed to custom operators
        # Parameters an adaptive control may change during the run (read anew in every generation,
        # operators on every call).
        live = {key: s[key] for key in operators.CONTROLLABLE if key in s}
        live.update({key: operators.canonical(s[key]) for key in operators.CHOICES})
        for key in list(operators.CONTROLLABLE) + list(operators.OPTIONS):   # settings of older versions
            live.setdefault(key, s.get(key, config.DEFAULTS.get(key)))

        def as_tree(kind, name, value):
            """A custom operator's result as a valid individual."""
            if not isinstance(value, list):
                operators.fail(kind, name, f"must return a tree (a list of nodes), got {type(value).__name__}.")
            open_slots = 1
            for node in value:
                if open_slots <= 0 or not hasattr(node, "arity"):
                    operators.fail(kind, name, "returned an invalid tree.")
                open_slots += node.arity - 1
            if open_slots != 0 or not value:
                operators.fail(kind, name, "returned an incomplete tree.")
            return value if isinstance(value, creator.Individual) else creator.Individual(value)

        mates = {}

        def mate_for(name):
            """The crossover operator `name` (built-in or custom), created once."""
            if name not in mates:
                op_ = operators.resolve(s, "crossover", name) if name not in operators.BUILTIN["crossover"] else None
                if op_ is not None:
                    def custom_mate(ind1, ind2, _name=op_[0], _fn=op_[1]):
                        result = operators.call("crossover", _name, _fn, ind1, ind2, op_rng)
                        if not isinstance(result, (tuple, list)) or len(result) != 2 or not all(
                                isinstance(r, list) for r in result):
                            operators.fail("crossover", _name, "must return two children.")
                        return as_tree("crossover", _name, result[0]), as_tree("crossover", _name, result[1])
                    mates[name] = custom_mate
                elif operators.canonical(name) == "Leaf-biased":
                    mates[name] = lambda ind1, ind2: gp.cxOnePointLeafBiased(
                        ind1, ind2, termpb=1.0 - live["inner_node_probability"])
                else:
                    mates[name] = gp.cxOnePoint
            return mates[name]

        toolbox.register("mate", lambda ind1, ind2: mate_for(live["crossover_type"])(ind1, ind2))
        def new_subtree(pset, type_=None):
            """A new random subtree for a mutation, with the current depth range and method."""
            low, high = sorted((int(live["subtree_min_depth"]), int(live["subtree_max_depth"])))
            make = generators.get(live["subtree_method"], gen_full)
            return make(pset, low, high, type_=type_ if type_ is not None else pset.ret)
        toolbox.register("expr_mut", new_subtree)

        def random_subtree(type_=None, max_depth=None):
            if max_depth is None:   # as set for new subtrees
                return new_subtree(pset, type_)
            return gen_grow(pset, 0, max(0, int(max_depth)), type_=type_ if type_ is not None else pset.ret)
        mutations = {
            "Uniform (subtree)": partial(gp.mutUniform, expr=toolbox.expr_mut, pset=pset),
            "Node replacement": partial(gp.mutNodeReplacement, pset=pset),
            "Shrink": gp.mutShrink,
            "Ephemeral constants": lambda ind: gp.mutEphemeral(
                ind, mode="all" if live["ephemeral_mode"] == "All constants" else "one"),
        }
        mutators = {}

        def mutate_for(name):
            """The mutation operator `name` (built-in, "Mixed" or custom), created once."""
            if name not in mutators:
                op_ = operators.resolve(s, "mutation", name) if name not in operators.BUILTIN["mutation"] else None
                if op_ is not None:
                    def custom_mutate(ind, _name=op_[0], _fn=op_[1]):
                        return (as_tree("mutation", _name,
                                        operators.call("mutation", _name, _fn, ind, random_subtree, op_rng)),)
                    mutators[name] = custom_mutate
                elif name == "Mixed":
                    mutators[name] = lambda ind: random.choice(list(mutations.values()))(ind)
                else:
                    mutators[name] = mutations.get(name, mutations["Uniform (subtree)"])
            return mutators[name]

        toolbox.register("mutate", lambda ind: mutate_for(live["mutation_type"])(ind))
        bloat_rules = {}

        def bloat_rule(func):
            """A custom bloat control (if one is chosen at the moment): a rejected child is replaced by
            its parent, like gp.staticLimit."""
            def wrapper(*args, **kwargs):
                name = live["bloat_control"]
                if name in operators.BUILTIN["bloat"]:
                    return func(*args, **kwargs)
                if name not in bloat_rules:
                    bloat_rules[name] = operators.resolve(s, "bloat", name)
                rule_name, rule = bloat_rules[name]
                parents = [toolbox.clone(a) for a in args]
                children = list(func(*args, **kwargs))
                for i, child in enumerate(children):
                    parent = parents[min(i, len(parents) - 1)]
                    if not operators.call("bloat", rule_name, rule, len(child), child.height, len(parent),
                                          parent.height):
                        children[i] = parent
                return tuple(children)
            return wrapper

        toolbox.decorate("mate", bloat_rule)
        toolbox.decorate("mutate", bloat_rule)
        control_name = s.get("parameter_control", "None")
        dynamic_depth = control_name == operators.DYNAMIC_DEPTH
        controller = operators.from_settings(s, "control")
        if controller is None and control_name in operators.BUILTIN_CONTROLLERS:
            controller = (control_name, operators.BUILTIN_CONTROLLERS[control_name])
        size_forced = {"on": False}   # an adaptive control set max_tree_size
        size_active = lambda: live["bloat_control"] == "Depth + size limit" or size_forced["on"]
        hard_depth = int(s["max_tree_depth"])
        if dynamic_depth:   # Silva & Almeida (2003): starts at the initial depth, raised on demand
            live["max_tree_depth"] = int(s["max_initial_tree_depth"])

        def live_limit(key, measure, active):
            """Like gp.staticLimit, but the limit is read from `live` on every call."""
            def decorator(func):
                def wrapper(*args, **kwargs):
                    keep = [toolbox.clone(a) for a in args]
                    new = list(func(*args, **kwargs))
                    if active():
                        bound = hard_depth if (key == "max_tree_depth" and dynamic_depth) else live[key]
                        for i, ind in enumerate(new):
                            if measure(ind) > bound:
                                new[i] = random.choice(keep)
                    return tuple(new)
                return wrapper
            return decorator

        depth_limit = live_limit("max_tree_depth", operator.attrgetter("height"), lambda: True)
        size_limit = live_limit("max_tree_size", len, size_active)
        for name in ("mate", "mutate"):
            toolbox.decorate(name, depth_limit)
            toolbox.decorate(name, size_limit)

        if custom["initialization"] is not None:
            init_name, init_fn = custom["initialization"]
            trees = operators.call(
                "initialization", init_name, init_fn,
                lambda depth: creator.Individual(gen_full(pset, int(depth), int(depth))),
                lambda depth: creator.Individual(gen_grow(pset, 0, int(depth))),
                s["population_size"], s["min_initial_tree_depth"], s["max_initial_tree_depth"], op_rng)
            if not isinstance(trees, (list, tuple)) or len(trees) != s["population_size"]:
                operators.fail("initialization", init_name, f"must return {s['population_size']} trees.")
            population = [as_tree("initialization", init_name, t) for t in trees]
        else:
            population = toolbox.population(n=s["population_size"])
        hof = tools.HallOfFame(1)   # best on the training data (dynamic depth limit)
        self._best, best_key = None, None

        def update_best(individuals):
            """The best individual of the run, chosen on the validation set over all generations (for
            every selection method, with or without down-sampling). Regression: lowest validation error,
            ties by lower training error. Program synthesis / logic: most solved validation cases, ties by
            more solved training cases, then lower validation error. The test set plays no part."""
            nonlocal best_key
            for ind in individuals:
                if problem.kind == "sr":
                    key = (-validation_fitness(ind), -ind.fitness.values[0])
                else:
                    val_errors = self._val_errors(ind)
                    key = (int(np.sum(val_errors == 0)), int(np.sum(np.asarray(ind.errors) == 0)),
                           -float(np.mean(val_errors)), -ind.fitness.values[0])
                if best_key is None or key > best_key:
                    best_key, self._best = key, toolbox.clone(ind)

        track = not self.headless   # genealogy for the ancestry view
        uids = itertools.count(1)

        def remember(individuals, generation):
            for ind in individuals:
                if problem.kind == "sr":
                    fit = float(ind.fitness.values[0])
                else:
                    fit = 100.0 * float(np.mean(np.asarray(ind.errors) == 0))
                self._genealogy[ind.uid] = (generation, ind.op, ind.parents, fit, len(ind), self._text_of(ind))

        for ind in population:
            ind.fitness.values = toolbox.evaluate(ind)
        if track:
            for ind in population:
                ind.uid, ind.parents, ind.op = next(uids), (), "init"
            remember(population, 1)
        hof.update(population)
        update_best(population)
        self._record(population, None)   # no parameters act on the initial population

        start_values = dict(live)
        control_history = []
        higher_is_better = problem.kind != "sr"

        def control_state():
            """What a parameter control sees before creating the next generation."""
            dyn = self._records[-1]["dynamics"]
            done, total = len(self._records), s["generations"]
            bests = self._history["best_training"]
            stagnation = 0
            for k in range(len(bests) - 1, 0, -1):
                improved = bests[k] > bests[k - 1] + 1e-12 if higher_is_better else bests[k] < bests[k - 1] - 1e-12
                if improved:
                    break
                stagnation += 1
            variation = dyn.get("variation") or {}

            def better(op):
                counts = variation.get(op)
                return 100.0 * counts[0] / sum(counts) if counts and sum(counts) else math.nan
            state = SimpleNamespace(
                generation=done + 1, generations=total, progress=done / max(1, total - 1),
                best=bests[-1], median=dyn["fitness"][2], genotypic_diversity=dyn["genotypic"],
                phenotypic_diversity=dyn["phenotypic"], size=dyn["size"][2], depth=dyn["depth"][2],
                selected_share=dyn["parents"] if dyn["parents"] is not None else math.nan,
                crossover_better=better("cx"), mutation_better=better("mut"), stagnation=stagnation,
                kind=problem.kind, start=dict(start_values), history=list(control_history))
            control_history.append(SimpleNamespace(**{k: v for k, v in vars(state).items() if k != "history"}))
            return state

        def apply_control(changes):
            name = controller[0]
            if changes is None:
                return
            if not isinstance(changes, dict):
                operators.fail("control", name, "must return a dict, e.g. {\"mutation_probability\": 0.2}.")
            for key, value in changes.items():
                if key in operators.SWITCHABLE:
                    value = operators.canonical(value)
                    allowed = operators.choices(s, key)
                    if value not in allowed:
                        operators.fail("control", name, f"{key} must be one of {', '.join(map(repr, allowed))} "
                                                        f"(got {value!r}).")
                    live[key] = value
                    continue
                if key not in operators.CONTROLLABLE:
                    operators.fail("control", name, f"cannot change {key!r}; changeable are "
                                                    f"{', '.join(list(operators.CONTROLLABLE) + operators.SWITCHABLE)}.")
                lo, hi, kind_ = operators.CONTROLLABLE[key]
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    operators.fail("control", name, f"{key} must be a number (got {value!r}).")
                if not math.isfinite(value):
                    operators.fail("control", name, f"{key} must be finite.")
                value = max(lo, value) if lo is not None else value
                value = min(hi, value) if hi is not None else value
                live[key] = int(round(value)) if kind_ is int else value
                if key == "max_tree_size":
                    size_forced["on"] = True

        for _ in range(1, s["generations"]):
            if not self._wait_for_turn():
                return
            if controller is not None:
                apply_control(operators.call("control", controller[0], controller[1], control_state(), dict(live)))
            selector.method = live["selection_method"]
            selector.tourn_size = int(live["tourn_size"])
            selector.parsimony_size, selector.lexicase_epsilon = live["parsimony_size"], live["lexicase_epsilon"]
            selector.fitness_first = live["double_tournament_order"] == "Fitness first"
            selector.downsampling = live["downsampling"]
            selector.ds_rate, selector.outlier_rate = live["ds_rate"], live["outlier_rate"]
            selector.parent_rate, selector.interval = live["parent_sampling_rate"], int(live["distance_interval"])
            selector.parsimony = live["bloat_control"] == "Lexicographic parsimony"
            selector.case_batch_size, selector.batch_order = int(live["case_batch_size"]), live["batch_order"]
            cxpb, mutpb = live["crossover_probability"], live["mutation_probability"]
            size = max(2, int(live["population_size"]))   # the next generation's size
            n_elite = max(0, min(int(live["elitism"]), size - 1, len(population)))
            elites = [toolbox.clone(ind) for ind in tools.selBest(population, n_elite)] if n_elite else []
            selected = toolbox.select(population, size - n_elite)
            counts = Counter(id(ind) for ind in selected)
            extra = {"parents": 100.0 * len(counts) / max(1, len(population)),
                     "top_parent": 100.0 * max(counts.values()) / max(1, len(selected))}

            # variation (like DEAP's varAnd), remembering operator and parent fitness per child
            offspring = [toolbox.clone(ind) for ind in selected]
            parent_fit = [ind.fitness.values[0] for ind in selected]
            parent_ids = [getattr(ind, "uid", None) for ind in selected]
            ops = [None] * len(offspring)
            partner = [None] * len(offspring)   # genealogy: the other parent of a crossover child
            mutated = [False] * len(offspring)
            for i in range(1, len(offspring), 2):
                if random.random() < cxpb:
                    offspring[i - 1], offspring[i] = toolbox.mate(offspring[i - 1], offspring[i])
                    del offspring[i - 1].fitness.values, offspring[i].fitness.values
                    ops[i - 1] = ops[i] = "cx"
                    partner[i - 1], partner[i] = i, i - 1
            for i in range(len(offspring)):
                if random.random() < mutpb:
                    offspring[i], = toolbox.mutate(offspring[i])
                    del offspring[i].fitness.values
                    ops[i] = "mut"
                    mutated[i] = True
            for ind, parent in zip(offspring, selected):
                if not ind.fitness.valid:
                    if deep_state["on"] and problem.kind == "sr":
                        # the parent whose root it kept (incremental evaluation; evaluate() drops it again,
                        # so copies of the individual do not drag its ancestors along)
                        ind.parent = parent
                    ind.fitness.values = toolbox.evaluate(ind)
            if dynamic_depth:
                # Silva & Almeida (2003): a child deeper than the dynamic limit is kept only if it is
                # better than the best individual so far, and then the limit rises to its depth;
                # otherwise its parent takes its place (unchanged).
                best_so_far = hof[0].fitness.values[0]
                for i, child in enumerate(offspring):
                    if child.height > live["max_tree_depth"]:
                        if child.fitness.values[0] < best_so_far - 1e-12:
                            live["max_tree_depth"] = child.height
                            best_so_far = child.fitness.values[0]
                        else:
                            offspring[i] = toolbox.clone(selected[i])
                            ops[i], partner[i], mutated[i] = None, None, False   # now a copy
            extra["params"] = dict(live)
            effects = {"cx": [0, 0, 0], "mut": [0, 0, 0]}   # better, equal, worse than the parent
            for child, op, before in zip(offspring, ops, parent_fit):
                if op:
                    after = child.fitness.values[0]
                    effects[op][0 if after < before - 1e-12 else 2 if after > before + 1e-12 else 1] += 1
            extra["variation"] = effects

            if track:
                generation = len(self._records) + 1
                for i, child in enumerate(offspring):
                    crossed = partner[i] is not None
                    child.op = ("cx+mut" if crossed and mutated[i] else "cx" if crossed
                                else "mut" if mutated[i] else "copy")
                    child.parents = ((parent_ids[i], parent_ids[partner[i]]) if crossed else (parent_ids[i],))
                    child.uid = next(uids)
                for elite in elites:   # copied unchanged from the previous generation
                    elite.parents, elite.op, elite.uid = (elite.uid,), "elite", next(uids)
                remember(elites + offspring, generation)

            offspring = elites + offspring
            hof.update(offspring)
            update_best(offspring)
            population[:] = offspring
            if len(val_cache) > 50_000:
                val_cache.clear()
                test_cache.clear()
            self._record(population, selector.last_downsample, selector.outliers, extra)
