#!/usr/bin/env python3
"""Deterministic finite-state audits for voter-discordant-concentration. No Monte Carlo data.

Run: python3 explore.py
Dependencies: numpy, scipy, networkx, mpmath.
Outputs: checks.json, checks.txt, complete_graph.csv.
"""
import csv
import json
import math
from pathlib import Path

import mpmath as mp
import networkx as nx
import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import expm_multiply
from scipy.special import logsumexp
from scipy.stats import binom

TOL = 3e-10
# Accelerate-backed BLAS can leave floating-point flags set even for finite
# dot products on this machine. Explicit einsum reductions avoid that path.
np.seterr(divide="raise", over="raise", invalid="raise", under="ignore")
checks = {}


def dot(a, b):
    if a.ndim == 1 and b.ndim == 1:
        return np.einsum("i,i->", a, b, optimize=False)
    if a.ndim == 2 and b.ndim == 1:
        return np.einsum("ij,j->i", a, b, optimize=False)
    raise ValueError("unsupported dot shape")


def require(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    checks[name] = checks.get(name, 0) + 1


def chain(g):
    g = nx.convert_node_labels_to_integers(g)
    n, m = len(g), g.number_of_edges()
    assert m and min(dict(g.degree()).values()) > 0
    states = np.arange(1 << n)
    bits = ((states[:, None] >> np.arange(n)) & 1).astype(float)
    obs = sum(abs(bits[:, x] - bits[:, y]) for x, y in g.edges()) / m
    pi = np.array([g.degree(x) / (2 * m) for x in range(n)])
    rows, cols, vals = [], [], []
    for x in range(n):
        rate = sum(abs(bits[:, x] - bits[:, y]) for y in g[x]) / g.degree(x)
        rows.extend(states)
        cols.extend(states ^ (1 << x))
        vals.extend(rate)
        rows.extend(states)
        cols.extend(states)
        vals.extend(-rate)
    gen = coo_matrix((vals, (rows, cols)), shape=(1 << n, 1 << n)).tocsr()
    require("generator_rows", np.max(abs(np.asarray(gen.sum(axis=1)))) < TOL)
    return g, bits, obs, pi, gen


def product_law(bits, u):
    # Handles u=0 and u=1 without logarithms or 0**0 ambiguities.
    return np.prod(np.where(bits == 1, u, 1 - u), axis=1)


def meeting_survival(g, t):
    n = len(g)
    pairs = [(x, y) for x in g for y in g if x != y]
    index = {p: i for i, p in enumerate(pairs)}
    rr, cc, vv = [], [], []
    for i, (x, y) in enumerate(pairs):
        rr.append(i); cc.append(i); vv.append(-2.)
        for z in g[x]:
            if z != y:
                rr.append(i); cc.append(index[z, y]); vv.append(1 / g.degree(x))
        for z in g[y]:
            if z != x:
                rr.append(i); cc.append(index[x, z]); vv.append(1 / g.degree(y))
    killed = coo_matrix((vv, (rr, cc)), shape=(len(pairs), len(pairs))).tocsr()
    survival = expm_multiply(t * killed, np.ones(len(pairs)))
    edge_survival = np.mean([survival[index[x, y]] for x, y in g.edges()])
    stationary_hit = 1 - sum(
        (g.degree(x) * g.degree(y)) / (2 * g.number_of_edges()) ** 2 * survival[i]
        for i, (x, y) in enumerate(pairs))
    return edge_survival, stationary_hit


def audit_graph(name, graph):
    g, bits, obs, pi, gen = chain(graph)
    n = len(g)
    regular = len(set(dict(g.degree()).values())) == 1
    collision = float(dot(pi, pi))
    us = [0., .001, .01, .1, .23, .5, .77, .99, .999, 1.]
    laws0 = np.array([product_law(bits, u) for u in us]).T
    counts = bits.sum(axis=1)
    require("weighted_density_martingale", np.max(abs(gen @ dot(bits, pi))) < TOL)
    for t in [0., .001, .03, .2, 1., 3., 10.]:
        moments = expm_multiply(t * gen, np.array([obs, obs * obs]).T)
        laws = expm_multiply(t * gen.T, laws0)
        require("probability_mass", np.max(abs(laws.sum(axis=0) - 1)) < TOL)
        for x in range(n):
            diff = abs(moments[np.arange(1 << n) ^ (1 << x), 0] - moments[:, 0])
            require("semigroup_coordinate_sensitivity", diff.max() <= 2 * pi[x] + TOL)
        conditional_vars = moments[:, 1] - moments[:, 0] ** 2
        require("deterministic_initial_variance", conditional_vars.max() <= 4 * t * collision + TOL)
        if regular and t in [0., .2, 1.]:
            for lam in [-1., -.1, .1, 1.]:
                exponential = expm_multiply(t * gen, np.exp(lam * obs))
                conditional_log_mgf = np.log(exponential) - lam * moments[:, 0]
                z = 2 * abs(lam) / n
                require("conditional_dynamic_mgf", conditional_log_mgf.max() <= n*t*(math.expm1(z)-z) + TOL)
        for j, u in enumerate(us):
            q = u * (1 - u)
            mean = float(dot(laws[:, j], obs))
            var = float(dot(laws[:, j], (obs - mean) ** 2))
            require("iid_variance_bound", var <= 4 * q * (1 + 2 * t) * collision + TOL)
            require("mean_disagreement_bound", mean <= 2 * q + TOL)
            require("duality_against_forward", abs(mean - dot(laws0[:, j], moments[:, 0])) < TOL)
            if regular:
                for a in [.01, .05, .1, .2, .5, 1.]:
                    tail = laws[abs(obs - mean) > a, j].sum()
                    bound = min(1., 2 * math.exp(-n * a * a / (2 + 8 * t + 4 * a / 3)))
                    require("Bernstein_tail", tail <= bound + TOL)
                for z in [.01, .2, 1., 2.]:
                    for sign in [-1, 1]:
                        lam = sign * n * z / 2
                        positive = laws[:, j] > 0
                        actual = logsumexp(np.log(laws[positive, j]) + lam * (obs[positive] - mean))
                        bound = lam * lam / (2 * n) + n * t * (math.expm1(z) - z)
                        require("exponential_moment", actual <= bound + TOL)
            if t == 0 and regular:
                d = g.degree(0)
                formula = (4 * q * (1 - 4 * q) + 8 * q * q / d) / n
                require("initial_variance_formula", abs(var - formula) < TOL)
        if t in [0., .2, 3.]:
            survival, hit = meeting_survival(g, t)
            j = us.index(.23)
            require("independent_two_walk_mean", abs(dot(laws[:, j], obs) - 2 * .23 * .77 * survival) < TOL)
            require("stationary_meeting_bound", hit <= (1 + 2 * t) * collision + TOL)
    return {"name": name, "n": n, "m": g.number_of_edges(), "regular": regular}


def variance_identity(g):
    g, bits, obs, pi, sparse_gen = chain(g)
    gen = sparse_gen.toarray()
    t, u = .7, .23
    law = product_law(bits, u)
    pt = expm(t * gen)
    f = dot(pt, obs)
    initial = dot(law, f * f) - dot(law, f) ** 2
    total = dot(law, dot(pt, obs * obs)) - dot(law, f) ** 2
    nodes, weights = np.polynomial.legendre.leggauss(28)
    integrated = 0.
    for node, weight in zip(nodes, weights):
        s = (node + 1) * t / 2
        future = dot(expm((t - s) * gen), obs)
        gamma = dot(gen, future * future) - 2 * future * dot(gen, future)
        integrated += weight * dot(law, dot(expm(s * gen), gamma)) * t / 2
    require("backward_martingale_variance_identity", abs(total - initial - integrated) < TOL)


def complete_variance(n, u, t):
    # High precision avoids cancellation when t/n is small.
    n, u, t = mp.mpf(n), mp.mpf(str(u)), mp.mpf(str(t))
    q = u * (1 - u)
    lam, mu = 2 / (n - 1), 12 / (n - 1)
    a = (2 + 2 / n**2) / (n - 1)
    h0 = q * (1 - 1 / n)
    h20 = ((n - 1) * (n - 2) * (n - 3) * q**2 + (n - 1)**2 * q) / n**3
    ht = h0 * mp.exp(-lam * t)
    h2t = h20 * mp.exp(-mu * t) + a * h0 * (mp.exp(-lam * t) - mp.exp(-mu * t)) / (mu - lam)
    return float((2 * n / (n - 1))**2 * (h2t - ht**2))


def complete_graph_audit():
    mp.mp.dps = 65
    rows = []
    for n in [4, 10, 40, 100, 400]:
        k = np.arange(n + 1)
        rate = k * (n - k) / (n - 1)
        gen = diags([rate[1:], -2 * rate, rate[:-1]], [-1, 0, 1], shape=(n + 1, n + 1)).tocsr()
        obs = 2 * k * (n - k) / (n * (n - 1))
        for u in [.23, .5]:
            for t in [0., .1, 1., math.sqrt(n), n]:
                law = expm_multiply(t * gen.T, binom.pmf(k, n, u))
                mean = dot(law, obs)
                actual = dot(law, (obs - mean)**2)
                formula = complete_variance(n, u, t)
                require("complete_graph_formula", abs(actual - formula) < TOL)
                for a in [.01, .05, .1, .2, .5]:
                    tail = law[abs(obs - mean) > a].sum()
                    bound = min(1., 2 * math.exp(-n * a*a / (2 + 8*t + 4*a/3)))
                    require("complete_graph_Bernstein", tail <= bound + TOL)
    for u in [.23, .5]:
        for n in [10**k for k in range(3, 10)]:
            t = math.sqrt(n)
            var = complete_variance(n, u, t)
            scale = t/n if u != .5 else (t/n)**2
            limit = 8*u*(1-u)*(1-2*u)**2 if u != .5 else 2.
            rows.append(dict(n=n, u=u, t=t, variance=var, normalized=var/scale, predicted_limit=limit))
        require("complete_graph_asymptotic", abs(rows[-1]["normalized"] / limit - 1) < .002)
    with open("complete_graph.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    return rows


def main():
    graphs = [("K2", nx.complete_graph(2)), ("K3", nx.complete_graph(3)),
              ("K4", nx.complete_graph(4)), ("K5", nx.complete_graph(5)),
              ("K33", nx.complete_bipartite_graph(3, 3)), ("cube", nx.cubical_graph()),
              ("Petersen", nx.petersen_graph()), ("C6", nx.cycle_graph(6)),
              ("two_K4", nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))),
              ("star8", nx.star_graph(7)), ("path6", nx.path_graph(6))]
    # Every unlabeled simple graph of order 2..5 without isolated vertices.
    graphs += [(f"atlas_{i}", g) for i, g in enumerate(nx.graph_atlas_g())
               if 2 <= len(g) <= 5 and min(dict(g.degree()).values()) > 0]
    report = []
    for name, g in graphs:
        report.append(audit_graph(name, g))
        print(f"checked {name}: N={len(g)}", flush=True)
    for g in [nx.complete_graph(4), nx.complete_bipartite_graph(3, 3), nx.star_graph(4)]:
        variance_identity(g)
    rows = complete_graph_audit()
    # Verify the scalar series bound used for Bernstein, including z near 3.
    for z in np.concatenate([np.geomspace(1e-9, .1, 30), np.linspace(.1, 2.999, 100)]):
        zz = mp.mpf(str(z))
        require("scalar_Bernstein_inequality", mp.expm1(zz) - zz <= zz**2 / (2 * (1 - zz/3)))
    # The first derivative of unweighted Hamming mass for a single central
    # disagreement on star8 is 6, whereas weighted mass has zero drift.
    star = nx.star_graph(7)
    drift = sum(1 / star.degree(y) for y in star[0]) - 1
    require("unweighted_star_counterexample", drift == 6)
    # Short-time failure: K4 blocks have N=4k, D0 on a lattice 2/(3N).
    # u=1/3 gives E D0=4/9 off the lattice if N=4k and k not divisible by 3.
    for k in [1, 2, 4, 5, 7, 8, 100, 1000]:
        n = 4*k
        distance = min(abs(4/9 - j*2/(3*n)) for j in [math.floor(2*n/3), math.ceil(2*n/3)])
        require("short_time_lattice_distance", distance >= 2/(9*n) - 1e-14)
    for n in [400, 4000, 40000]:
        require("short_time_threshold_counterexample", 2/(9*n) - 2*n**-4 > n**(-9/4))
    result = {"status": "all assertions passed", "tolerance": TOL,
              "graph_cases": report, "assertion_counts": checks,
              "total_assertions": sum(checks.values()),
              "complete_graph_asymptotic_rows": rows,
              "scope": "Exact finite-state generators evaluated numerically; not a proof for all N."}
    Path("checks.json").write_text(json.dumps(result, indent=2) + "\n")
    Path("checks.txt").write_text("All assertions passed.\n" + "\n".join(f"{k}: {v}" for k, v in checks.items()) + "\n")
    print(json.dumps({"graph_cases": len(report), "total_assertions": sum(checks.values()), "status": result["status"]}))


if __name__ == "__main__":
    main()
