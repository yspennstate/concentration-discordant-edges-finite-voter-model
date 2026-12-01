#!/usr/bin/env python3
"""Independent deterministic CTMC audit of voter-discordant-concentration (no import of voter-discordant-concentration code).

Conventions: each vertex copies at rate one, D=#unequal undirected edges/|E|.
Dependencies: numpy, scipy, networkx. Run: python3 referee_check.py
Outputs: referee_checks.json, referee_cases.csv. This uses complete finite-state
matrices with floating-point exponentials; it is not interval or symbolic proof.

Construction deliberately enumerates copying ARROWS (including null updates),
not voter-discordant-concentration's per-site flip-rate construction. In addition to a density grid, the
quartic-in-u duality identity reduces all-u tests at each sampled time to two
endpoints of q=u(1-u): 0 (rare-opinion limit) and 1/4.
"""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson

TOL = 2e-10
np.seterr(divide='raise',over='raise',invalid='raise',under='ignore')
COUNTS = Counter()
ROWS = []
DIAGNOSTICS = []
US = [0., 1e-10, 1e-7, 1e-4, .003, .03, .17, 1/3, .49, .5,
      .51, 2/3, .83, .97, .997, .9999, 1-1e-7, 1-1e-10, 1.]
TIMES = [0., 1e-8, 1e-5, .001, .01, .05, .2, .5, 1., 2., 5., 10., 30., 100.]


def check(label, truth, detail=None):
    COUNTS[label] += 1
    if not truth:
        raise AssertionError(f'{label}: {detail}')


def inner(a, b):
    return np.einsum('i,i->', a, b, optimize=False)


def voter_matrix(graph):
    """Column stochastic one-arrow kernel R; column generator Q=N(R-I)."""
    g = nx.convert_node_labels_to_integers(graph)
    n, m = len(g), g.number_of_edges()
    degrees = [g.degree(v) for v in range(n)]
    check('domain', m > 0 and min(degrees) == max(degrees) and degrees[0] >= 1)
    size = 2**n
    rows, cols, data = [], [], []
    observable = np.zeros(size)
    popcount = np.array([s.bit_count() for s in range(size)])
    for s in range(size):
        observable[s] = sum(((s >> x) ^ (s >> y)) & 1 for x, y in g.edges) / m
        for x in range(n):
            for y in g.neighbors(x):
                dest = (s & ~(1 << x)) | (((s >> y) & 1) << x)
                rows.append(dest)
                cols.append(s)
                data.append(1/(n*degrees[x]))
    r = coo_matrix((data, (rows, cols)), shape=(size, size)).tocsr()
    off = r.copy()
    off.setdiag(0.)
    off.eliminate_zeros()
    qmat = n*off
    qmat.setdiag(-np.asarray(qmat.sum(axis=0)).ravel())
    qmat.eliminate_zeros()
    r = eye(size,format='csr')+qmat/n
    check('arrow_kernel_mass', np.max(abs(np.asarray(r.sum(axis=0)).ravel()-1)) < 5e-14)
    check('density_martingale', np.max(abs(qmat.T @ (popcount/n))) < 5e-14)
    check('absorbing_consensus', qmat[:, 0].nnz == 0 and qmat[:, -1].nnz == 0)
    return g, r, qmat, observable, popcount


def law_from_density(k, n, u):
    return np.power(u, k)*np.power(1-u, n-k)


def uniformized(r, obs, n, t):
    """Independent Poisson series, omitted positive tail bounded by 1e-14."""
    cutoff = int(poisson.isf(1e-14, n*t)) if t > 0 else 0
    value = np.zeros_like(obs)
    current = obs.copy()
    for j in range(cutoff+1):
        value += poisson.pmf(j, n*t)*current
        current = r.T @ current
    return value


def audit_graph(name, graph):
    g, r, gen, obs, k = voter_matrix(graph)
    n, d = len(g), g.degree(0)
    laws = [law_from_density(k, n, u) for u in US]
    fair = laws[US.index(.5)]
    seedstates = [1 << x for x in range(n)]
    allstates = np.arange(len(k))
    for t in TIMES:
        moments = expm_multiply(t*gen.T, np.column_stack((obs, obs**2)), traceA=t*gen.diagonal().sum())
        h, j = moments[:, 0], moments[:, 1]
        check('conditional_variance_nonnegative', np.min(j-h*h) >= -TOL, (name,t))
        check('deterministic_variance', np.max(j-h*h) <= 4*t/n+TOL, (name,t))
        for x in range(n):
            check('semigroup_sensitivity', np.max(abs(h-h[allstates ^ (1 << x)])) <= 2/n+TOL, (name,t,x))
        # E[D]=A*q, E[D^2]=B*q+C*q^2 by iid colours on <=4 ancestors.
        A = float(h[seedstates].sum())
        B = float(j[seedstates].sum())
        C = float(16*inner(fair,j)-4*B)
        K = C-A*A
        max_ratio = n*(B+max(0.,K)/4)/(4*(1+2*t))
        check('all_density_envelope', max_ratio <= 1+TOL, (name,t,max_ratio))
        for u, initial in zip(US,laws):
            q = u*(1-u)
            mean = float(inner(initial,h))
            second = float(inner(initial,j))
            # Centering before averaging conditional terms limits cancellation.
            variance = float(inner(initial,j-2*mean*h+mean*mean))
            bound = 4*q*(1+2*t)/n
            check('variance_bound', variance <= bound+TOL, (name,t,u,variance,bound))
            check('mean_duality_polynomial', abs(mean-A*q) < TOL, (name,t,u))
            check('second_moment_duality_polynomial', abs(second-(B*q+C*q*q)) < TOL, (name,t,u))
            check('quartic_variance', abs(variance-(B*q+K*q*q)) < TOL, (name,t,u))
            if q == 0:
                check('endpoint_exact_zero', mean == 0 and second == 0, (name,t,u))
            if t == 0:
                exact = (4*q*(1-4*q)+8*q*q/d)/n
                check('initial_formula', abs(variance-exact) < 2e-14, (name,u))
            if t in [0., .2, 2., 30.] and u in [.17,.5]:
                forward = expm_multiply(t*gen,initial,traceA=t*gen.diagonal().sum())
                centered = float(inner(forward,(obs-mean)**2))
                check('forward_mass', abs(forward.sum()-1) < TOL, (name,t,u))
                check('forward_backward_variance', abs(centered-variance)<TOL, (name,t,u))
                for a in [.01,.1,.3,.7]:
                    tail = float(forward[abs(obs-mean)>=a].sum())
                    rhs = 2*math.exp(-n*a*a/(2+8*t+4*a/3))
                    check('exponential_tail', tail <= rhs+TOL, (name,t,u,a))
        if n <= 7 and t in [0., .2, 2.]:
            check('uniformization_crosscheck', np.max(abs(uniformized(r,obs,n,t)-h))<5e-13,(name,t))
        ROWS.append(dict(graph=name,n=n,d=d,t=t,all_u_ratio=max_ratio,
                         q_maximizer=0.25 if K>0 else 0.,A=A,B=B,K=K))
    if n <= 6:
        dense = expm(.37*gen.toarray())
        sparse = expm_multiply(.37*gen.T,obs)
        dense_observable=np.einsum('ij,i->j',dense,obs,optimize=False)
        check('dense_exponential_crosscheck', np.max(abs(dense_observable-sparse)) < TOL,name)
    print(f'PASS {name}: N={n} d={d} states={2**n}',flush=True)


def clique_chain(blocks=3, size=4):
    """Degree-preserving edge switches connect otherwise disjoint cliques."""
    g = nx.disjoint_union_all([nx.complete_graph(size) for _ in range(blocks)])
    for b in range(blocks-1):
        a,c = b*size+2,b*size+3
        x,y = (b+1)*size,(b+1)*size+1
        g.remove_edges_from([(a,c),(x,y)])
        g.add_edges_from([(a,x),(c,y)])
    return g


def coupled_disagreement_chain(g):
    """Exact pair-configuration common-arrow process on K2/C3/C4."""
    n = len(g)
    size = 4**n
    rows, cols, vals = [],[],[]
    mass = np.empty(size)
    for z in range(size):
        a,b = z % 2**n,z // 2**n
        mass[z] = (a^b).bit_count()/n
        for x in g:
            for y in g[x]:
                aa = (a & ~(1 << x)) | (((a >> y)&1) << x)
                bb = (b & ~(1 << x)) | (((b >> y)&1) << x)
                dest = aa+2**n*bb
                rows.extend([dest,z]);cols.extend([z,z]);vals.extend([1/g.degree(x),-1/g.degree(x)])
    gen = coo_matrix((vals,(rows,cols)),shape=(size,size)).tocsr()
    check('common_arrow_mass_generator',np.max(abs(gen.T@mass))<5e-14)
    check('common_arrow_mass_semigroup',np.max(abs(expm_multiply(1.7*gen.T,mass)-mass))<TOL)


def four_lineage(g, t=.3, u=.23):
    """Full 4-label coalescing generator independently checks E[D^2].

    At a jump all labels at the departing vertex move together. Conditional
    iid-colour products are enumerated over colours of distinct ancestors.
    """
    n = len(g)
    tuples = list(itertools.product(range(n),repeat=4))
    index = {p:i for i,p in enumerate(tuples)}
    rows,cols,vals = [],[],[]
    colour_product = np.empty(len(tuples))
    for i,positions in enumerate(tuples):
        occupied = sorted(set(positions))
        expectation = 0.
        for colours in itertools.product([0,1],repeat=len(occupied)):
            mapping = dict(zip(occupied,colours))
            k = sum(colours)
            if mapping[positions[0]] != mapping[positions[1]] and mapping[positions[2]] != mapping[positions[3]]:
                expectation += u**k*(1-u)**(len(occupied)-k)
        colour_product[i] = expectation
        for x in occupied:
            for y in g[x]:
                dest = tuple(y if a==x else a for a in positions)
                rows.extend([i,i]);cols.extend([index[dest],i]);vals.extend([1/g.degree(x),-1/g.degree(x)])
    gen = coo_matrix((vals,(rows,cols)),shape=(n**4,n**4)).tocsr()
    conditional = expm_multiply(t*gen,colour_product)
    edges = list(g.edges)
    dual_second = float(np.mean([conditional[index[a,b,c,d]] for a,b in edges for c,d in edges]))
    _,_,vgen,obs,k = voter_matrix(g)
    forward = expm_multiply(t*vgen,law_from_density(k,n,u))
    direct_second = float(inner(forward,obs**2))
    check('four_lineage_second_moment',abs(dual_second-direct_second)<TOL,(len(g),dual_second,direct_second))
    # Show that assuming nonpositive covariance of edge indicators is invalid.
    safe = [p for p in tuples if set(p[:2]).isdisjoint(p[2:])]
    safeindex = {p:i for i,p in enumerate(safe)}
    rr,cc,vv = [],[],[]
    for i,p in enumerate(safe):
        for start in [0,2]:
            for x in set(p[start:start+2]):
                rr.append(i);cc.append(i);vv.append(-1.)
                for y in g[x]:
                    dest = list(p)
                    for label in range(start,start+2):
                        if dest[label]==x:
                            dest[label]=y
                    dest=tuple(dest)
                    if dest in safeindex:
                        rr.append(i);cc.append(safeindex[dest]);vv.append(1/g.degree(x))
    killed = coo_matrix((vv,(rr,cc)),shape=(len(safe),len(safe))).tocsr()
    survival = expm_multiply(t*killed,np.ones(len(safe))) if safe else np.array([])
    failures=[]
    recorded=False
    for a,b in edges:
        for c,d in edges:
            f = np.array([float(((s>>a)^(s>>b))&1) for s in range(2**n)])
            h = np.array([float(((s>>c)^(s>>d))&1) for s in range(2**n)])
            covariance = float(inner(forward,f*h)-inner(forward,f)*inner(forward,h))
            dualcov = float(conditional[index[a,b,c,d]]-inner(forward,f)*inner(forward,h))
            check('four_lineage_edge_covariance',abs(dualcov-covariance)<TOL,(n,a,b,c,d))
            failed = 1-float(survival[safeindex[a,b,c,d]]) if (a,b,c,d) in safeindex else 1.
            failures.append(failed)
            check('independent_pair_coupling_bound',abs(covariance)<=failed+TOL,(n,a,b,c,d,covariance,failed))
            if len({a,b,c,d})==4 and covariance>1e-8 and not recorded:
                DIAGNOSTICS.append(dict(test='positive_disjoint_edge_covariance',n=n,t=t,u=u,edges=[[a,b],[c,d]],covariance=covariance))
                recorded=True
    check('stationary_cross_meeting_union_bound',float(np.mean(failures))<=4*(1+2*t)/n+TOL,n)


def negative_controls():
    """Deliberate assumption changes must fail the stated bound."""
    g,_,gen,obs,k=voter_matrix(nx.complete_graph(12))
    n,d=12,11
    u,t=.03,.05
    initial=law_from_density(k,n,u)
    forward=expm_multiply(d*t*gen,initial)
    mean=float(inner(forward,obs))
    var=float(inner(forward,(obs-mean)**2))
    bound=4*u*(1-u)*(1+2*t)/n
    check('reject_wrong_directed_edge_clock',var>bound+1e-6,(var,bound))
    DIAGNOSTICS.append(dict(test='wrong_clock_counterexample',graph='K12',u=u,t=t,vertex_rate=d,variance=var,bound_if_wrongly_rate_one=bound))
    initial=law_from_density(k,n,.5)
    wrong_obs=(d/2)*obs
    var=float(inner(initial,(wrong_obs-inner(initial,wrong_obs))**2))
    check('reject_wrong_edge_normalization',var>1/n+1e-6,(var,1/n))
    DIAGNOSTICS.append(dict(test='wrong_normalization_counterexample',graph='K12',u=.5,t=0.,normalization='discordant_count/N',variance=var,bound=1/n))
    # On C12: equal mixture of all-0, all-1 and the two checkerboards.
    # Every one-site marginal has u=1/2, yet Var(D0)=1/4>1/12.
    check('reject_dependent_initial_data',.25>1/12)
    DIAGNOSTICS.append(dict(test='dependent_initial_data_counterexample',graph='C12',u=.5,t=0.,variance=.25,bound=1/12))


def rational_matching_checks():
    """Closed form for r disjoint K2's, independently of matrix exponentials."""
    for r in [1,2,5,100,10000]:
        n=2*r
        for u in US:
            q=u*(1-u)
            for t in TIMES:
                p=2*q*math.exp(-2*t)
                var=p*(1-p)/r
                bound=4*q*(1+2*t)/n
                check('matching_closed_form',var <= bound+1e-15,(n,u,t))


def rational_complete_graph_checks():
    """Verify the auxiliary generator/moment identities in exact rational arithmetic."""
    for n in range(2,41):
        H=[Fraction(k*(n-k),n*n) for k in range(n+1)]
        for k in range(1,n):
            rate=Fraction(k*(n-k),n-1)
            lh=rate*(H[k+1]+H[k-1]-2*H[k])
            lh2=rate*(H[k+1]**2+H[k-1]**2-2*H[k]**2)
            check('rational_complete_generator_H',lh==-Fraction(2,n-1)*H[k])
            a=Fraction(2*n*n+2,n*n*(n-1))
            check('rational_complete_generator_H2',lh2==a*H[k]-Fraction(12,n-1)*H[k]**2)
        for u in [Fraction(0),Fraction(1,7),Fraction(1,2),Fraction(6,7),Fraction(1)]:
            q=u*(1-u)
            j0=sum(math.comb(n,k)*u**k*(1-u)**(n-k)*H[k]**2 for k in range(n+1))
            formula=Fraction((n-1)*(n-2)*(n-3),n**3)*q*q+Fraction((n-1)**2,n**3)*q
            check('rational_complete_initial_H2',j0==formula)


def main():
    cases=[]
    # Every nonempty simple regular graph in the complete unlabeled atlas (N<=7).
    cases += [(f'atlas_{i}',g) for i,g in enumerate(nx.graph_atlas_g())
              if 2<=len(g)<=7 and len(set(dict(g.degree()).values()))==1 and g.degree(0)>0]
    cases += [(f'C{n}',nx.cycle_graph(n)) for n in range(3,13)]
    cases += [(f'K{n}',nx.complete_graph(n)) for n in range(2,13)]
    cases += [('cube3',nx.hypercube_graph(3)),('Petersen',nx.petersen_graph())]
    cases += [(f'prism_{n}',nx.circular_ladder_graph(n)) for n in [3,4,5,6]]
    cases += [(f'K{n}_{n}',nx.complete_bipartite_graph(n,n)) for n in [2,3,4,5,6]]
    cases += [('matching6',nx.disjoint_union_all([nx.complete_graph(2)]*6)),
              ('C3_union_C4',nx.disjoint_union(nx.cycle_graph(3),nx.cycle_graph(4))),
              ('two_K5',nx.disjoint_union(nx.complete_graph(5),nx.complete_graph(5))),
              ('two_cubes',nx.disjoint_union(nx.cubical_graph(),nx.cubical_graph()))]
    # Keep full-state enumeration <=4096 configurations; two_cubes exceeds it.
    cases = [(a,g) for a,g in cases if len(g)<=12]
    cases += [('clique_barbell_regular',clique_chain(2,4)),
              ('clique_chain3_regular',clique_chain(3,4))]
    for d in [3,4,5]:
        for seed in [11,29,83]:
            cases.append((f'random_regular12_d{d}_s{seed}',nx.random_regular_graph(d,12,seed=seed)))
    for name,g in cases:
        audit_graph(name,g)
    for g in [nx.complete_graph(2),nx.cycle_graph(3),nx.cycle_graph(4)]:
        coupled_disagreement_chain(g)
    for g in [nx.complete_graph(2),nx.cycle_graph(4),nx.complete_graph(4),nx.cycle_graph(6),nx.petersen_graph()]:
        four_lineage(g)
    rational_matching_checks()
    rational_complete_graph_checks()
    negative_controls()
    maxrow=max(ROWS,key=lambda r:r['all_u_ratio'])
    positive=[row for row in ROWS if row['t']>0]
    report=dict(status='PASS',graph_cases=len(cases),graph_time_cases=len(ROWS),
                densities=US,times=TIMES,tolerance=TOL,assertions=dict(COUNTS),
                assertion_total=sum(COUNTS.values()),max_all_u_ratio=maxrow,
                max_positive_time_ratio=max(positive,key=lambda r:r['all_u_ratio']),
                diagnostics=DIAGNOSTICS,
                implementation='Independent arrow-enumerated finite-state CTMC; numerical expm_multiply, dense expm and Poisson uniformization cross-checks.',
                limitations='Finite graph/time sample; floating point, not interval certification. All-u envelope uses exact quartic structural identity with numerical coefficients.',
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path('referee_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    with Path('referee_cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=ROWS[0].keys())
        writer.writeheader();writer.writerows(ROWS)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
