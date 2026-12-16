"""Compare exact coupling minima and critical radii with strong finite baselines."""

import argparse
from itertools import combinations, product
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from compare_audit_decisions import cells_by_unit
from frontier import Frontier, Quadratic, minimize_box
from frontier_radius_paths import RadiusPaths, first_crossing


ROOT = Path(__file__).resolve().parent/'frontier_results'
TASKS = ('mcd', 'physio', 'A', 'B')
RADII = (.20, 1.)
GRID_SIZES = (11, 21, 41, 81, 161)
RAY_SIZES = (21, 81)
BOUNDARY_SIZES = (21, 81, 161)
REPEATS = 5
METHODS = ('three', 'five', *(f'grid{n}' for n in GRID_SIZES), *(f'rays{n}' for n in RAY_SIZES),
           *(f'boundary{n}' for n in BOUNDARY_SIZES), 'exact_bisection', 'exact_paths')
TOL = 1e-10


def source_domain(task):
    domain = Frontier([1/6 if task in ('A', 'B') else .5])
    return domain.lower[0], domain.upper[0]


def clipped(lo, hi, radius):
    return np.maximum(lo, -radius), np.minimum(hi, radius)


def extent(directions, lo, hi):
    bound = np.where(directions < 0., lo, hi)
    return np.divide(bound, directions, out=np.full_like(directions, np.inf),
                     where=np.abs(directions)>1e-13).min(axis=1)


def probe_points(lo, hi, radius, five):
    directions = np.array([[1., 0., -1.], [-1., 0., 1.]])
    if five:
        dispersion = np.array([-.5, 1., -.5])
        directions = np.vstack([directions, dispersion, -dispersion])
    return np.vstack([np.zeros(3), directions*np.minimum(radius, extent(directions,lo,hi))[:, None]])


def mesh(lo, hi, radius, density, boundary_only=False):
    """Uniform mesh with the five probes, vertices and an equally spaced edge mesh."""
    points = np.empty((0,3))
    if not boundary_only:
        x, y = np.meshgrid(np.linspace(lo[0],hi[0],density),np.linspace(lo[1],hi[1],density),indexing='ij')
        points = np.column_stack((x.ravel(), y.ravel(), -(x+y).ravel()))
        points = points[((points >= lo-TOL) & (points <= hi+TOL)).all(axis=1)]
    edges = []
    for i, j in combinations(range(3), 2):
        k = 3-i-j
        for a, b in product((lo[i],hi[i]),(lo[j],hi[j])):
            v = np.zeros(3)
            v[i], v[j], v[k] = a, b, -a-b
            if lo[k]-TOL <= v[k] <= hi[k]+TOL:
                edges.append(v)
    edge_points = []
    for a, b in combinations(edges, 2):
        if np.any(np.isclose(a,b,atol=1e-12,rtol=0) & (np.isclose(a,lo)|np.isclose(a,hi))):
            edge_points.append(np.linspace(a,b,density))
    if edge_points:
        points = np.vstack([points, *edge_points])
    points = np.vstack([points, *edges, probe_points(lo,hi,radius,True)])
    _, index = np.unique(np.round(points, 12), axis=0, return_index=True)
    return points[index]


def point_values(poly, points):
    # One small matrix multiply for linear and quadratic terms together.
    basis = np.column_stack([points, (points[:,:,None]*points[:,None,:]).reshape(-1,9)])
    coefficients = np.column_stack([poly.linear, poly.matrix.reshape(-1,9)])
    return poly.constant[:, None]+coefficients@basis.T


def batch_bisection(poly, thresholds, lo, hi, radius, exact_floor=None):
    if exact_floor is None:
        shape = (len(poly.constant),3)
        exact_floor = minimize_box(poly,np.broadcast_to(lo,shape),np.broadcast_to(hi,shape))[0]
    starts_good = poly.constant <= thresholds+1e-12
    has_crossing = exact_floor <= thresholds+1e-12
    left = np.zeros(len(thresholds))
    right = np.full(len(thresholds), radius)
    for _ in range(24):
        mid = .5*(left+right)
        value, _ = minimize_box(poly, np.maximum(lo, -mid[:,None]), np.minimum(hi, mid[:,None]))
        success = value <= thresholds+1e-12
        left = np.where(success,left,mid)
        right = np.where(success,mid,right)
    return np.where(starts_good,0.,np.where(has_crossing,right,np.inf))


def solve(poly, thresholds, lo, hi, radius, method):
    if method.startswith('exact'):
        shape = (len(poly.constant),3)
        values, selected = minimize_box(poly,np.broadcast_to(lo,shape),np.broadcast_to(hi,shape))
        if method == 'exact_bisection':
            critical = [batch_bisection(poly, t, lo, hi, radius, values) for t in thresholds]
        else:
            paths = RadiusPaths(lo,hi,radius)
            critical, _ = paths.critical_thresholds(poly, thresholds)
        return values, selected, np.stack(critical), 0
    if method in ('three','five'):
        points = probe_points(lo,hi,radius,method=='five')
    elif method.startswith('boundary'):
        points = mesh(lo,hi,radius,int(method[8:]),boundary_only=True)
    else:
        points = mesh(lo,hi,radius,int(method[4:]))
    shape = len(poly.constant)
    rows = np.arange(shape)
    if method.startswith(('rays', 'boundary')):
        nonzero = points[np.abs(points).max(axis=1)>1e-12]
        rays = nonzero/np.abs(nonzero).max(axis=1)[:,None]
        _, index = np.unique(np.round(rays,12),axis=0,return_index=True)
        rays = rays[index]
        stop = extent(rays,lo,hi)[None]
        ray_products = (rays[:,:,None]*rays[:,None,:]).reshape(-1,9)
        a = poly.matrix.reshape(-1,9)@ray_products.T
        b = poly.linear@rays.T
        t = np.divide(-b,2*a,out=np.broadcast_to(stop,a.shape).copy(),where=a>1e-12)
        t = np.clip(t,0.,stop)
        t = np.where((a*t+b)*t <= 0., t, 0.)
        val = poly.constant[:,None]+(a*t+b)*t
        ix = val.argmin(axis=1)
        witness = rays[ix]*t[rows,ix,None]
        critical = np.stack([first_crossing(a,b,(poly.constant-z)[:,None],0.,stop).min(axis=1)
                             for z in thresholds])
        return val[rows,ix], witness, critical, len(rays)

    value = point_values(poly, points)
    ix = value.argmin(axis=1)
    radii = np.abs(points).max(axis=1)[None, :]
    critical = np.stack([np.where(value<=t[:,None]+1e-12,radii,np.inf).min(axis=1) for t in thresholds])
    return value[rows,ix], points[ix], critical, len(points)


def cohort_polynomials(data, task):
    names, labels, groups = data['names'], data['y'], data['groups']
    ids, n_test, test_cells = cells_by_unit(labels,groups,data['scores'])
    source_ids, n_source, source_cells = cells_by_unit(data['source_y'],data['source_groups'],data['source_scores'])
    if task not in ('A','B') and np.intersect1d(source_ids,ids).size:
        raise ValueError('Outer participants overlap with source participants.')
    coefficients = []
    for n, cells in ((n_source,source_cells),(n_test,test_cells)):
        domain = Frontier(n[:,0]/n[:,1])
        lo, hi = source_domain(task)
        assert np.all(domain.lower<=lo+TOL) and np.all(domain.upper>=hi-TOL)
        polys = [domain.polynomial(b).mean() for b in cells]
        coefficients.append(Quadratic(*(np.concatenate([getattr(p,k) for p in polys],axis=0)
                                        for k in ('constant','linear','matrix'))))
    source, held = coefficients
    index = np.argsort(-source.constant, kind='stable')
    left,right = (np.array(v) for v in zip(*combinations(index,2)))

    def expand(p):
        return Quadratic(*(np.concatenate((v,v[left]-v[right]),axis=0)
                           for v in (p.constant,p.linear,p.matrix)))
    pairs = [(names[i],names[j]) for i,j in zip(left,right)]
    labels = [(name,'') for name in names]+pairs
    source_ok = source.constant>=.55
    qualified = np.r_[source_ok, source_ok[left]&source_ok[right]]
    return expand(source),expand(held),labels,len(names),qualified


def summarize(frame):
    report = []
    for (r, method, kind), group in frame.groupby(['radius','method','kind'],sort=False):
        for criterion in ('primary','secondary'):
            radii = group[f'radius_{criterion}'].to_numpy()
            ref = group[f'optimal_radius_{criterion}'].to_numpy()
            reached = np.isfinite(ref)
            both = reached & np.isfinite(radii)
            error = radii[both]-ref[both]
            report.append(dict(radius=r, method=method, kind=kind, criterion=criterion, cases=len(group),
                               reachable=int(reached.sum()), missed=int((reached & ~np.isfinite(radii)).sum()),
                               mean_radius_error=error.mean() if len(error) else np.nan,
                               median_radius_error=np.median(error) if len(error) else np.nan,
                               radius_error_p95=np.quantile(error,.95) if len(error) else np.nan,
                               worst_radius_error=error.max() if len(error) else np.nan,
                               mean_floor_error=group.source_floor_error.mean(),
                               worst_floor_error=group.source_floor_error.max()))
    return pd.DataFrame(report)


def run(scores, out):
    detail, runtime, witness_rows, selection = [], [], [], []
    for task in TASKS:
        low, high = source_domain(task)
        for path in sorted(scores.glob(f'{task}_*_predictions.npz')):
            fold = int(path.stem.split('_')[1])
            with np.load(path, allow_pickle=False) as data:
                src, held, names, n_models, qualified = cohort_polynomials(data,task)
            model = np.arange(len(names))<n_models
            thresholds = np.stack([np.where(model,src.constant-.02,0.),
                                   np.where(model,src.constant-.05,-.02)])
            for radius in RADII:
                lo, hi = clipped(low,high,radius)
                reference, _, critical, _ = solve(src,thresholds,lo,hi,radius,'exact_bisection')
                for method in METHODS:
                    elapsed = []
                    for _ in range(REPEATS):
                        start = perf_counter()
                        val, z, radii, nodes = solve(src,thresholds,lo,hi,radius,method)
                        elapsed.append(1000*(perf_counter()-start))
                    err = val-reference
                    assert np.all(err >= -TOL)
                    assert np.allclose(src.evaluate(z),val,atol=1e-9,rtol=0)
                    assert np.allclose(z.sum(1),0.,atol=1e-10,rtol=0)
                    assert ((z>=lo-TOL)&(z<=hi+TOL)).all()
                    if method=='exact_paths':
                        np.testing.assert_allclose(radii,critical,atol=1.05e-7,rtol=0)
                        paths = RadiusPaths(lo,hi,radius)
                        for threshold in thresholds:
                            rad,w = paths.critical(src,threshold)
                            checked = np.isfinite(rad)
                            assert (np.abs(w[checked]).max(1)<=rad[checked]+TOL).all()
                            assert (src.evaluate(w)[checked]<=threshold[checked]+TOL).all()
                    runtime.append(dict(task=task, fold=fold, radius=radius, method=method, objectives=len(val),
                                        samples=nodes, median_ms=np.median(elapsed), minimum_ms=min(elapsed)))
                    observed = held.evaluate(z)
                    lookup = np.flatnonzero(model & qualified)
                    if not len(lookup):
                        lookup = np.flatnonzero(model)
                    pick = lookup[val[lookup].argmax()]
                    selection.append(dict(task=task,fold=fold,radius=radius,method=method,model=names[pick][0],
                                          held_iid=held.constant[pick],held_witness=observed[pick]))
                    for i,(first,second) in enumerate(names):
                        detail.append(dict(task=task, fold=fold, radius=radius, model=first, other=second,
                                           kind='loss' if model[i] else 'ranking', method=method,
                                           source_qualified=bool(qualified[i]), source_iid=src.constant[i],
                                           source_witness=val[i],source_floor_error=err[i], held_iid=held.constant[i],
                                           held_witness=observed[i], radius_primary=radii[0,i],
                                           radius_secondary=radii[1,i],optimal_radius_primary=critical[0,i],
                                           optimal_radius_secondary=critical[1,i],
                                           early=z[i,0],center=z[i,1],late=z[i,2]))
                    if method=='exact_paths':
                        for crit,t in zip(('primary','secondary'),thresholds):
                            rr, points = paths.critical(src,t)
                            source_at_radius, held_at_radius = src.evaluate(points), held.evaluate(points)
                            for i in np.flatnonzero(np.isfinite(rr)):
                                witness_rows.append(dict(task=task,fold=fold,max_radius=radius,
                                    kind='loss' if model[i] else 'ranking',model=names[i][0],other=names[i][1],
                                    criterion=crit,radius=rr[i],threshold=t[i],source_at_radius=source_at_radius[i],
                                    held_at_radius=held_at_radius[i],
                                    early=points[i,0],center=points[i,1],late=points[i,2]))
            print(task,fold,'compared and verified',flush=True)
    detail = pd.DataFrame(detail)
    for name, table in (('case_results',detail),('radius_accuracy',summarize(detail)),
                        ('timing',pd.DataFrame(runtime)),('radius_witnesses',pd.DataFrame(witness_rows)),
                        ('model_choices',pd.DataFrame(selection))):
        table.to_csv(out/f'{name}.csv',index=False,float_format='%.12g')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, default=ROOT/'fusion')
    parser.add_argument('--out', type=Path, default=ROOT/'strong_coupling_baselines')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plan = dict(tasks=TASKS,radii=RADII,densities=GRID_SIZES,strong_ray_densities=RAY_SIZES,repeats=REPEATS,
                boundary_ray_densities=BOUNDARY_SIZES,
                
                blas_threads=os.getenv('OPENBLAS_NUM_THREADS'),numpy=np.__version__,
                source='Inner cross-fitted source scores; one common coupling per source outer fold.',
                confirmation='Freeze each selected minimum witness and assess it on the corresponding outer scores.',
                grid='Uniform early/center mesh, all polygon edges at the same density, vertices and five probes.',
                rays='On all distinct oriented rays of the mesh, optimize the quadratic and interpolate thresholds.',
                boundary_rays='Optimize continuously along the rays through an equally spaced boundary mesh and the five probes.',
                radius_thresholds={'loss': [.02,.05], 'ranking': [0.,-.02]},
                scoring='Empirical expected AUROC under the original unit class margins. Common balanced '
                        'feasibility domain for MCD/PhysioNet and 1/6 for P300.',
                time_scope='Wall time of all objectives in one fold: setup, all minima, and both critical radii. '
                           'Frozen scores and quadratic coefficient construction excluded for all methods.')
    (args.out/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    run(args.scores,args.out)


if __name__=='__main__':
    main()
