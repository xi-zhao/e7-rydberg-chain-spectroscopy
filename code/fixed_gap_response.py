"""Direct fixed-gap derivatives in the existing blockaded Rydberg model.

Reuses ryd.PeriodicChain; no matrix or eigenvector files are written. See
review/FIXED_GAP_PROTOCOL_2026-11-02.md for the predeclared sampling and gates.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import scipy
import scipy.sparse.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ryd import PeriodicChain

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
  'targets': [
    {'gap': 0.75, 'V_center': -1.5004479722090571, 'D_seed': -1.5467972009676663},
    {'gap': 0.90, 'V_center': -1.4460957479125154, 'D_seed': -1.5665797927777678},
  ],
  'lengths': [32, 36],
  'offsets': [0.0, -0.01, -0.005, 0.005, 0.01],
  'steps': [0.005, 0.01],
  'root_tolerance': 1e-10,
  'root_final_tolerance': 2e-9,
  'eigen_tolerance': 1e-12,
  'max_residual': 1e-8,
  'ncv': 28,
  'root_max_steps': 6,
  'wallclock_seconds': 1800,
}
R_E7 = np.array([1., 2 * np.cos(5 * np.pi / 18),
                  2 * np.cos(np.pi / 9), 2 * np.cos(np.pi / 18)])
C_FFPT = np.array([-1.28, -1.25, -2.03, -3.41])
S_FFPT = C_FFPT[1:] / R_E7[1:] - R_E7[1:] * C_FFPT[0]
RESPONSE_E7 = S_FFPT[1:] / S_FFPT[0]


def save_new_or_owned(path, value):
  """The caller checked that this task output was absent before starting."""
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + '.tmp')
  tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
  tmp.replace(path)


def max_rss_bytes():
  value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return int(value if sys.platform == 'darwin' else value * 1024)


class Solver:
  def __init__(self, L, seed=2302, deadline=None):
    self.L = L
    self.deadline = deadline
    started = time.monotonic()
    self.pc = PeriodicChain(L)
    self.basis_seconds = time.monotonic() - started
    self.rng = np.random.default_rng(seed + L)
    self.calls = 0
    self.diagonal = {}
    self.dimensions = {}
    for sector in (0, 1):
      _, keep = self.pc._off[sector]
      dD = -self.pc.B.occ[keep].astype(float)
      dV = np.zeros(keep.size)
      for distance in range(2, L // 2 + 1):
        dV += (2.0 / distance) ** 6 * self.pc.B.pairs[keep, distance]
      self.diagonal[sector] = np.column_stack([dD, dV])
      self.dimensions[str(sector)] = int(keep.size)

  def solve(self, D, V, counts=(5, 4), tol=None, ncv=None, dense=False):
    if self.deadline is not None and time.monotonic() > self.deadline:
      raise RuntimeError('Predeclared wall-clock budget exhausted')
    started = time.monotonic()
    tol = SETTINGS['eigen_tolerance'] if tol is None else tol
    ncv = SETTINGS['ncv'] if ncv is None else ncv
    states = {}
    for sector, count in enumerate(counts):
      H = self.pc.H(D, V, sector)
      if dense:
        eigenvalues, vectors = np.linalg.eigh(H.toarray())
        eigenvalues, vectors = eigenvalues[:count], vectors[:, :count]
      else:
        eigenvalues, vectors = sla.eigsh(
          H, k=count, which='SA', tol=tol,
          ncv=min(H.shape[0], max(ncv, 2 * count + 1)),
          v0=self.rng.normal(size=H.shape[0]), maxiter=12000)
        order = np.argsort(eigenvalues)
        eigenvalues, vectors = eigenvalues[order], vectors[:, order]
      residuals = np.linalg.norm(H @ vectors - vectors * eigenvalues[None, :], axis=0)
      orth_error = float(np.max(abs(np.einsum('ik,il->kl', vectors, vectors) - np.eye(count))))
      gradient = np.einsum('ij,ik,ij->jk', vectors, self.diagonal[sector], vectors)
      if not (np.all(np.isfinite(eigenvalues)) and np.all(np.isfinite(gradient))):
        raise RuntimeError('Nonfinite eigensystem')
      if max(residuals) > SETTINGS['max_residual'] or orth_error > 1e-9:
        raise RuntimeError(f'Eigensolver validation failed: {residuals}, {orth_error}')
      states[sector] = (eigenvalues, vectors, gradient, residuals, orth_error)
    self.calls += 1
    e0, v0, g0, res0, orth0 = states[0]
    ep, vp, gp, resp, orthp = states[1]
    m1 = ep[0] - e0[0]
    gap_gradient = gp[0] - g0[0]
    record = dict(D=float(D), V=float(V), m1=float(m1),
                  m1_gradient=gap_gradient.tolist(),
                  E_ground=float(e0[0]),
                  max_residual=float(max(max(res0), max(resp))),
                  max_orthogonality_error=max(orth0, orthp),
                  solve_seconds=time.monotonic() - started)
    if counts[0] >= 3 and counts[1] >= 2:
      masses = np.array([m1, e0[1] - e0[0], ep[1] - e0[0], e0[2] - e0[0]])
      derivatives = np.vstack([gap_gradient, g0[1] - g0[0], gp[1] - g0[0], g0[2] - g0[0]])
      ratios = masses / m1
      ratio_gradient = (derivatives - ratios[:, None] * gap_gradient[None, :]) / m1
      dD_dV = -gap_gradient[1] / gap_gradient[0]
      tangent = np.array([dD_dV, 1.])
      derivative = ratio_gradient @ tangent
      if abs(derivative[1]) < 1e-5:
        raise RuntimeError('Reference response dr2/dV too small')
      gs = v0[:, 0]
      number, _ = self.pc.ops(0)
      w0 = np.einsum('ij,i->j', v0[:, 1:], number * gs) ** 2 / self.L
      coefficient, target = self.pc.ops(1)
      op = np.zeros(vp.shape[0])
      mask = target >= 0
      np.add.at(op, target[mask], coefficient[mask] * gs[mask])
      wp = np.einsum('ij,i->j', vp, op) ** 2 / self.L
      record.update(
        masses=masses.tolist(), ratios=ratios.tolist(),
        b4=float(2 - ratios[3]), B4=float(2 * masses[0] - masses[3]),
        mass_gradient=derivatives.tolist(), ratio_gradient=ratio_gradient.tolist(),
        dD_dV=float(dD_dV), hf_ratio_derivative=derivative.tolist(),
        hf_response_ratios=(derivative[2:] / derivative[1]).tolist(),
        e0=(e0[1:] - e0[0]).tolist(), ep=(ep - e0[0]).tolist(),
        w0=w0.tolist(), wp=wp.tolist(),
        neighbor_spacings_even=np.diff(e0).tolist(),
        neighbor_spacings_odd=np.diff(ep).tolist())
    return record, (v0, vp)

  def fixed_gap(self, target, V, D_seed):
    D = float(D_seed)
    trace = []
    for iteration in range(SETTINGS['root_max_steps']):
      record, _ = self.solve(D, V, counts=(1, 1))
      error = record['m1'] - target
      trace.append(dict(iteration=iteration, D=D, m1=record['m1'],
                        error=error, derivative=record['m1_gradient'][0],
                        max_residual=record['max_residual']))
      if abs(error) < SETTINGS['root_tolerance']:
        full, vectors = self.solve(D, V)
        if abs(full['m1'] - target) > SETTINGS['root_final_tolerance']:
          raise RuntimeError('Fixed gap not reproduced by multistate solve')
        full.update(root_trace=trace, root_error=full['m1'] - target)
        return full, vectors
      slope = record['m1_gradient'][0]
      if abs(slope) < .1:
        raise RuntimeError('Ill-conditioned fixed-gap tuning')
      D -= float(np.clip(error / slope, -.03, .03))
    raise RuntimeError(f'Fixed-gap solve failed after {len(trace)} iterations')


def self_test():
  solver = Solver(12)
  D, V, step = -1.56, -1.435, 1e-5
  sparse, _ = solver.solve(D, V)
  dense, _ = solver.solve(D, V, dense=True)
  energy_error = float(np.max(abs(np.array(sparse['masses']) - dense['masses'])))
  derivative_errors = []
  for parameter in range(2):
    plus = [D, V]
    minus = [D, V]
    plus[parameter] += step
    minus[parameter] -= step
    a, _ = solver.solve(*plus, dense=True)
    b, _ = solver.solve(*minus, dense=True)
    finite = (np.array(a['masses']) - b['masses']) / (2 * step)
    derivative_errors.append(float(np.max(abs(finite - np.array(dense['mass_gradient'])[:, parameter]))))
  symmetry_errors = []
  operator_errors = []
  for sector in (0, 1):
    H = solver.pc.H(D, V, sector)
    antisym = H - H.T
    symmetry_errors.append(float(max(abs(antisym.data), default=0)))
    for parameter in range(2):
      plus, minus = [D, V], [D, V]
      plus[parameter] += step
      minus[parameter] -= step
      diag = ((solver.pc.H(*plus, sector) - solver.pc.H(*minus, sector)) / (2 * step)).diagonal()
      operator_errors.append(float(np.max(abs(diag - solver.diagonal[sector][:, parameter]))))
  target = dense['m1']
  response_checks = []
  for h in SETTINGS['steps']:
    minus, _ = solver.fixed_gap(target, V - h, D - h * dense['dD_dV'])
    plus, _ = solver.fixed_gap(target, V + h, D + h * dense['dD_dV'])
    diff = (np.array(plus['ratios']) - minus['ratios']) / (2 * h)
    responses = diff[2:] / diff[1]
    response_checks.append(dict(h=h, ratios=responses.tolist(),
                                relative_HF_error=(responses / dense['hf_response_ratios'] - 1).tolist()))
  assert energy_error < 1e-10
  assert max(derivative_errors) < 1e-7
  assert max(symmetry_errors) < 1e-12
  assert max(operator_errors) < 1e-8
  assert max(abs(np.array(response_checks[0]['relative_HF_error']))) < .01
  return dict(L=12, D=D, V=V, energy_error=energy_error,
              derivative_errors=derivative_errors, symmetry_errors=symmetry_errors,
              operator_errors=operator_errors, fixed_gap_checks=response_checks,
              passed=True)


def analyze_group(records):
  center = next(r for r in records if r['offset'] == 0)
  differences = []
  for h in SETTINGS['steps']:
    a = next(r for r in records if r['offset'] == -h)
    b = next(r for r in records if r['offset'] == h)
    derivative = (np.array(b['ratios']) - a['ratios']) / (2 * h)
    response = derivative[2:] / derivative[1]
    differences.append(dict(h=h, ratio_derivative=derivative.tolist(),
                            response_ratios=response.tolist(),
                            relative_HF_error=(response / center['hf_response_ratios'] - 1).tolist(),
                            B4_derivative=(b['B4'] - a['B4']) / (2 * h)))
  fine, coarse = [np.array(d['response_ratios']) for d in differences]
  step_change = abs(coarse / fine - 1)
  hf_error = abs(fine / center['hf_response_ratios'] - 1)
  return dict(L=center['L'], target=center['target'], center_D=center['D'], center_V=center['V'],
              hf_response_ratios=center['hf_response_ratios'],
              hf_ratio_derivative=center['hf_ratio_derivative'],
              differences=differences, relative_step_change=step_change.tolist(),
              relative_theory_deviation=(fine / RESPONSE_E7 - 1).tolist(),
              numerical_gate=bool(max(step_change) < .01 and max(hf_error) < .01),
              max_gap_error=max(abs(r['root_error']) for r in records),
              max_residual=max(r['max_residual'] for r in records),
              min_branch_overlap=min(min(r.get('branch_overlaps', [1.])) for r in records))


def run(output, lengths):
  if output.exists():
    raise FileExistsError(f'Refusing to overwrite existing result: {output}')
  started = time.monotonic()
  deadline = started + SETTINGS['wallclock_seconds']
  result = dict(status='running', settings=SETTINGS, requested_lengths=lengths,
                environment={'python': sys.version, 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'platform': platform.platform()},
                source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                               for name in ['ryd.py', 'masses.py', Path(__file__).name]},
                ffpt_response_ratios=RESPONSE_E7.tolist(), records=[], groups=[], checks={})
  try:
    result['checks']['small_dense'] = self_test()
    save_new_or_owned(output, result)
    print('Small-system checks passed', flush=True)
    for L in lengths:
      solver = Solver(L, deadline=deadline)
      print(f'L={L} basis {solver.dimensions}, {solver.basis_seconds:.2f}s', flush=True)
      for setting in SETTINGS['targets']:
        target, V0, Dseed = setting['gap'], setting['V_center'], setting['D_seed']
        center, reference = solver.fixed_gap(target, V0, Dseed)
        center.update(L=L, target=target, offset=0.)
        records = [center]
        result['records'].append(center)
        save_new_or_owned(output, result)
        print(f'L={L} gap={target:.2f} center D={center["D"]:.10f} HF={center["hf_response_ratios"]}', flush=True)
        for offset in SETTINGS['offsets'][1:]:
          record, vectors = solver.fixed_gap(target, V0 + offset, center['D'] + center['dD_dV'] * offset)
          overlap0 = np.einsum('ij,ij->j', reference[0], vectors[0]) ** 2
          overlapp = np.einsum('ij,ij->j', reference[1], vectors[1]) ** 2
          record.update(L=L, target=target, offset=offset,
                        branch_overlaps=[float(overlapp[0]), float(overlap0[1]),
                                         float(overlapp[1]), float(overlap0[2])])
          records.append(record)
          result['records'].append(record)
          save_new_or_owned(output, result)
          print(f'L={L} gap={target:.2f} dV={offset:+.3f} root={record["root_error"]:.1e} residual={record["max_residual"]:.1e}', flush=True)
        result['groups'].append(analyze_group(records))
        if L == 32 and target == .9:
          from masses import levels
          e0, w0, ep, wp = levels(solver.pc, center['D'], V0, n0=5, npi=4)
          comparison = dict(gap_error=float(max(np.max(abs(e0 - center['e0'])), np.max(abs(ep - center['ep'])))),
                            weight_error=float(max(np.max(abs(w0 - center['w0'])), np.max(abs(wp - center['wp'])))))
          assert comparison['gap_error'] < 1e-9 and comparison['weight_error'] < 1e-8
          result['checks']['original_levels_L32'] = comparison
        if L == 36 and target == .9:
          check, _ = solver.solve(center['D'], V0, counts=(6, 5), tol=2e-14, ncv=44)
          comparison = dict(gap_error=float(np.max(abs(np.array(check['masses']) - center['masses']))),
                            hf_response_error=float(np.max(abs(np.array(check['hf_response_ratios']) - center['hf_response_ratios']))),
                            max_residual=check['max_residual'])
          assert comparison['gap_error'] < 1e-9 and comparison['hf_response_error'] < 1e-7
          result['checks']['stricter_L36'] = comparison
        save_new_or_owned(output, result)
        del reference, vectors
      result.setdefault('timing_by_size', []).append(dict(L=L, basis_seconds=solver.basis_seconds,
                                                         solve_calls=solver.calls, max_rss_bytes=max_rss_bytes()))
      del solver
      gc.collect()
    result['status'] = 'completed'
  except Exception as error:
    result['status'] = 'failed'
    result['error'] = repr(error)
    raise
  finally:
    result['wall_seconds'] = time.monotonic() - started
    result['max_rss_bytes'] = max_rss_bytes()
    save_new_or_owned(output, result)
  print(f'Completed in {result["wall_seconds"]:.1f}s; peak RSS {result["max_rss_bytes"] / 2**30:.2f} GiB', flush=True)
  print(output, flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--lengths', default='32,36')
  parser.add_argument('--self-test', action='store_true')
  args = parser.parse_args()
  if args.self_test:
    if args.output.exists():
      raise FileExistsError(args.output)
    save_new_or_owned(args.output, self_test())
    print('Small-system validation passed:', args.output)
  else:
    run(args.output, [int(L) for L in args.lengths.split(',')])
