"""Apply the predeclared fixed-gap response criteria to completed calculations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def analyze(source):
  raw = json.loads(source.read_text())
  if raw['status'] != 'completed':
    raise ValueError('Only a completed calculation can be assessed')
  records = raw['records']
  groups = raw['groups']
  expected = raw['ffpt_response_ratios']
  checks = []
  for group in groups:
    rows = [r for r in records if r['L'] == group['L'] and r['target'] == group['target']]
    assert len(rows) == 5
    assert {r['offset'] for r in rows} == {-.01, -.005, 0., .005, .01}
    center = next(r for r in rows if r['offset'] == 0.)
    # Reconstruct HF from the stored energy derivatives without reusing the
    # solver's ratio-gradient/tangent calculation.
    grads = np.array(center['mass_gradient'])
    dD = -grads[0, 1] / grads[0, 0]
    tangent_mass_derivative = grads[:, 1] + dD * grads[:, 0]
    hf_ratio_derivative = tangent_mass_derivative / center['m1']
    hf_response = hf_ratio_derivative[2:] / hf_ratio_derivative[1]
    assert np.max(abs(hf_response - center['hf_response_ratios'])) < 1e-10
    finite_responses = []
    for h in [.005, .01]:
      lo = next(r for r in rows if r['offset'] == -h)
      hi = next(r for r in rows if r['offset'] == h)
      ratio_difference = np.array(hi['masses']) / hi['m1'] - np.array(lo['masses']) / lo['m1']
      finite = ratio_difference[2:] / ratio_difference[1]
      assert np.max(abs(finite - next(x for x in group['differences'] if x['h'] == h)['response_ratios'])) < 1e-10
      finite_responses.append(finite)
    fine, coarse = finite_responses
    step_error = abs(coarse / fine - 1)
    hf_error = abs(fine / hf_response - 1)
    numerical = (max(step_error) < .01 and max(hf_error) < .01
                 and group['max_gap_error'] < 2e-9 and group['max_residual'] < 1e-8)
    # Center HF is an independent local prediction of four displaced points.
    # Its failure away from the center measures nonlinearity, not eigen errors.
    linear_predictions = []
    for row in rows:
      if row['offset'] == 0:
        continue
      predicted = np.array(center['ratios']) + row['offset'] * hf_ratio_derivative
      error = np.array(row['ratios']) - predicted
      linear_predictions.append(dict(offset=row['offset'], ratio_error=error.tolist(),
                                      largest_absolute_error=float(max(abs(error[1:])))))
    xi = 1.90 / (center['m1'] * np.sin(np.pi / 18))
    checks.append(dict(
      L=group['L'], gap=group['target'], center_D=center['D'], center_V=center['V'],
      fine_response=fine.tolist(), coarse_response=coarse.tolist(), hf_response=hf_response.tolist(),
      step_relative_error=step_error.tolist(), hf_relative_error=hf_error.tolist(),
      theory_relative_error=(fine / expected - 1).tolist(), numerical_gate=bool(numerical),
      center_ratios=center['ratios'], center_b4=center['b4'],
      center_weights={'A1': center['wp'][0], 'A2': center['w0'][0],
                      'A3': center['wp'][1], 'A4': center['w0'][1]},
      minimum_branch_overlap=group['min_branch_overlap'],
      ideal_muL_at_critical_velocity=group['L'] / xi,
      local_predictions=linear_predictions))
  size_checks = []
  gaps = sorted({g['gap'] for g in checks})
  for gap in gaps:
    by_L = {g['L']: g for g in checks if g['gap'] == gap}
    if 32 not in by_L or 36 not in by_L:
      continue
    a, b = by_L[32], by_L[36]
    drift = abs(np.array(a['fine_response']) / b['fine_response'] - 1)
    errors = abs(np.array(b['theory_relative_error']))
    size_checks.append(dict(gap=gap, relative_L32_L36_drift=drift.tolist(),
                           size_gate=bool(max(drift) < .03),
                           both_within_ten_percent_at_L36=bool(max(errors) <= .10)))
  trend = None
  if gaps == [.75, .9] and all(any(c['L'] == 36 and c['gap'] == g for c in checks) for g in gaps):
    low = next(c for c in checks if c['L'] == 36 and c['gap'] == .75)
    high = next(c for c in checks if c['L'] == 36 and c['gap'] == .9)
    low_err = abs(np.array(low['theory_relative_error']))
    high_err = abs(np.array(high['theory_relative_error']))
    low_size = next(c for c in size_checks if c['gap'] == .75)
    high_size = next(c for c in size_checks if c['gap'] == .9)
    trend = dict(
      error_reduction_when_gap_lowered=(high_err - low_err).tolist(),
      both_errors_improve=bool(np.all(low_err < high_err)),
      lower_gap_within_size_gate=low_size['size_gate'],
      size_drift_change=(np.array(low_size['relative_L32_L36_drift'])
                         - high_size['relative_L32_L36_drift']).tolist())
  all_numerical = all(c['numerical_gate'] for c in checks)
  return dict(
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    completed_points=len(records), ffpt_response_ratios=expected,
    numerical_gate=all_numerical, groups=checks, size_checks=size_checks,
    gap_trend=trend,
    maximum_eigen_residual=max(r['max_residual'] for r in records),
    maximum_gap_error=max(abs(r['root_error']) for r in records),
    independent_checks=raw['checks'], wall_seconds=raw['wall_seconds'],
    max_rss_bytes=raw['max_rss_bytes'],
    limitations=['Only two lengths; no controlled infinite-volume extrapolation.',
                 'Fixed energy gap does not fix velocity or irrelevant couplings.',
                 'FFPT baseline is a previous approximate TCSA result, not new theory.',
                 'Finite differences and HF probe the same ideal blockaded lattice model.'])


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('source', type=Path)
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(args.output)
  assessment = analyze(args.source)
  args.output.write_text(json.dumps(assessment, indent=2, allow_nan=False) + '\n')
  print('L gap R32 R42 step_error_max HF_error_max theory_error32 theory_error42')
  for g in assessment['groups']:
    print(g['L'], g['gap'], *[f'{v:.8f}' for v in g['fine_response']],
          f'{max(g["step_relative_error"]):.3e}', f'{max(g["hf_relative_error"]):.3e}',
          *[f'{v:.5%}' for v in g['theory_relative_error']])
  print('Size checks:', assessment['size_checks'])
  print('Gap trend:', assessment['gap_trend'])
  print('Numerical gate:', assessment['numerical_gate'])
  print('Wall seconds:', assessment['wall_seconds'])
  print('Peak RSS GiB:', assessment['max_rss_bytes'] / 2**30)
