"""Size dependence of the A4 binding and of spectral weights from stored periodic spectra; no new ED."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--export-tables', action='store_true', help='Also rewrite derived CSV tables.')
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / 'tools'))
from figure_style import BLUE as BL, ORANGE as OR, INK, MUTED as MU, apply_style, panel_label, save_figure
apply_style()
GR = '#166B3B'  # All-pairs CVD/contrast checked with the blue/orange probe pair.
B_E7 = 2 - 2 * np.cos(np.pi / 18)


def lines(row):
  m1 = row['ep'][0]
  even = [(e / m1, w) for e, w in zip(row['e0'], row['w0']) if e / m1 > 0.3 and w > 1e-8]
  odd = [(e / m1, w) for e, w in zip(row['ep'], row['wp']) if w > 1e-8]
  return m1, even, odd


fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 3.15), sharex=True, gridspec_kw={'hspace': 0.22})
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
table = []
for t, color, marker in ((0.2, BL, 'o'), (0.3, OR, 's')):
  rows = json.loads((ROOT / f'data/lscan_th110_t{t}.json').read_text())
  sizes, binding = [], []
  for row in rows:
    m1, even, odd = lines(row)
    sizes.append(row['L'])
    binding.append(2 - even[1][0])
    if t == 0.2:
      table.append([row['L'], m1, 2 - even[1][0], odd[0][1], even[0][1], odd[1][1], even[1][1],
                    even[2][0], even[2][1], odd[2][0], odd[2][1]])
  a.plot(sizes, binding, marker=marker, ms=3.5, lw=1.0, color=color, mec='white', mew=0.4,
         label=f'$t={t}$')
a.axhline(B_E7, color=MU, lw=0.7, ls='--')
a.text(18.3, B_E7 * 1.06, r'$E_7$: $2-2\cos(\pi/18)$', fontsize=7, color=MU, ha='left', va='bottom')
a.set_yscale('log')
a.set_ylim(0.025, 0.2)
a.yaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2]))
a.yaxis.set_minor_locator(NullLocator())
a.yaxis.set_major_formatter(ScalarFormatter())
a.set_ylabel(r'$(2\widehat m_1-\widehat m_4)/\widehat m_1$')
a.legend(frameon=False, fontsize=7, loc='upper right')
panel_label(a, 'a', x=-0.23)

data = np.array(table)
ref = data[-1]
series = [(3, '$A_1$', OR, '-', 'o'), (5, '$A_3$', OR, '--', '^'),
          (4, '$A_2$', BL, '-', 's'), (6, '$A_4$', BL, '--', 'v'),
          (8, 'next visible (+)', GR, ':', 'D'), (10, 'next visible (−)', MU, ':', 'P')]
for col, label, color, ls, marker in series:
  keep = data[:, 0] >= (24 if col >= 8 else 0)
  b.plot(data[keep, 0], data[keep, col] / ref[col], marker=marker, ms=3, lw=1.0, ls=ls,
         color=color, mec='white', mew=0.3, label=label)
lref = np.arange(24, 37)
b.plot(lref, 36 / lref, color=MU, lw=0.6, ls='-', alpha=0.6)
b.text(24.0, 36 / 24 * 0.86, r'$\propto 1/L$', fontsize=6.5, color=MU)
b.set_yscale('log')
b.set_ylim(0.45, 3.0)
b.yaxis.set_major_locator(FixedLocator([0.5, 0.8, 1, 1.5, 2, 3]))
b.yaxis.set_minor_locator(NullLocator())
b.yaxis.set_major_formatter(ScalarFormatter())
b.set_xlabel('$L$')
b.set_xticks([18, 24, 30, 36])
a.set_xlim(17, 37)
b.set_ylabel(r'$w(L)/w(36)$')
b.legend(fontsize=7, loc='lower left', ncol=3, handlelength=1.65,
         columnspacing=0.7, borderaxespad=0.2)
panel_label(b, 'b', x=-0.23)
save_figure(fig, ROOT / 'figs/fig3_size.pdf')
plt.close(fig)
if args.export_tables:
  with (ROOT / 'figs/fig3_size.csv').open('w', newline='') as stream:
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['L', 'gap1', 'B4_over_m1', 'w_A1', 'w_A2', 'w_A3', 'w_A4',
                     'even_next_visible_E_over_m1', 'even_next_visible_w', 'odd_next_visible_E_over_m1', 'odd_next_visible_w'])
    writer.writerows(table)
