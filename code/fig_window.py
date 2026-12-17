"""Display the stored finite-size gap-ratio scan; no phase or error-budget inference."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--export-tables', action='store_true', help='Also rewrite derived CSV tables.')
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / 'tools'))
from figure_style import BLUE, RED, GREEN, INK, MUTED as MU, apply_style, panel_label, save_figure
apply_style()
COLORS = {28: BLUE, 32: RED, 36: GREEN}
STYLES = {28: ':', 32: '--', 36: '-'}
E7 = np.array([2 * np.cos(5 * np.pi / 18), 2 * np.cos(np.pi / 9), 2 * np.cos(np.pi / 18)])
DC, VC = -1.5011, -1.6260
rows = [r for r in json.loads((ROOT / 'data/grid_L32.json').read_text()) if r]
deltas = np.array(sorted({r['D'] for r in rows}))
interactions = np.array(sorted({r['V'] for r in rows}))
errors = np.full((len(interactions), len(deltas)), np.nan)
grid_table = []
for row in rows:
  m1 = row['ep'][0]
  ratios = np.array([row['e0'][0], row['ep'][1], row['e0'][1]]) / m1
  error = 100 * np.max(np.abs(ratios / E7 - 1))
  shown = m1 * 32 >= 18 and row['e0'][0] >= 0.5 * m1
  grid_table.append([row['D'], row['V'], m1, *ratios, error, int(shown)])
  if shown:
    errors[np.searchsorted(interactions, row['V']), np.searchsorted(deltas, row['D'])] = error

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65),
                         gridspec_kw={'wspace': 0.64, 'width_ratios': [1, 1.14]})
a, b = axes
cmap = LinearSegmentedColormap.from_list('deviation', ['#cde2fb', '#6da7ec', '#256abf', '#0d366b'])
mesh = a.pcolormesh(deltas - DC, interactions - VC, errors, cmap=cmap,
                    vmin=0, vmax=12, shading='nearest')
a.contour(deltas - DC, interactions - VC, errors, levels=[3], colors=INK, linewidths=0.8)
a.plot(0, 0, marker='*', color='#eb6834', ms=8, mec=INK, mew=0.5, ls='none')
a.text(0.03, 0.03, 'TCI', color=INK, fontsize=7)
angle = np.deg2rad(110)
a.annotate('', xy=(0.4 * np.cos(angle), 0.4 * np.sin(angle)), xytext=(0, 0),
            arrowprops={'arrowstyle': '->', 'color': INK, 'lw': 0.8})
a.text(0.4 * np.cos(angle) - 0.02, 0.4 * np.sin(angle) + 0.02,
        r'$\theta=110^\circ$', fontsize=7, ha='right')
a.set_xlabel(r'$(\Delta-\Delta_c)/\Omega$')
a.set_ylabel(r'$(V_2-V_{2c})/\Omega$')
cb = fig.colorbar(mesh, ax=a, pad=0.02, extend='max')
cb.set_label(r'max gap-ratio deviation $\delta_{32}$ (%)', fontsize=7.5)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
panel_label(a, 'a', x=-0.23)

markers = ('o', 's', '^')
names = (r'$\widehat m_2$', r'$\widehat m_3$', r'$\widehat m_4$')
cut_table = []
for length, filename in [(28, 'thscan_L28'), (32, 'thscan_L32'), (36, 'line_L36')]:
  points = sorted([r for r in json.loads((ROOT / f'data/{filename}.json').read_text())
                   if r['th'] == 110], key=lambda r: r['t'])
  m1 = np.array([r['ep'][0] for r in points])
  ratios = np.array([[r['e0'][0], r['ep'][1], r['e0'][1]] for r in points]) / m1[:, None]
  deviations = 100 * (ratios / E7 - 1)
  for row, gap, ratios_row, deviations_row in zip(points, m1, ratios, deviations):
    cut_table.append([length, row['t'], gap, *ratios_row, *deviations_row])
  for i in range(3):
    b.plot(m1, deviations[:, i], marker=markers[i], ms=3.5, lw=1.0,
            ls=STYLES[length], color=COLORS[length], mec='white', mew=0.4,
            label=f'$L={length}$' if i == 0 else None)
b.axhspan(-3, 3, color='#f0efec', zorder=0)
b.axhline(0, color=MU, lw=0.6, ls='--')
b.set_xlabel(r'$\widehat m_1/\Omega$ (along $\theta=110^\circ$)')
b.set_ylabel('gap-ratio deviation from $E_7$ (%)')
b.set_ylim(-11, 6)
b.set_xlim(0.4, 1.35)
b.text(0.42, 3.3, r'$\pm3\%$', fontsize=7, color=MU, ha='left')
h1, labels = b.get_legend_handles_labels()
h2 = [Line2D([], [], marker=marker, color=MU, ls='none', ms=3.5) for marker in markers]
b.legend(h1 + h2, labels + list(names), fontsize=7.5, loc='lower right',
         ncol=2, columnspacing=1.0, handlelength=2.1)
panel_label(b, 'b', x=-0.20)
save_figure(fig, ROOT / 'figs/fig1_window.pdf')
plt.close(fig)
# Repainting defaults to read-only scientific inputs. Export tables only on request.
if args.export_tables:
  for filename, header, table in [
      ('fig1_grid.csv', ['Delta', 'V2', 'gap1', 'ratio2', 'ratio3', 'ratio4', 'max_error_percent', 'shown'], grid_table),
      ('fig1_cut.csv', ['L', 't', 'gap1', 'ratio2', 'ratio3', 'ratio4', 'error2_percent', 'error3_percent', 'error4_percent'], cut_table)]:
    with (ROOT / 'figs' / filename).open('w', newline='') as stream:
      writer = csv.writer(stream)
      writer.writerow(header)
      writer.writerows(table)
