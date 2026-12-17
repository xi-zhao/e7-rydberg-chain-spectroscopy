#!/usr/bin/env python3
"""Rebuild finite-chain diagnostics from read-only samples and targeted ED.

Run with Python, NumPy, SciPy and Numba. Only the dated derived JSON is written.
Frequencies are in Omega unless marked MHz. All array indices are zero based.
"""
import hashlib
import json
import math
import os
from pathlib import Path

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import eigsh
from scipy.special import ndtr
from analyze_fixed_gap_response import analyze
from ryd import OpenChain, PeriodicChain

DATA = Path(__file__).resolve().parents[1] / "data"
OUTPUT = DATA / "benchmark_audit_2026-12-12.json"
R = 2 * np.cos(np.pi * np.array([5, 2, 1]) / 18)
B = 2 - R[-1]
D = -1.5011 + 0.2 * math.cos(math.radians(110))
V = -1.6260 + 0.2 * math.sin(math.radians(110))
TOL = 1e-8
INPUTS = {}


def read(name):
    path = DATA / (name + ".json")
    raw = path.read_bytes()
    INPUTS[path.name] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def metrics(row):
    m = row["ep"][0]
    ratios = np.array([row["e0"][0], row["ep"][1], row["e0"][1]]) / m
    errors = 100 * (ratios / R - 1)
    b = 2 - ratios[-1]
    return dict(gap=m, ratios=ratios.tolist(), errors_pct=errors.tolist(),
                delta_pct=float(max(abs(errors))), b4=b, excess_pct=100 * (b / B - 1))


def scans():
    grid = [dict(D=r["D"], V=r["V"], **metrics(r)) for r in read("grid_L32")]
    assert len({(r["D"], r["V"]) for r in grid}) == len(grid) == 441
    screened = [r for r in grid if 32*r["gap"] >= 18 and r["ratios"][0] >= .5]
    hits = [r for r in screened if r["delta_pct"] < 3]
    pair = [r for r in screened if max(map(abs, r["errors_pct"][:2])) < 3]
    grid_info = dict(
        total=len(grid), shown=len(screened), low_gap=sum(32*r["gap"] < 18 for r in grid),
        counts={str(t): sum(r["delta_pct"] < t for r in screened)
                for t in (1, 2, 2.5, 3, 4, 5)},
        gap_cut_counts={str(t): sum(r["delta_pct"] < 3 and 32*r["gap"] >= t
                                    and r["ratios"][0] >= .5 for r in grid)
                        for t in (18, 22, 28)},
        unscreened_hits=[r for r in grid if r["delta_pct"] < 3],
        pair_count=len(pair), threshold_count=sum(abs(r["ratios"][2]/2-1) < .03 for r in pair),
        closer_to_E7=int(sum(abs(r["ratios"][2]-R[2]) < abs(r["ratios"][2]-2) for r in pair)),
        hits=hits, best=min(screened, key=lambda r: r["delta_pct"]))
    rays = {}
    for L in (28, 32, 36):
        rows = read(("line" if L == 36 else "thscan") + f"_L{L}")
        rays[L] = {(r["th"], r["t"]): metrics(r) for r in rows}
        assert len(rays[L]) == len(rows)
    common = sorted(set.intersection(*(set(x) for x in rays.values())))
    joint = [p for p in common if all(x[p]["delta_pct"] < 3 for x in rays.values())]
    ray_hits = [dict(theta=p[0], t=p[1], **r) for p, r in rays[36].items() if r["delta_pct"] < 3]
    assert (len(screened), len(hits), len(common), len(joint), len(ray_hits)) == (326, 17, 16, 3, 7)
    return grid_info, dict(common=common, joint=joint, hits36=ray_hits, total36=len(rays[36]),
                           min180=min(r["delta_pct"] for p, r in rays[36].items() if p[0] == 180),
                           cut110={t: r for (th, t), r in rays[36].items() if th == 110}), rays


def size_checks(rays):
    series = {}
    for t in (.2, .3):
        rows = read(f"lscan_th110_t{t}")
        series[t] = []
        for row in rows:
            L, gap = row["L"], row["ep"][0]
            out = dict(L=L, gap=gap)
            for channel in ("0", "p"):
                visible = [dict(index=i, ratio=e/gap, weight=w)
                           for i, (e, w) in enumerate(zip(row["e"+channel], row["w"+channel], strict=True))
                           if w > 1e-8 and (channel == "p" or e/gap > .3)]
                out[channel] = sorted(visible, key=lambda x: x["ratio"])[:3]
            out["b4"] = 2 - out["0"][1]["ratio"]
            if L in rays:
                direct = rays[L][110, t]
                np.testing.assert_allclose([gap, out["0"][0]["ratio"], out["p"][1]["ratio"],
                                            out["0"][1]["ratio"]], [direct["gap"], *direct["ratios"]],
                                           rtol=0, atol=1e-8)
            series[t].append(out)
        assert [x["L"] for x in series[t]] == list(range(18, 37, 2))
    fits = []
    for start in range(22, 31, 2):
        lengths = np.arange(start, 37, 2)
        y = [r["b4"] for r in series[.2] if r["L"] >= start]

        def residual(p):
            return p[0] + p[1]*np.exp(-(lengths-start)/p[2]) - y

        fit = least_squares(residual, [.04, y[0]-.04, 6], bounds=([-np.inf, -np.inf, .01], np.inf),
                            gtol=1e-14, ftol=1e-14, xtol=1e-14)
        assert fit.success
        intercept, amplitude, ell = fit.x
        fits.append(dict(Lmin=start, dof=len(y)-3, b_inf=intercept, c=amplitude*np.exp(start/ell),
                         ell=ell, max_abs_residual=max(abs(fit.fun))))
    return series, fits


def solve(H, k):
    v0 = np.random.default_rng(712).standard_normal(H.shape[0])
    return eigsh(H, k=k, which="SA", tol=1e-12, v0=v0)


def periodic(chain, d, v, rmax=None):
    even, _ = solve(chain.H(d, v, 0, rmax=rmax), 6)
    odd, _ = solve(chain.H(d, v, 1, rmax=rmax), 4)
    return dict(e0=(even[1:]-even[0]).tolist(), ep=(odd-even[0]).tolist())


def periodic_checks(rays):
    cross = read("tci")[-1]
    cft, tails = {}, {}
    for L in (cross["L1"], cross["L2"]):
        chain = PeriodicChain(L)
        gaps = periodic(chain, cross["Dc"], cross["V2c"])
        cft[L] = dict(gaps=gaps, dimensions={
            k: (np.array(g)*L/(2*np.pi*cross["v"])).tolist() for k, g in gaps.items()})
        if L == 28:
            for rmax in (2, 3, 4, None):
                tails[rmax or "full"] = metrics(periodic(chain, D, V, rmax))
            np.testing.assert_allclose(tails["full"]["ratios"], rays[28][110, .2]["ratios"],
                                       rtol=0, atol=1e-8)
    x = cft[32]["dimensions"]
    np.testing.assert_allclose(x["ep"][:2] + x["e0"][:2], [.075, .875392, .198090, 1.180727],
                               rtol=0, atol=5e-7)
    return dict(crossing=cross, spectra=cft), tails


def unique_index(energies, value):
    hits = np.flatnonzero(abs(np.asarray(energies)-value) < TOL)
    if len(hits) != 1:
        raise ValueError(f"Ambiguous or missing line at {value}: {hits}")
    return int(hits[0])


def common_states(L):
    """Use the same eigenvectors for both probes and both envelopes on odd chains."""
    chain = OpenChain(L)
    H = chain.H(D, V)
    e, vec = solve(H, 22)
    j = np.arange(L)
    weights = {}
    for env, f in (("flat", np.ones(L)), ("taper", np.sin(np.pi*(j+1)/(L+1))**2)):
        for q, drive in (("u", f), ("s", f*(-1.)**j)):
            density = np.einsum("ij,j->i", chain.bits, drive)
            amp = np.einsum("ij,i->j", vec, density*vec[:, 0])
            weights[q+"_"+env] = amp**2 / np.sum(f**2)
    return e-e[0], weights


def open_lines(L):
    raw = read(f"open2_L{L}_th110_t0.2")
    np.testing.assert_allclose([raw["D"], raw["V"]], [D, V], rtol=0, atol=1e-14)
    if L % 2:
        gaps, weights = common_states(L)
    staggered = raw["s_taper"]
    first = int(np.argmax(staggered["w"]))
    scale = staggered["e"][first]

    def ranked(q, lo, hi):
        spec = raw[q+"_taper"]
        return sorted((i for i, e in enumerate(spec["e"]) if lo <= e/scale < hi),
                      key=lambda i: (-spec["w"][i], spec["e"][i]))

    low = ranked("u", 1.1, 1.5)
    picks = dict(A1=("s", first), A2=("u", low[0]),
                 A3=("s", ranked("s", 1.7, 2.1)[0]), A4=("u", ranked("u", 1.7, 2.1)[0]))
    if L in (19, 28):
        picks["A2_alternative"] = ("u", low[1])
    if L == 27:
        picks["satellite"] = ("s", ranked("s", 1.1, 1.5)[0])
    lines = {}
    for label, (q, idx) in picks.items():
        energy = raw[q+"_taper"]["e"][idx]
        other = "s" if q == "u" else "u"
        line = dict(channel=q, energy=energy, ratio=energy/scale,
                    basis="shared ED eigenvector" if L % 2 else "opposite reflection parities")
        if L % 2:
            state = unique_index(gaps, energy)
            line["ED_state"] = state
            line["ED_gap"] = round(float(gaps[state]), 10)
        for env in ("taper", "flat"):
            obs = {}
            for channel in ("s", "u"):
                if L % 2 == 0 and channel != q:
                    obs[channel] = dict(index=None, weight=0.)
                    continue
                key = channel+"_"+env
                spec = raw[key]
                i = unique_index(spec["e"], energy)
                w = spec["w"][i]
                obs[channel] = dict(index=i, weight=w, energy=spec["e"][i])
                if L % 2:
                    assert unique_index(gaps, spec["e"][i]) == state
                    assert abs(weights[key][state]-w) < 1e-9
                    obs[channel]["ED_weight"] = round(float(weights[key][state]), 11)
            obs["leakage_pct"] = 100 * obs[other]["weight"] / obs[q]["weight"]
            line[env] = obs
        lines[label] = line
    result = dict(lines=lines)
    if "A2_alternative" in lines:
        pair = sorted([lines["A2"], lines["A2_alternative"]], key=lambda x: x["energy"])
        result["doublet"] = dict(separation_MHz=5.5*(pair[1]["energy"]-pair[0]["energy"]))
        for env in ("taper", "flat"):
            w = [p[env]["u"]["weight"] for p in pair]
            result["doublet"][env+"_shares_pct"] = [100*x/sum(w) for x in w]
    return result, raw


def broadening(lines, raw, ref):
    """Pairwise Gaussian height and full-spectrum areas in a common band."""
    sigma = .05*ref
    width = 2*math.sqrt(2*math.log(2))*sigma
    a, b = (lines[k]["energy"] for k in ("A3", "A4"))
    mid = (a+b)/2
    lo, hi = mid-width/2, mid+width/2
    out = dict(separation_MHz=5.5*(b-a), FWHM_MHz=5.5*width, band=[lo, hi],
               center_pct=100*math.exp(-.5*((b-a)/sigma)**2))
    for env in ("taper", "flat"):
        norm = lines["A1"][env]["s"]["weight"]
        area = {}
        for q in ("s", "u"):
            spec = raw[q+"_"+env]
            e = np.asarray(spec["e"])
            fraction = ndtr((hi-e)/sigma)-ndtr((lo-e)/sigma)
            area[q] = np.sum(fraction*spec["w"])/norm
        out[env] = dict(band_area_over_A1=area)
    return out


def calibration():
    rows = {r["rel_dV2"]: metrics(r) for r in read("calib_th110_t0.2") if r["L"] == 36}
    base = rows[0.]
    shifts = np.array([r["errors_pct"] for r in rows.values()]) - base["errors_pct"]
    binding = [r["b4"] for r in rows.values()]
    return dict(max_shift_pp=np.max(abs(shifts), axis=0).tolist(),
                max_gap_change_pct=100*max(abs(r["gap"]/base["gap"]-1) for r in rows.values()),
                b4_range=[min(binding), max(binding)],
                blockade_scale_over_B4=1/(64*abs(V)*base["gap"]*base["b4"]))


def fixed_gap():
    # Reuse the existing HF/step comparison. Check input coefficients independently.
    source = DATA / "fixed_gap_response_2026-11-02.json"
    report = analyze(source)
    INPUTS[source.name] = report["source_sha256"]
    c = np.array([-1.28, -1.25, -2.03, -3.41])
    slopes = c[1:]/R - R*c[0]
    response = slopes[1:]/slopes[0]
    np.testing.assert_allclose(response, report["ffpt_response_ratios"], rtol=0, atol=1e-12)
    assert report["numerical_gate"] and report["completed_points"] == 20
    return dict(c=c.tolist(), slopes=slopes.tolist(), FFPT_response=response.tolist(),
                size_checks=report["size_checks"], groups=[
                    {k: g[k] for k in ("L", "gap", "center_V", "fine_response", "hf_response",
                                       "step_relative_error", "hf_relative_error", "theory_relative_error")}
                    for g in report["groups"]])


def main():
    grid, rays_info, rays = scans()
    series, fits = size_checks(rays)
    cft, tails = periodic_checks(rays)
    ref = rays[36][110, .2]["gap"]
    opened = {}
    for L in (19, 23, 26, 27, 28):
        result, raw = open_lines(L)
        if L in (27, 28):
            result["broadening"] = broadening(result["lines"], raw, ref)
        opened[L] = result
    excess = [x["excess_pct"] for x in grid["hits"]]
    grid["excess_range_pct"] = [min(excess), max(excess)]
    rays_info["min_excess_pct_36"] = min(x["excess_pct"] for x in rays_info["hits36"])
    cal, response = calibration(), fixed_gap()
    archive = dict(input_sha256=INPUTS, reference=dict(D=D, V=V, m_ref=ref, r=R.tolist(), ideal_b4=B),
                   calibration=cal, fixed_gap=response,
                   grid=grid, rays=rays_info, size_series=series, fits=fits, cft=cft, tail_L28=tails,
                   pairing_tolerance=TOL, open_chains=opened)
    OUTPUT.write_text(json.dumps(archive, indent=2, allow_nan=False)+"\n")
    print(f"grid {len(grid['hits'])}/{grid['shown']}/{grid['total']}, "
          f"b4 excess {min(excess):.2f} to {max(excess):.2f}%, "
          f"L36 {len(rays_info['hits36'])} hits, min {rays_info['min_excess_pct_36']:.2f}%")
    print(f"Rebuilt {OUTPUT.name} from {len(INPUTS)} files and targeted ED.")


if __name__ == "__main__":
    main()
