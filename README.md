# Two-channel spectroscopy and convergence tests for light $E_7$ candidates in a blockaded Rydberg chain

Reproducibility code, archived numerical datasets, and figure scripts accompanying the manuscript:

> **Xi Zhao**, *"Two-channel spectroscopy and convergence tests for light $E_7$ candidates in a blockaded Rydberg chain"*  
> CAS Key Laboratory of Quantum Information, University of Science and Technology of China, Hefei 230026, China  
> ORCID: `0000-0003-2270-9566` · Preprint: https://www.alphaxiv.org/abs/2612.e7-rydberg-chain-spectroscopy

## Repository Layout
- `code/`: Sparse diagonalization, Lanczos spectroscopy (`ryd.py`), fixed-gap differential response (`fixed_gap_response.py`, `analyze_fixed_gap_response.py`), open-chain reflection/leakage scans (`openspec.py`, `openspec2.py`), figure builders (`fig_window.py`, `fig_spec.py`, `fig_size.py`), unit tests (`test_ryd.py`), and end-to-end verification audit (`audit_e7_benchmark_20261212.py`).
- `data/`: Archived periodic-grid ($L=28,32,36$), ray-scan, open-chain ($L=19,23,25,26,27,28$), fixed-gap response, and benchmark audit JSON datasets (`benchmark_audit_2026-12-12.json`).
- `figs/`: Publication figures (`fig1_window.pdf`, `fig2_spectra.pdf`, `fig3_size.pdf`) and their exported CSV source tables.

## Quick Verification
```bash
python3 code/test_ryd.py
python3 code/audit_e7_benchmark_20261212.py
```

## License
MIT License (`LICENSE`).
