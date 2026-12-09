# Seven nonattacking queens on an n × n board

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24911089.svg)](https://doi.org/10.5281/zenodo.24911089)

Archived at Zenodo: [10.5281/zenodo.24911089](https://doi.org/10.5281/zenodo.24911089) always resolves to the latest
version. Version 1.0.2, [10.5281/zenodo.24991811](https://doi.org/10.5281/zenodo.24991811), revises the paper (background, a board figure, the period corollary and layout); code and
data are unchanged. Version 1.0.1, which first included the paper, is [10.5281/zenodo.24911623](https://doi.org/10.5281/zenodo.24911623); version 1.0.0 is [10.5281/zenodo.24911090](https://doi.org/10.5281/zenodo.24911090).

The paper itself is in [`paper/seven-queens-paper.pdf`](paper/seven-queens-paper.pdf).

## Check the result in a second

```
python3 checks/verify_result.py
```

This needs only Python 3 and checks, from the data files alone:
- D is the stated product of cyclotomic polynomials, of degree 197;
- P/D reproduces the engine's 3,360 coefficients exactly;
- a₇(1..20) agree with OEIS A178721, and a₇(0..9) with a direct backtracking count;
- each cyclotomic factor of D has a modular witness that it does not divide P.

The script does not check that the coefficients are the true counts beyond those directly counted: that is what
the method, the two engines and the paper establish.

## Contents

| Path | What it is |
|---|---|
| `paper/seven-queens-paper.pdf` | The paper. |
| `cpp/route_b_cpp_v3.cpp` | The main engine (C++17, GMP). It produced the published result. |
| `cpp/route_b_cpp_v4.cpp` | A later two-stage version of the same engine: the same symbolic stages, each denominator expanded once. About 33 times faster on q = 7, with identical coefficients. Its run carries the full arithmetic audit at the certified length. |
| `python/` | The independent second implementation in Python, with exact rational arithmetic and no cones. It shares no code with the C++ engines. `run_q7_python.py` is the driver; the other three files are its library. |
| `checks/verify_result.py` | The standalone check above. |
| `checks/check_q7_vs_oeis.py` | Compares coefficients with OEIS A178721 and Kotěšovec's recurrence, and repeats the final reduction in exact Python integers. |
| `checks/oeis_A178721.txt` | The OEIS entry A178721 (OEIS Foundation, CC BY-SA 4.0), saved for the checks. |
| `results/queens7.json` | The result: P, D, the cyclotomic exponents of D, the witnesses, and the reduced denominators for q = 2 … 6. |
| `results/a_q7_M3360.txt` | a₇(0..3359), one per line, from the production run. |
| `results/q7_rigorous_M3360.log` | The production run's log (v3, 8 threads, 13,272 s): bound, certified mode, reduction, witnesses. |
| `results/shard_q7_M3360_o0-694.txt` | The production run's shard file (coefficients modulo the CRT primes, all 694 orbits). |
| `results/exact_feasibility/` | A rerun at 450 terms deciding every flat in exact rational arithmetic: same 1,763,663 flats, identical coefficients. |
| `results/audit/` | A rerun at 450 terms with the arithmetic audit counters. |
| `results/v4_two_stage/` | The v4 run: 3,423 terms, certified mode, clean audit, identical coefficients and reduction. |
| `results/python_engine/` | The Python engine's merge log and result: the same P and D, its own bound (deg D_full = 2,683, 4,862 terms). |

## How the pieces map to the paper

- **Sections 3–5** (gap vectors, flats and Möbius weights, block generating functions):
  - flat enumeration and feasibility: `process_orbit` and `is_positive_feasible_exact` in the C++ engines, and
    `enumerate_positive_flats` in `python/phase2_route_b_prototype.py`;
  - cones for blocks of dimension at most 3: `primal_cone_biv_gf`, `emit_simplicial_open` and `emit_d3_fan`;
  - constant terms for all other blocks: `block_bivariate_gf` and `extract_ct_var`.
- **Section 6** (from G(x, y) to the counting series): `omega_ge0_and_eq0_in_t`, and the stream or finalize
  functions that assemble A(z).
- **Section 7** (certified denominator, coefficients, coprimality):
  - the D_full bound (Lemma 3), CRT and the tail-zero check: `finalize_and_report`;
  - the witnesses (Lemma 4): `find_modular_witness` in C++ and `find_modular_coprimality_witness` in Python.
- **Section 8** (computation and verification): the logs in `results/`.

## Build and run

Tested on macOS (Apple M4, 10 cores, 24 GB), Apple clang 17, GMP 6.3.0, Python 3.10 with NumPy 2.0.

```
# C++ (adjust the include and library paths to your GMP installation)
g++ -O3 -std=c++17 -pthread -I/opt/homebrew/include -L/opt/homebrew/lib cpp/route_b_cpp_v3.cpp -o route_b_cpp_v3 -lgmpxx -lgmp
g++ -O3 -std=c++17 -pthread -I/opt/homebrew/include -L/opt/homebrew/lib cpp/route_b_cpp_v4.cpp -o route_b_cpp_v4 -lgmpxx -lgmp

# v3: q, number of terms, threads. Writes a_q7_M3360.txt and a shard file in the current directory.
./route_b_cpp_v3 7 3360 8          # about 3.7 hours on 8 threads

# v4: Stage A (symbolic terms, spilled to disk), then Stage B (merge, bound, expansion, reduction).
./route_b_cpp_v4 stageA 7 8 A      # about 6 minutes on 8 threads; writes about 3.6 GB to A/
./route_b_cpp_v4 stageB B 3360 8 A # about 1 minute; chooses M from the bound (3,423 here)

# Python: computes every orbit in worker processes, then merges (from inside python/).
cd python
python3 run_q7_python.py run 2     # many hours; each worker can use about 10 GB; resumable
python3 run_q7_python.py merge     # reduces, then compares with results/a_q7_M3360.txt

# Smaller cases run in seconds, for example:
./route_b_cpp_v3 5 149 8
QUEENS_Q=5 python3 python/run_q7_python.py run 4 && QUEENS_Q=5 python3 python/run_q7_python.py merge
```

## Notes on these files

- **Versions.** The C++ v3 source is the version at the reference point of the computation, after the production
  run. Two later changes:
  - Feasibility of flats became exact. The production run decided it in floating point with an exact fallback; the
    `results/exact_feasibility/` rerun with exact feasibility gave the same flats and identical coefficients.
  - The arithmetic audit counters were added. The production log has no audit line; the audit reruns
    (`results/audit/` and the v4 run at full length) are clean.
- **Edits made for publication.**
  - Comments only in the C++ files. An old comment said cones were used up to dimension 8 with a regular
    triangulation; the code has always used cones only up to dimension 3. The corrected comments are marked
    "Publication note". An unused triangulation routine is left in place and marked.
  - One file path in `python/run_q7_python.py`, so that `merge` finds `results/a_q7_M3360.txt`.
  - No code logic was changed.
- **Not included.** The Python engine's per-orbit shards (about 6 GB; `run` regenerates them) and the v4 spill files
  (about 4 GB).

## License and citation

Code: MIT License (see `LICENSE`). Data files: the results are released under CC BY 4.0. `checks/oeis_A178721.txt`
is from the OEIS (CC BY-SA 4.0). The paper in `paper/` is © 2026 Bill Parker; it is included so the archive is self-contained.

If you use this, please cite the paper and this archive (see `CITATION.cff`).

The software was developed with substantial assistance from Claude, an AI system by Anthropic. The author reviewed
the work and takes responsibility for it.
