# Third-party code

`HPCAgent-Bench/` is an unmodified, partial copy of [spcl/HPCAgent-Bench](https://github.com/spcl/HPCAgent-Bench) at commit `8cf7e4bc0ca71f30e0f3a0337cb9f81ab1afb0ff`, copied on 16 Dec 2026. AKOL uses its judge for all testing.

- **Copied:** the `hpcagent_bench` package, `docs/scoring.md` and `docs/anti_cheat.md`, `pyproject.toml`, `README.md`, `LICENSE` and `NOTICE`.
- **Left out:** every kernel except AKOL's nine, its other docs, its agent driver, experiments, tests and containers. The package imports `hpcagent-agent`, which installs from PyPI.
- **Why whole:** its grading modules import about 400 others, so a smaller selection would have meant changing the code.
- **License:** GPL-3.0-or-later. Keep `LICENSE`, `NOTICE` and the file headers. Put AKOL changes outside this folder.

`SHA256SUMS` lists every file. Check with `shasum -a 256 -c SHA256SUMS`.

Paper: Budanaz, Paleari, Copik, et al., Hoefler, "HPCAgent-Bench", arXiv:2610.20673.
