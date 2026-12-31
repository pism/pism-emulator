# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [PEP 440](https://www.python.org/dev/peps/pep-0440/)
and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.44.0]

### Added
- One emulator can be trained on many glaciers: `pism-train-emulator --glacier-dir DIR --target-template '.../{rgi_id}/.../obs_{rgi_id}.nc'` stacks every glacier's ice cells into one vector per ensemble member (`pism_emulator.glaciers.MultiGlacierDataset`). Members are matched by run id and a member that failed on any glacier is dropped on all of them; cells are weighted by area; a missing speed error is derived from `vx`/`vy` and their errors. Training writes `glacier_index.nc`, `members.csv` and per-glacier eigenglacier figures.
- `pism-evaluate-emulator-glaciers`: statistics (RMSE, MAE, bias, R², Pearson r, median relative error) of every emulator and their ensemble mean, for all glaciers and per glacier, per-member errors, per-glacier maps and a scatter plot.
- `--training-var` option of `pism-train-emulator`.
- `PISMInterpolatedDataset` masks ice-free cells with an ice mask from the target file (`target_mask_var`, default `landice`; cells where it is 0 are left out). Glacier observation files define the speed everywhere, so without this the single-glacier emulators trained on ice-free cells too (e.g. RGI2000-v7.0-C-01-03383: 68,328 cells instead of 12,926 ice cells). `pism-train-emulator`, `pism-evaluate-emulator` and `pism-sample-posterior-speed` take `--target-mask-var` (`none` disables it). Targets without the variable, such as the Greenland mosaics, are unchanged.

### Fixed
- `pism-train-emulator` computed the eigenglacier basis twice: `Trainer.fit(..., datamodule=dm)` calls `prepare_data()` again without arguments, which computed a second, unused basis with the default `q=10`. `PISMDataModule.prepare_data()` without arguments now keeps the basis it already has.
- Emulator training diverged on Apple's MPS backend for large grids (e.g. 1800 m Greenland, 650k cells). MPS float32 matrix products with an inner dimension above 2^15 can be 2-60 % wrong, and the backward pass of the eigenglacier projection `coeffs @ V_hat.T` is such a product. All emulators now reconstruct fields through `project_basis`, which on MPS computes that gradient as one batched product over blocks of 2^15 cells; other devices are unchanged.
- Package metadata declared two licenses: `license = {text = "GPL 3.0"}` and an Apache classifier, while `LICENSE` is the GPL v3. It is now the SPDX expression `GPL-3.0-or-later` with `license-files = ["LICENSE"]` and no license classifier, which also silences the setuptools deprecation warnings during `pip install`; the build needs `setuptools>=77`.

## [0.43.0]

### Added
- Sphinx documentation in `docs/` (same layout as pism-terra): getting started, the emulators, flow calibration with MALA, the PDD model, mass-loss calibration, the real-data sampler comparison, developer guides, the CLI and API reference, and release notes from this changelog. `.readthedocs.yaml` builds it on Read the Docs, and the `Docs` workflow checks it with warnings as errors.

### Changed
- :warning: The MALA samplers (`pism-sample-posterior-speed`, `pism-sample-posterior-pdd*`) take `--proposal {manifold,fixed,legacy}` (`MALASamplerModule(proposal=...)`), replacing `metric_mode`. The default, `manifold`, is simplified manifold MALA: the proposal has a Langevin drift, and the Metropolis-Hastings ratio uses the geometry at the proposal for the reverse move (one Hessian per step). The old sampler reused the metric of the current state in both directions although the metric is recomputed at every accepted state, so it was not reversible and its posteriors were slightly biased (on a 2-D test target the mean was off by about 6 Monte Carlo standard errors). Posterior samples therefore differ from earlier runs. `legacy` restores the old sampler and reproduces earlier chains draw for draw; `delayed_accept`, `hess_refresh > 1` and `--use-eig` only affect it (`--use-eig` with another proposal now warns).
- `--proposal fixed` computes the Hessian metric once per chain, at its starting point (the MAP), and keeps it: MALA with a constant preconditioner, which is exact and needs one gradient instead of one Hessian per step. This is the cheap variant of the simplification the original sampler intended (a reused Hessian makes the proposal symmetric); the original recomputed the Hessian at every accepted state, which is what made it biased.
- The `pism-sample-posterior-*` tools take `--h-max`, the largest step size the burn-in adaptation may reach (default 1.0, as before), and `--acc-target`, the acceptance rate the adaptation aims for. It defaults to 0.57 with `--proposal fixed` (on the 1800 m Greenland speed calibration this raised the effective sample size up to 1.7x for most parameters) and stays 0.25 otherwise: at 0.57 the `manifold` sampler had to shrink its step size to 0.03 and mixed far worse.
- The sampler metric is the exact `|H|` from an eigendecomposition (on Apple's MPS backend, which lacks `torch.linalg.eigh`, the small parameter-sized matrix is decomposed on the CPU). The 6-iteration Newton-Schulz square root of `H @ H` it replaces missed `Hpos @ Hinv = I` by 30 % (condition number 10) to 175 % (condition number 1e4).
- Eigenglacier caches are named and checked by a hash of the responses, the weights, `q`, `cutoff` and `svd_lowrank` (`svd_cache/eig_<hash>.pt`, `PISMDataModule.eig_cache_key`).
- `DNNEmulator` no longer takes `--norm`, which was ignored, and its `depth` fallback is 4 as on the command line. The emulators log their validation losses once per epoch.
- `pism-evaluate-emulator` and `pism_emulator.plotting` draw the observed and emulated speed fields with the `cmg.speed` colormap from [cmglaciology](https://pypi.org/project/cmglaciology/), which the environment files now install with pip (it is not on conda-forge).

- Python 3.12 or newer is required (`>=3.12,<3.14`), and ArviZ 1.x. The posterior files use ArviZ 1.x's data-tree API, which is not available for Python 3.11, where conda-forge resolves ArviZ 0.23 and the `pism-sample-posterior-*` tools failed while writing their output.

### Fixed
- `ReparametrizedMALASamplerModule` (`pism-sample-posterior-pdd-reparametrized*`) evaluated the likelihood at `phi_to_X(phi_to_X(phi))` instead of `phi_to_X(phi)`, so it sampled close to the prior. Results of earlier reparametrized runs are not valid and cannot be reproduced with `--proposal legacy`.
- `find_MAP` (LBFGS) accumulated gradients across closure calls, so MAP starting points could be wrong.
- The `lp` of every accepted draw was NaN; it is now the log posterior of each kept state.
- `pism-train-emulator` reused one eigenglacier cache (`svd_cache/svd.h5`) for every ensemble member, so members 1..N trained on member 0's Dirichlet weights; it also reused stale bases after changing `q`, `cutoff` or the data.
- The eigenglacier `cutoff` kept one mode fewer than needed and could keep none.
- The eigh eigenglacier path ignored `q` and could produce NaN from round-off negative eigenvalues; `LegacyPISMDataModule`'s eigh path raised `IndexError`.
- `pism-sample-posterior-speed` crashed after sampling whenever `--chains` > 1, while writing the ArviZ file (the prior was split across chains but given the posterior's draw coordinate), so the chains were lost. The `pism-sample-posterior-pdd*` tools failed an assertion when the chain count did not divide their 10,000 prior draws.
- `PISMDataModule` loaders crashed with `num_workers=0` (`persistent_workers` needs workers); `pin_memory` is used only with CUDA.

## [0.42.0]

### Changed
- `environment.yml` and `environment-cuda.yml` list every dependency from conda-forge and pin Python to `>=3.11,<3.14`; the `pip install -r requirements.txt` step is gone, which fixes h5py failing to build from source on Python 3.15. Install the package with `pip install -e . --no-deps`.
- `environment-cuda.yml` uses conda-forge's `pytorch-gpu` instead of the `pytorch`/`nvidia` channels, so pip no longer replaces the CUDA build of PyTorch.
- The version is now taken from git tags (`setuptools_scm`).
- CircleCI is replaced by GitHub Actions: tests, static analysis, changelog and label checks, and automatic tagging and GitHub releases from the `release` branch. Dependabot keeps the actions and `requirements.txt` up to date.

### Fixed
- `torchmetrics`, which the code imports, is now a declared dependency.
- The release tagging job no longer uses bump2version, which fails on Python 3.15 (the runners' `3.x`); it bumps the version with a shell script (`.github/scripts/next_version.sh`).

## [0.41.2]

- Thorough linting.
