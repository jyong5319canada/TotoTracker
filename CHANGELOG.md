# Changelog

All notable changes to the **Singapore Toto Quantitative Suite** are documented in this file.
This project follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

## [1.0.0] - 2026-12-19
### Added
- Three standalone offline quantitative prediction dashboards:
  - **Model 1 (`model1_random_ev.html`)**: Perfectly random 6/49 pari-mutuel anti-popularity EV optimizer & 6-ticket 18-ball covering wheel.
  - **Model 2A (`model2a_nonrandom_hitrate.html`)**: Regularized Boltzmann subset + popularity-hook hit-rate & fixed-prize maximizer with dedicated Additional-ball head and walk-forward backtest.
  - **Model 2B (`model2b_nonrandom_arbitrage.html`)**: Full EV arbitrage ($P_t / \hat{q}$) optimizer with 2D Pareto Frontier scatter plot and diversified 6-ticket portfolio.
- Unified dark-theme design system (`toto_shared_ui.py`) with top **At-a-Glance Predicted Numbers Spotlight** and exact asymmetric 9×6 Singapore Toto bet-slip visual.
- Live browser data sync (`toto_live_data.py`) supporting zero-dependency `.xlsx`/CSV upload, quick-add draw, `localStorage` cross-page sync, and HTTP auto-fetch of `PastData.xlsx`.
- Hybrid GitHub Pages & GitHub Actions auto-updater (`fetch_latest_draw.py`, `update_all.py`, `.github/workflows/update-toto.yml`).
