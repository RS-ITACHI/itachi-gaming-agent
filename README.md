# Itachi Generalist Gaming Agent (GGA)

**Team:** Itachi_rs  
**Builder:** Rhinkar Shah (`rhinkar.shah@iitgn.ac.in` · GitHub: `@RS-ITACHI`)  
**Competition:** Generalist Gaming Agent (Kaggle — \$50,000, `kernels_only=True`)

## Strategy
- **Brief-Aware Control Discovery**: Parses the game rules/controls brief to prioritize valid keys (`WASD`, `Arrow*`, `Space`, `Enter`).
- **Frame-Difference Motion Centroid Tracking**: Uses NumPy frame diffs to spot moving sprites/UI targets and focus clicks on active regions.
- **Stagnation Recovery**: Detects idle/title screens and performs a deterministic start-button click sweep.
- **Zero Internet / Offline Safe**: Self-contained Python compatible with `gga.protocol` (`Agent.step(obs, tools) -> Action`).

## Test Locally
```bash
pip install numpy pytest
python -m pytest -q
```
