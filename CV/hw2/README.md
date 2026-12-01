# Camera Calibration

Linear Zhang calibration using NumPy; no distortion estimation or nonlinear optimization.


Python 3.9+.

```bash
pip install numpy opencv-python
python calibrate.py
```

- `figs/`: 25 original chessboard images (31 × 23 inner corners).
- `results/corners/`: detected coordinates and visualizations (green: used for calibration; orange: evaluation only).
- `results/intrinsics.txt`: intrinsics and overall RMSE.
- `results/reprojection_errors.csv`: per-image RMSE.
- `results/reprojection_errors_overview.png/pdf`: included summary plot 

