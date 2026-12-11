from pathlib import Path
import numpy as np

project_root = Path(__file__).resolve().parents[2]
processed_dir = project_root / "data" / "processed"

X_flat = np.load(processed_dir / "X_flat.npy")  # Shape: (m, H * W)
X_2d = np.load(processed_dir / "X_2d.npy")      # Shape: (m, H, W)
y = np.load(processed_dir / "y_true.npy")       # Shape: (m,)

print(X_flat[0].shape)
print(X_2d[0].shape)
print(y[0].shape)