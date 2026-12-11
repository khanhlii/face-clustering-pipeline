from pathlib import Path
import re
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def extract_label(filename: str) -> int:
    """Extract the first numeric ID from a filename as the label (e.g., 'subject01.happy' -> 1)."""
    match = re.search(r"(\d+)", filename)
    return int(match.group(1)) if match else -1


def load_and_normalize_images(
    raw_dir: Path,
    image_size: tuple[int, int] = (64, 64),
    normalize_lighting: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read all valid images in raw_dir, normalize, and flatten them into feature matrix X."""
    X_flat = []
    X_2d = []
    y = []
    filenames = []

    for file_path in sorted(raw_dir.rglob("*")):
        if not file_path.is_file() or file_path.name.startswith("."):
            continue

        try:
            with Image.open(file_path) as img:
                gray_img = img.convert("L").resize(image_size, Image.Resampling.BILINEAR)
                arr = np.asarray(gray_img, dtype=np.float32) / 255.0
        except UnidentifiedImageError:
            # Skip non-image files (txt, csv, md, etc.)
            continue

        # Per-image Z-score normalization to reduce sensitivity to lighting variations
        if normalize_lighting:
            std = arr.std()
            if std > 1e-8:
                arr = (arr - arr.mean()) / std

        X_flat.append(arr.flatten())
        X_2d.append(arr)
        y.append(extract_label(file_path.name))
        filenames.append(file_path.name)

    if not X_flat:
        raise ValueError(f"No valid image files found in '{raw_dir}'.")

    X_flat = np.vstack(X_flat)
    X_2d = np.stack(X_2d, axis=0)
    y = np.array(y, dtype=np.int32)
    return X_flat, X_2d, y, filenames


def run_preprocessing(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    image_size: tuple[int, int] = (64, 64),
) -> None:
    """Run preprocessing with project-relative default paths."""
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = raw_dir or project_root / "data" / "raw"
    processed_dir = processed_dir or project_root / "data" / "processed"

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {raw_dir}")

    processed_dir.mkdir(parents=True, exist_ok=True)

    X_flat, X_2d, y, _ = load_and_normalize_images(raw_dir, image_size=image_size)

    np.save(processed_dir / "X_flat.npy", X_flat)
    np.save(processed_dir / "X_2d.npy", X_2d)
    np.save(processed_dir / "y_true.npy", y)

if __name__ == "__main__":
    run_preprocessing()