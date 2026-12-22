import matplotlib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

# plt.show() in the model's test step would otherwise open a window and block
matplotlib.use("Agg")

LABELS = ["Bubble", "Calanus", "Metridia longa"]
TRAIN_CSV = "update_allcruises_df_validated_5with_zoomie_20230727.csv"
TEST_CSV = "update_wo_artefacts_test_dataset_PS992_20230727_nicole.csv"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Working directory with a small image set in the layout the scripts expect."""
    for folder in ("img", "output", "paper/runs"):
        (tmp_path / folder).mkdir(parents=True)
    rng = np.random.default_rng(0)

    def rows(prefix, label_cruise):
        result = []
        for i, (label, cruise) in enumerate(label_cruise):
            name = f"{prefix}{i}.png"
            pixels = rng.integers(0, 255, (80, 100), dtype="uint8")
            Image.fromarray(pixels).save(tmp_path / "img" / name)
            result.append(
                {
                    "root_path": "img",
                    "img_file_name": name,
                    "label": label,
                    "object_cruise": cruise,
                    "count": 1,
                    "object_annotation_category": "",
                    "object_annotation_category_id": 0,
                }
            )
        return pd.DataFrame(result)

    train = [(label, "PS1") for label in LABELS * 10]
    left_out = [("Artefact", "PS1"), ("Only in test cruise", "PS99.2")]
    rows("train", train + left_out).to_csv(
        tmp_path / "output" / TRAIN_CSV, sep=";", index=False
    )
    rows("test", [(label, "PS99.2") for label in LABELS * 2]).to_csv(
        tmp_path / "output" / TEST_CSV, sep=";", index=False
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path
