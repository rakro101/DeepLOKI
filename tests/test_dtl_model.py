import zipfile

import pandas as pd
import pytest
import pytorch_lightning as pl
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from dtl_model import DtlModel
from loki_datasets import LokiDataModule


def test_fit_and_test_report_metrics(project):
    data = LokiDataModule(batch_size=8, pred_data_path="img", ending=".png")
    model = DtlModel(
        input_shape=(3, 300, 300),
        num_classes=3,
        label_encoder=data.train.dataset.label_encoder,
        arch="resnet18",
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(
        model, DataLoader(data.train, batch_size=8), DataLoader(data.val, batch_size=8)
    )
    assert {"val/loss", "val/acc"} <= set(trainer.callback_metrics)

    trainer.test(model, DataLoader(data.test, batch_size=4), verbose=False)
    assert "test/acc" in trainer.callback_metrics
    predictions = project / "paper/runs/experiment_test_labels_predictions.csv"
    assert len(predictions.read_text().splitlines()) == 1 + len(data.test)


@pytest.mark.parametrize("numpy_module", ["numpy._core", "numpy.core"])
def test_checkpoint_with_label_encoder_loads(tmp_path, numpy_module):
    """Checkpoints written with numpy 1 refer to numpy.core, newer ones to numpy._core."""
    encoder = LabelEncoder().fit(pd.Series(["Calanus", "Bubble"]))
    saved, path = tmp_path / "saved.ckpt", tmp_path / "model.ckpt"
    torch.save({"hyper_parameters": {"label_encoder": encoder}}, saved)
    with zipfile.ZipFile(saved) as source, zipfile.ZipFile(path, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            if name.endswith("data.pkl"):
                assert b"numpy._core" in content
                content = content.replace(b"numpy._core", numpy_module.encode())
            target.writestr(name, content)

    loaded = torch.load(path)["hyper_parameters"]["label_encoder"]
    assert list(loaded.classes_) == ["Bubble", "Calanus"]
