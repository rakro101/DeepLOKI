import pytest
import torch
from conftest import LABELS
from torchvision import transforms

from loki_datasets import LokiDataModule


@pytest.fixture
def data(project):
    return LokiDataModule(batch_size=4, pred_data_path="img", ending=".png")


def test_only_training_images_are_augmented(data):
    assert data.train.dataset.img_transform is data.augmentation
    for split in (data.val, data.test, data.predict):
        assert split.dataset.img_transform is data.transform

    assert not torch.equal(data.train[0][0], data.train[0][0])
    assert torch.equal(data.val[0][0], data.val[0][0])


def test_train_and_val_do_not_overlap(data):
    assert len(data.train) == 24
    assert len(data.val) == 6
    assert not set(data.train.indices) & set(data.val.indices)


def test_augmentation_normalizes_last(data):
    # RandomAdjustSharpness clips to [0, 1], which destroys normalized images
    steps = data.augmentation.transforms
    assert isinstance(steps[-1], transforms.Normalize)
    assert sum(isinstance(step, transforms.Normalize) for step in steps) == 1


def test_labels_exclude_artefacts_and_test_cruise(data):
    assert list(data.train.dataset.label_encoder.classes_) == LABELS
