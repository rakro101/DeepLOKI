import pandas as pd

from sort_img_and_save import copy_to_folder, create_folders, folder_name


def test_low_confidence_goes_to_unknown_folder():
    assert folder_name(0.51, "Calanus", 0.5) == "Calanus"
    assert folder_name(0.5, "Calanus", 0.5) == "Unknow"


def test_images_are_copied_into_class_folders(tmp_path):
    source = tmp_path / "haul" / "image.bmp"
    source.parent.mkdir()
    source.write_bytes(b"pixels")
    target = str(tmp_path / "sorted")
    results = pd.DataFrame(
        {
            "file_names": [str(source)],
            "preds": ["Calanus"],
            "confis": [0.2],
            "folder": ["Unknow"],
        }
    )

    create_folders(results, target)
    copy_to_folder(results, target)

    assert (tmp_path / "sorted/Unknow/image.png").read_bytes() == b"pixels"
    assert source.exists()
