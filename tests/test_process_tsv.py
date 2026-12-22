import csv

from process_tsv import TSVDoubleDetector

PARAMETERS = {
    "object_graymean": 50,
    "object_form": 0.5,
    "object_convexity": 0.9,
    "object_structure": 10,
    "object_kurtosis": 2,
    "object_skewness": 1.5,
}


def detect(tmp_path, rows):
    path = tmp_path / "export.tsv"
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    TSVDoubleDetector(str(path)).run()
    with open(tmp_path / "export_doubles_detected.csv", encoding="utf-8") as file:
        return [(row["Image"], row["State"]) for row in csv.DictReader(file)]


def test_similar_images_within_a_second_are_doubles(tmp_path):
    first = "folder/20200915 052547 245 000000 0628 1772.png"
    similar = "folder/20200915 052547 299 000000 0680 1776.png"
    later = "folder/20200915 052600 000 000000 0628 1772.png"
    rows = [
        {"img_file_name": name, "object_area": area, **PARAMETERS}
        for name, area in ((first, 1000), (similar, 1050), (later, 1050))
    ]
    assert detect(tmp_path, rows) == [
        (first, "real"),
        (similar, "double"),
        (later, "real"),
    ]


def test_format_with_separate_position_columns(tmp_path):
    rows = [
        {
            "object_id": f"20200915 052547 {milliseconds}",
            "object_posx": 628,
            "object_posy": 1772,
            "object_area": area,
            "object_mean": 50,
            "object_eccentricity": 0.5,
            "object_solidity": 0.9,
            "object_intden": 10,
            "object_range": 2,
            "object_elongation": 1.5,
        }
        for milliseconds, area in ((245, 1000), (299, 1050))
    ]
    assert [state for _, state in detect(tmp_path, rows)] == ["real", "double"]
