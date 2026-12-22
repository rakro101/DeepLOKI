#!/usr/bin/env python3
"""
ZOOMIE Double Detection for EcoTaxa TSV Files

Processes EcoTaxa TSV files directly without requiring a database.
Reads image data from TSV, applies double detection algorithm, and outputs results.
"""

import csv
import re
from datetime import datetime
from typing import List, Dict, Optional
import sys
from collections import defaultdict


class TSVDoubleDetector:
    """
    Processes EcoTaxa TSV files to detect duplicate zooplankton images.
    """

    # Detection thresholds
    AREA_THRESHOLD = 0.18
    GRAY_THRESHOLD = 2
    FORM_THRESHOLD = 0.2
    CONVEX_THRESHOLD = 0.2
    STRUCTURE_THRESHOLD = 0.2
    KURTOSIS_THRESHOLD = 0.2
    SKEW_THRESHOLD = 0.2
    POSITION_X_THRESHOLD = 125
    POSITION_Y_THRESHOLD = 125
    COMBINED_POSITION_THRESHOLD = 450
    TIME_WINDOW_MS = 1000

    def __init__(self, tsv_path: str):
        """Initialize with path to TSV file."""
        self.tsv_path = tsv_path
        self.images = []
        self.groups = []
        self.next_group_id = 1
        self.tsv_format = None  # Will be 'old' or 'new' after detection

    @staticmethod
    def parse_filename_timestamp(filename: str) -> Optional[float]:
        """
        Extract timestamp from LOKI filename format.
        Format: YYYYMMDD HHMMSS MMM ...
        Returns timestamp in milliseconds.
        """
        pattern = r"(\d{8})\s+(\d{6})\s+(\d{3})"
        match = re.match(pattern, filename)
        if match:
            date_str = match.group(1)
            time_str = match.group(2)
            milliseconds = int(match.group(3))

            dt = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")
            timestamp_ms = dt.timestamp() * 1000 + milliseconds
            return timestamp_ms
        return None

    @staticmethod
    def parse_filename_position(filename: str) -> tuple[Optional[int], Optional[int]]:
        """
        Extract position from LOKI filename format.
        Format: ... XXXX YYYY.png
        Returns (posx, posy).
        """
        pattern = r"(\d{4})\s+(\d{4})\."
        match = re.search(pattern, filename)
        if match:
            posx = int(match.group(1))
            posy = int(match.group(2))
            return posx, posy
        return None, None

    @staticmethod
    def safe_float(value) -> float:
        """Convert value to float safely."""
        if value is None or value == "":
            return 0.0
        try:
            return float(str(value).replace(",", "."))
        except (ValueError, AttributeError):
            return 0.0

    def load_tsv(self):
        """Load images from TSV file."""
        print(f"Loading TSV file: {self.tsv_path}")

        with open(self.tsv_path, "r", encoding="utf-8-sig") as f:
            # Read the file with tab delimiter
            reader = csv.DictReader(f, delimiter="\t")

            # Detect TSV format from first row
            first_row = next(reader, None)
            if first_row is None:
                print("Error: TSV file is empty")
                return

            # Check which format we have
            has_img_file_name = "img_file_name" in first_row
            has_object_posx = "object_posx" in first_row

            if has_img_file_name:
                self.tsv_format = "old"
                print("Detected format: OLD (img_file_name with embedded position)")
            elif has_object_posx:
                self.tsv_format = "new"
                print("Detected format: NEW (object_id with separate position columns)")
            else:
                print("Error: Cannot determine TSV format (missing required columns)")
                return

            # Process first row
            self._process_row(first_row)

            # Process remaining rows
            for row in reader:
                self._process_row(row)

        # Sort by timestamp for efficient processing
        self.images.sort(key=lambda x: x["timestamp"])

        print(f"Loaded {len(self.images)} images")
        if len(self.images) > 0:
            print(
                f"Time range: {self.images[0]['timestamp']:.0f} to {self.images[-1]['timestamp']:.0f}"
            )
        print()

    def _process_row(self, row: Dict):
        """Process a single TSV row and add to images list."""
        if self.tsv_format == "old":
            # OLD FORMAT: filename contains all info
            filename = row.get("img_file_name", "").strip('"')
            if not filename:
                return

            # Skip metadata rows (EcoTaxa format marker rows)
            if filename.startswith("[") and filename.endswith("]"):
                return

            # Strip folder prefix if present
            # Extract just the filename part for parsing
            filename_for_parsing = (
                filename.split("/")[-1] if "/" in filename else filename
            )

            # Check if separate position columns are available
            has_separate_pos = "object_posx" in row and "object_posy" in row

            if has_separate_pos:
                # Use separate position columns
                posx = int(self.safe_float(row.get("object_posx", "0")))
                posy = int(self.safe_float(row.get("object_posy", "0")))
            else:
                # Parse position from filename
                posx, posy = self.parse_filename_position(filename_for_parsing)

            # Parse timestamp from filename
            timestamp = self.parse_filename_timestamp(filename_for_parsing)

            if timestamp is None or posx is None:
                print(f"  Warning: Could not parse filename: {filename}")
                return

            # Extract image parameters from TSV
            # Try old column names first, fall back to new column names
            gray = self.safe_float(row.get("object_graymean", ""))
            if gray == 0.0:
                gray = self.safe_float(row.get("object_mean", ""))

            form = self.safe_float(row.get("object_form", ""))
            if form == 0.0:
                form = self.safe_float(row.get("object_eccentricity", "1.0"))

            convex = self.safe_float(row.get("object_convexity", ""))
            if convex == 0.0:
                convex = self.safe_float(row.get("object_solidity", "1.0"))

            structure = self.safe_float(row.get("object_structure", ""))
            if structure == 0.0:
                structure = self.safe_float(row.get("object_intden", "0"))

            kurtosis = self.safe_float(row.get("object_kurtosis", ""))
            if kurtosis == 0.0:
                kurtosis = self.safe_float(row.get("object_range", "0"))

            skew = self.safe_float(row.get("object_skewness", ""))
            if skew == 0.0:
                skew = self.safe_float(row.get("object_elongation", "1.0"))

            image = {
                "Image": filename,
                "timestamp": timestamp,
                "posx": posx,
                "posy": posy,
                "Area": self.safe_float(row.get("object_area", "")),
                "Gray": gray,
                "Form": form,
                "Convex": convex,
                "Structure": structure,
                "Kurtosis": kurtosis,
                "Skew": skew,
                "id": row.get("object_id", filename),
                "state": "real",
                "processed": False,
                "group_id": None,
                "real_image": None,
            }

        else:  # new format
            # NEW FORMAT: separate columns for everything
            filename = row.get("object_id", "").strip('"')
            if not filename:
                return

            # Get position from separate columns
            posx = int(self.safe_float(row.get("object_posx", "0")))
            posy = int(self.safe_float(row.get("object_posy", "0")))

            # Parse timestamp from filename (date/time part)
            timestamp_base = self.parse_filename_timestamp(filename)
            if timestamp_base is None:
                print(f"  Warning: Could not parse timestamp from: {filename}")
                return

            # Add milliseconds from separate column if available
            milliseconds = self.safe_float(row.get("object_milliseconds", "0"))

            # Note: The filename already includes milliseconds, so timestamp_base is complete
            # But if milliseconds column exists and differs, we could use it
            timestamp = timestamp_base

            # Map new column names to old format
            # For missing parameters, use available alternatives
            image = {
                "Image": filename,
                "timestamp": timestamp,
                "posx": posx,
                "posy": posy,
                "Area": self.safe_float(row.get("object_area", "")),
                "Gray": self.safe_float(
                    row.get("object_mean", "")
                ),  # mean instead of graymean
                "Form": self.safe_float(
                    row.get("object_eccentricity", "1.0")
                ),  # use eccentricity as form proxy
                "Convex": self.safe_float(
                    row.get("object_solidity", "1.0")
                ),  # solidity as convexity proxy
                "Structure": self.safe_float(
                    row.get("object_intden", "0")
                ),  # integrated density as structure proxy
                "Kurtosis": self.safe_float(
                    row.get("object_range", "0")
                ),  # range as kurtosis proxy
                "Skew": self.safe_float(
                    row.get("object_elongation", "1.0")
                ),  # elongation as skew proxy
                "id": filename,
                "state": "real",
                "processed": False,
                "group_id": None,
                "real_image": None,
            }

        self.images.append(image)

    def is_match(
        self, current: Dict, candidate: Dict, avg_pos_x: float, avg_pos_y: float
    ) -> bool:
        """Check if two images match based on all criteria."""
        # Calculate differences
        area_diff = abs(current["Area"] - candidate["Area"])
        form_diff = abs(current["Form"] - candidate["Form"])
        convex_diff = abs(current["Convex"] - candidate["Convex"])
        structure_diff = abs(current["Structure"] - candidate["Structure"])
        kurtosis_diff = abs(current["Kurtosis"] - candidate["Kurtosis"])
        skew_diff = abs(current["Skew"] - candidate["Skew"])
        pos_x_diff = abs(avg_pos_x - candidate["posx"])
        pos_y_diff = abs(avg_pos_y - candidate["posy"])
        gray_diff = abs(current["Gray"] - candidate["Gray"])

        # Calculate relative differences
        area_rel_diff = (
            (area_diff / current["Area"]) if current["Area"] > 0 else float("inf")
        )
        form_rel_diff = (
            (form_diff / current["Form"]) if current["Form"] > 0 else float("inf")
        )
        convex_rel_diff = (
            (convex_diff / current["Convex"]) if current["Convex"] > 0 else float("inf")
        )
        structure_rel_diff = (
            (structure_diff / current["Structure"])
            if current["Structure"] > 0
            else float("inf")
        )
        kurtosis_rel_diff = (
            (kurtosis_diff / current["Kurtosis"])
            if current["Kurtosis"] > 0
            else float("inf")
        )
        skew_rel_diff = (
            (skew_diff / current["Skew"]) if current["Skew"] > 0 else float("inf")
        )

        # Position check
        position_match = (
            pos_x_diff < self.POSITION_X_THRESHOLD
            or pos_y_diff < self.POSITION_Y_THRESHOLD
            or (pos_x_diff + pos_y_diff) < self.COMBINED_POSITION_THRESHOLD
        )

        # All criteria must be met
        return (
            area_rel_diff > 0
            and area_rel_diff < self.AREA_THRESHOLD
            and position_match
            and gray_diff < self.GRAY_THRESHOLD
            and form_rel_diff < self.FORM_THRESHOLD
            and convex_rel_diff < self.CONVEX_THRESHOLD
            and structure_rel_diff < self.STRUCTURE_THRESHOLD
            and kurtosis_rel_diff < self.KURTOSIS_THRESHOLD
            and skew_rel_diff < self.SKEW_THRESHOLD
        )

    def process_images(self):
        """Run the double detection algorithm on all images."""
        print("Starting double detection processing...")
        print(
            f"Thresholds: Area={self.AREA_THRESHOLD*100}%, Gray={self.GRAY_THRESHOLD}, "
            f"Others={self.FORM_THRESHOLD*100}%"
        )
        print(f"Time window: {self.TIME_WINDOW_MS}ms\n")

        total_processed = 0
        total_doubles = 0

        for i, current in enumerate(self.images):
            if current["processed"]:
                continue

            # Create new group for this image
            group_id = self.next_group_id
            self.next_group_id += 1

            current["processed"] = True
            current["state"] = "real"
            current["group_id"] = group_id

            group_members = [current]

            # Track running average position
            avg_pos_x = float(current["posx"])
            avg_pos_y = float(current["posy"])

            # Find matches within time window
            fetch_until = current["timestamp"] + self.TIME_WINDOW_MS
            matches_found = 0

            # Check subsequent images
            for candidate in self.images[i + 1 :]:
                if candidate["timestamp"] > fetch_until:
                    break

                if candidate["processed"] or candidate["state"] != "real":
                    continue

                if self.is_match(current, candidate, avg_pos_x, avg_pos_y):
                    # Update running average position
                    avg_pos_x = (avg_pos_x + candidate["posx"]) / 2
                    avg_pos_y = (avg_pos_y + candidate["posy"]) / 2

                    # Mark as double and link to the real image
                    candidate["state"] = "double"
                    candidate["processed"] = True
                    candidate["group_id"] = group_id
                    candidate["real_image"] = current["Image"]  # Link to primary image

                    group_members.append(candidate)
                    matches_found += 1

            if matches_found > 0:
                print(f"Group {group_id}: {current['Image']}")
                print(f"  Found {matches_found} duplicate(s)")
                for member in group_members[1:]:
                    print(f"    - {member['Image']}")

            self.groups.append(group_members)
            total_processed += 1
            total_doubles += matches_found

            if total_processed % 50 == 0:
                print(
                    f"Progress: {total_processed} images processed, {total_doubles} doubles found\n"
                )

        print(f"\n{'='*60}")
        print(f"Processing complete!")
        print(f"Total images: {len(self.images)}")
        print(f"Total groups created: {len(self.groups)}")
        print(f"Groups with duplicates: {sum(1 for g in self.groups if len(g) > 1)}")
        print(f"Total doubles found: {total_doubles}")
        print(f"{'='*60}")

    def save_results(self, output_path: str = None):
        """Save results to CSV file."""
        if output_path is None:
            output_path = self.tsv_path.replace(".tsv", "_doubles_detected.csv")

        print(f"\nSaving results to: {output_path}")

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Image",
                    "State",
                    "Group_ID",
                    "Real_Image",
                    "Timestamp",
                    "PosX",
                    "PosY",
                    "Area",
                    "Gray",
                    "Form",
                    "Convex",
                    "Structure",
                    "Kurtosis",
                    "Skew",
                ]
            )

            for image in self.images:
                writer.writerow(
                    [
                        image["Image"],
                        image["state"],
                        image["group_id"],
                        (
                            image["real_image"] if image["real_image"] else ""
                        ),  # Empty for 'real' images
                        image["timestamp"],
                        image["posx"],
                        image["posy"],
                        image["Area"],
                        image["Gray"],
                        image["Form"],
                        image["Convex"],
                        image["Structure"],
                        image["Kurtosis"],
                        image["Skew"],
                    ]
                )

        print(f"Results saved!")

    def print_summary_statistics(self):
        """Print summary statistics about the results."""
        print(f"\n{'='*60}")
        print("SUMMARY STATISTICS")
        print(f"{'='*60}")

        # Count by state
        real_count = sum(1 for img in self.images if img["state"] == "real")
        double_count = sum(1 for img in self.images if img["state"] == "double")

        print(f"Images marked as 'real': {real_count}")
        print(f"Images marked as 'double': {double_count}")
        print(
            f"Percentage of duplicates: {double_count/(len(self.images)+0.000001)*100:.1f}%"
        )

        # Group size statistics
        group_sizes = defaultdict(int)
        for group in self.groups:
            group_sizes[len(group)] += 1

        print(f"\nGroup size distribution:")
        for size in sorted(group_sizes.keys()):
            print(f"  Size {size}: {group_sizes[size]} groups")

        # Largest groups
        largest_groups = sorted(self.groups, key=len, reverse=True)[:5]
        if largest_groups and len(largest_groups[0]) > 1:
            print(f"\nLargest groups:")
            for i, group in enumerate(largest_groups[:5], 1):
                if len(group) <= 1:
                    break
                print(f"  {i}. Group {group[0]['group_id']}: {len(group)} images")
                print(f"     Primary: {group[0]['Image']}")

    def run(self, save_output: bool = True):
        """Run complete processing pipeline."""
        self.load_tsv()
        self.process_images()
        self.print_summary_statistics()

        if save_output:
            self.save_results()


def main():
    """Main entry point."""
    print("ZOOMIE Double Detection for EcoTaxa TSV Files")
    print("=" * 60)

    # Get TSV file path
    if len(sys.argv) > 1:
        tsv_path = sys.argv[1]
    else:
        tsv_path = "data/PS122-5_62-036/ecotaxa_PS122-5_62-036.tsv"

    print(f"Input file: {tsv_path}\n")

    # Create detector and run
    detector = TSVDoubleDetector(tsv_path)

    try:
        detector.run(save_output=True)
    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
