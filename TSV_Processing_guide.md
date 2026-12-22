# Processing EcoTaxa TSV Files with ZOOMIE

Quick guide for processing EcoTaxa TSV files to detect duplicate zooplankton images.
Disclaimer: PyZoomie will maybe not filter all dublicates. Check manually afterwards.
Beta Version - is still in validation.

## Basic Usage

```bash
# Process a TSV file
python process_tsv.py data/PS122-5_62-036/ecotaxa_PS122-5_62-036.tsv

# Or use default file (if configured)
python process_tsv.py
```

## What the Script Does

1. **Loads TSV file** - Reads EcoTaxa export with image parameters
2. **Parses filenames** - Extracts timestamp and position from LOKI filename format
3. **Detects duplicates** - Applies the same algorithm as the original PHP version
4. **Generates report** - Shows statistics and saves results to CSV

## Input File Format

The script expects EcoTaxa TSV files with these columns:
- `img_file_name` - LOKI format: `YYYYMMDD HHMMSS MMM ... XXXX YYYY.png`
- `object_area` - Area parameter
- `object_graymean` - Gray value
- `object_form` - Form parameter
- `object_convexity` - Convexity parameter
- `object_structure` - Structure parameter
- `object_kurtosis` - Kurtosis parameter
- `object_skewness` - Skewness parameter

## Output Files

### CSV Results File
Format: `[input_filename]_doubles_detected.csv`

Contains all images with:
- **Image** - Filename
- **State** - `real` (keep) or `double` (exclude)
- **Group_ID** - Which group of duplicates it belongs to
- **Timestamp** - Unix timestamp in milliseconds
- **PosX, PosY** - Position coordinates
- **All parameters** - Area, Gray, Form, Convex, Structure, Kurtosis, Skew

### Console Output

The script provides:
- Progress updates every 50 images
- Details of each group with duplicates
- Summary statistics:
  - Total images processed
  - Number of duplicates found
  - Percentage of duplicates
  - Group size distribution
  - Largest groups

## Example Results

From the test file `ecotaxa_PS122-5_62-036.tsv`:
- **1,758 images** processed
- **158 duplicates** found (9.0%)
- **116 groups** with duplicates
- Largest group: **7 images** of the same specimen

## Understanding the Results

### States
- **`real`** - The primary image to keep (one per group)
- **`double`** - Duplicate image to exclude

### Groups
Each group represents images of the same specimen:
- **Size 1**: No duplicates found (unique specimen)
- **Size 2+**: Duplicates detected (same specimen captured multiple times)

### Example Group
```
Group 881: (7 images)
├─ real:   20200915 052547 245 000000 0628 1772.png
├─ double: 20200915 052547 299 000000 0680 1776.png
├─ double: 20200915 052547 354 000000 0740 1776.png
├─ double: 20200915 052547 626 000000 1048 1780.png
├─ double: 20200915 052547 734 000000 1184 1780.png
├─ double: 20200915 052547 789 000000 1268 1784.png
└─ double: 20200915 052547 843 000000 1348 1784.png
```
All captured within 1 second, same specimen moving through the frame.

## Using the Results

### Filtering Doubles
To get only the "real" images (excluding duplicates):
```bash
# Extract real images only
grep ",real," ecotaxa_PS122-5_62-036_doubles_detected.csv > real_images_only.csv

# Count duplicates
grep ",double," ecotaxa_PS122-5_62-036_doubles_detected.csv | wc -l
```

### Importing Back to Database
If you need to import results into a database:
```python
import pandas as pd

# Load results
df = pd.read_csv('ecotaxa_PS122-5_62-036_doubles_detected.csv')

# Filter real images only
real_images = df[df['State'] == 'real']

# Get list of images to keep
images_to_keep = real_images['Image'].tolist()
```

## Adjusting Detection Thresholds

If you want to be more or less strict about detecting duplicates, edit the thresholds in `process_tsv.py`:

```python
class TSVDoubleDetector:
    # Detection thresholds
    AREA_THRESHOLD = 0.18  # 18% - increase to be less strict
    GRAY_THRESHOLD = 2     # Increase to be less strict
    FORM_THRESHOLD = 0.2   # 20% - increase to be less strict
    # ... etc
    TIME_WINDOW_MS = 1000  # Increase to check longer time window
```

### Effects of Threshold Changes:
- **More strict** (lower thresholds) = Fewer duplicates detected = More images kept
- **Less strict** (higher thresholds) = More duplicates detected = Fewer images kept

## Troubleshooting

### "Could not parse filename"
The script expects LOKI filename format:
```
YYYYMMDD HHMMSS MMM XXXXXX XXXX YYYY.png
Example: 20200915 052547 245 000000 0628 1772.png
```

### No duplicates found
This could mean:
- Images are all unique (good!)
- Thresholds are too strict
- Images don't have enough temporal overlap (increase TIME_WINDOW_MS)
- Missing or incorrect parameter values in TSV

### Too many duplicates found
This could mean:
- Thresholds are too loose (decrease them)
- Many similar specimens in the dataset (expected)

## Performance

Processing speed: ~200-500 images per second on typical hardware

The test file (1,758 images) processed in < 5 seconds.

## Credits
The Original Zoomie: https://github.com/fanatichuman/ZOOMIEv1.0
