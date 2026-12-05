# Nutrition5k dataset

Data comes from the [official Nutrition5k repository and Google Cloud Storage bucket](https://github.com/google-research-datasets/Nutrition5k). The downloader selects metadata, splits, overhead RGB and raw depth using the object manifest. Use --resume to retry remaining downloads or --offline to validate manually copied files against a saved manifest.

For manual downloads, copy the listed objects from the official bucket to their relative paths under data/raw. Preserve the metadata, dish_ids and imagery/realsense_overhead directory structure. The log is data/raw/download.log. One official depth object has zero bytes. It passes object verification but fails image validation and is excluded from paired experiments.

Each dish CSV row contains a dish ID, five whole-plate values (energy, mass, fat, carbohydrates and protein), and a repeating block of seven ingredient fields (ID, name, grams, energy, fat, carbohydrates and protein). The parser derives num_ingrs from the record count. The official ingredients_metadata.csv is normalized to ingredient_metadata.csv.

Overhead RGB preserves the official Depth train/test boundary. Validation groups are selected from the official training split. The release lacks original incremental scan-group IDs for each plate. Groups are inferred from cafeteria, adjacent scan times and cumulative ingredients, so some related samples may be missed. The 100 most frequent training classes cover 90.8% of test ingredient annotations.

data/processed holds the snapshot used for the reported experiments. One RGB image was recovered later, giving data/processed_full slightly wider coverage. Both directories retain exclusions, long-form ingredient records, split tables and distribution plots. Interpret each experiment against its recorded split.
