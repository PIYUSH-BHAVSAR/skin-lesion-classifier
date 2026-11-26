# Dataset Directory

Full image directories are excluded from this repository (combined size > 30 GB).

See **[docs/DATASETS.md](../docs/DATASETS.md)** for:
- Download links for all four datasets
- Exact class distributions and counts
- Where to place files after downloading
- Quick verification scripts

## Expected structure after download

```
dataset/
├── ISIC_2019_Training_Input/     # 25,331 JPEG images
├── ISIC_2019_Training_GroundTruth.csv
├── ISIC_2019_Training_Metadata.csv
├── ISIC_2019_Test_Input/         # 8,238 JPEG images
├── ISIC_2019_Test_GroundTruth.csv
├── ISIC_2019_Test_Metadata.csv
├── ddi/
│   ├── ddi_metadata.csv          # already in repo
│   └── *.png                     # 656 images — download separately
├── padufes/
│   ├── metadata.csv              # already in repo
│   └── images/                   # 2,298 PNG images — download separately
└── dermacon/
    ├── DATASET/                  # images — download separately
    └── METADATA/
```
