# Frozen 200 / 150 Split Rationale (`split_rationale.md`)

## Objective
Create a deterministic, reproducible, leakage-free **200 development / 150 held-out test** split over the 350 labeled INV-CDIP documents (`salesforce/inv-cdip@80a7c2cfb6838f4a02d04257444b528837d6fda9`) **before** any OCR baseline, extraction experiment, model training, or threshold tuning.

Note on upstream naming: `test_set.txt` in `salesforce/inv-cdip` enumerates all 350 labeled documents. It is **not** this assignment's 150-document held-out test split.

## Non-Annotation Integrity
- **Zero annotation values inspected or loaded** during duplicate detection or split selection (`annotation_values_used: false`).
- **Zero model predictions used** (`model_predictions_used: false`).
- Input signals were strictly non-annotation metadata and rendered page-1 grayscale pixels:
  1. Exact PDF SHA256 hash.
  2. Exact rendered page-1 grayscale image SHA256 (72 DPI).
  3. 64-bit difference hash (`dHash64`) Hamming distance `<= 4`.
  4. Normalized 32×32 grayscale pixel Pearson correlation `>= 0.92`.
  5. Layout bucket: `(page_count_bucket, orientation, header_ink_density)`.
  6. Scan quality bucket: `(sharpness_gradient, contrast_std, ink_ratio, file_bytes)`.
  7. Vendor/source proxy bucket: PDF creator/producer + rounded page dimensions (or Bates ID 4-char collection suffix when creator is empty). **Explicit caveat:** this is a non-annotation proxy, not verified vendor identity.

## Duplicate & Near-Duplicate Grouping Results
- **Total documents**: 350
- **Unique clusters**: 339
- **Multi-document clusters kept intact**: 9 clusters (20 documents total; 11 pairwise edges, all visual near-duplicates with `dHash64` Hamming 1–4 and 32×32 pixel correlation 0.9414–0.9816; zero exact PDF SHA256 collisions):

| Cluster | Members | Max pair correlation | Min dHash Hamming |
|---|---|---|---|
| `grp_012` | `fklk0189`, `hgkk0189`, `jhlk0189` | 0.9816 | 3 |
| `grp_020` | `fqwm0045`, `gywm0045` | 0.9609 | 4 |
| `grp_088` | `hzgk0189`, `kthk0189` | 0.9491 | 4 |
| `grp_092` | `jhnk0189`, `lsnk0189` | 0.9765 | 3 |
| `grp_098` | `jlbh0038`, `rxbh0038`, `zxbh0038` | 0.9667 | 4 |
| `grp_121` | `ljbf0145`, `mjbf0145` | 0.9414 | 3 |
| `grp_133` | `lzfw0051`, `npdw0051` | 0.9496 | 4 |
| `grp_190` | `ntdm0045`, `qpgm0045` | 0.9443 | 2 |
| `grp_305` | `trvf0145`, `yrvf0145` | 0.9421 | 1 |

Every detected cluster shares the same 4-character UCSF collection suffix (`0189`, `0045`, `0038`, `0145`, `0051`), corroborating genuine visual near-duplicates / same-series scans.

Why not group strictly by vendor/Bates suffix? Grouping every document sharing a Bates suffix would produce large indivisible clusters and prevent exact 200/150 allocation while risking domain-shift distortion rather than true duplicate prevention. Instead, only exact/near-duplicate scans are clustered, and vendor/layout/scan-quality coverage is reported across both splits.

## Selection Algorithm & Seed
- **Algorithm**: `group_aware_stratified_greedy_v1`
- **Seed**: `20261223`
- **Procedure**: Sort clusters by descending size (preventing capacity overshoot on multi-doc clusters), then stratum `layout_group | scan_quality_group`, then seeded RNG tie-break. Assign each indivisible cluster to `dev` or `test` to match target `200/350` (`57.14%`) within each stratum while enforcing exact totals (`200` dev, `150` test).

## Resulting Coverage (Non-Annotation)

### Scan Quality
| Group | Dev (200) | Test (150) | Share in Dev |
|---|---|---|---|
| `standard_scan` | 127 | 103 | 55.2% |
| `low_contrast_or_degraded` | 62 | 44 | 58.5% |
| `heavy_ink_or_noisy` | 5 | 2 | 71.4% |
| `clean_sharp` | 6 | 1 | 85.7% |

### Page Count
| Pages | Dev (200) | Test (150) |
|---|---|---|
| 1 page | 161 | 115 |
| 2 pages | 14 | 21 |
| 3 pages | 8 | 5 |
| 4 pages | 7 | 3 |
| 5 pages | 6 | 2 |
| 6–13 pages | 4 (`6:1, 9:1, 13:2`) | 4 (`7:2, 8:1, 13:1`) |

### Layout Compromises
- Small rare strata (e.g., `clean_sharp` n=7, `two_pages__landscape__sparse_header` n=4, `single_page__landscape__dense_header` n=3, `two_pages__portrait__dense_header` n=3, `multi_3plus__portrait__dense_header` n=2, `multi_3plus__landscape__sparse_header` n=1) landed disproportionately in `dev` due to the greedy stratum target `200/350` favoring `dev` when deficit is >= 0 for small clusters (sizes 1–3).
- Consequently, `test` contains 5 of the 10 layout buckets (all major portrait single/two/multi-page buckets and portrait dense headers + single-page landscape sparse headers). Rare landscape/dense multi-page edge cases are noted explicitly as a split-balance limitation; **no post-hoc edits were made** to preserve frozen integrity.
- Vendor proxy diversity: `60` unique proxy groups in `dev`, `57` unique proxy groups in `test`.

## Manifest Checksums
- `data/splits/frozen_split_manifest.csv` SHA256: `18828882a5fe3ba50bacb5a694816d0ecdc8fea0c188ed1060af438e7cf22730`
- `data/splits/frozen_split_manifest.json` SHA256: `e1426aee864308bc697b6c1e8e94f3a9fd60ed7e295f457fd56463001f415c8e`
- Cross-boundary duplicate clusters: `0`
- Cross-boundary exact PDF SHA256: `0`
- Overlap: `0`

After committing this manifest, **no document may be moved between splits**.
