$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python scripts/prepare_data.py `
  --data-dir data --out-dir data `
  --n-classes 50 `
  --pattern "alzheimer|dementia|cognitive|frontotemporal|lewy|parkinson|huntington|amyloid|tauopathy|prion" `
  --exclude-pattern "wolff-parkinson-white|cutaneous|gingiva|lichen" `
  --samples-per-class 10 --obs-fraction 0.2 --min-obs 2 --max-obs 3 `
  --noise-rate 1.0 --obs-dropout 0.15
