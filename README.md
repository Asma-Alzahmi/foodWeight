# Food Weight Estimation from a Single Image

An explainable computer-vision pipeline that estimates food weight from a single image using an ArUco marker, perspective correction, segmentation, calibrated shape models, density, and uncertainty.

## Technologies

- Python 3.11+
- OpenCV and NumPy
- SciPy, pandas, Matplotlib, and Pillow
- Streamlit
- pytest

![Demo](./demo.png)

## Install and run

1. Create and activate a virtual environment: `py -3.11 -m venv .venv` then `.\.venv\Scripts\Activate.ps1`.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Initialize and validate the dataset: `python scripts/initialize_dataset.py` and `python scripts/validate_dataset.py`.
4. Add your own images under `data/images/<food>/`.
5. Run tests with `python -m pytest`.
6. Launch the Streamlit interface with `streamlit run app/streamlit_app.py` when that entry point is available.

## Setup (PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/initialize_dataset.py
python scripts/validate_dataset.py
python -m pytest
```

Add your own images under `data/images/<food>/`; no images or research measurements are fabricated by this project. See `docs/` for the workflow.
