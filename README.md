# NanoJeta

![NanoJeta screenshot](captura.png)

NanoJeta is a NanoVNA GUI for calibration, automated measurements and real-time monitoring:
- Built on top of the `pynanovna` project: https://github.com/PICC-Group/pynanovna
- A Streamlit app UI
- Command-line calibration utility
- Command-line S11 logger utility
- PyInstaller specs for packaging

It is focused on materials characterization and extraction of permittivity values. 

## Project Layout

- `nanojeta_app.py`: Main Streamlit application
- `nanojeta_launcher.py`: Packaged launcher entrypoint
- `nanojeta_calibrate_cli.py`: Guided calibration CLI
- `nanojeta_measure_cli.py`: Log-spaced S11 measurement CLI
- `Calibrations/`: Calibration files (`.cal`)
- `Measurements/`: Measurement outputs (`.csv`, `.dil`)

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

`pynanovna` is installed from PyPI via `requirements.txt`.

## Run The App

```bash
streamlit run nanojeta_app.py
```

## CLI Usage

Calibration CLI:

```bash
python nanojeta_calibrate_cli.py --f-start 1e6 --f-stop 3e7 --points 201 --mode one-port
```

Measurement CLI:

```bash
python nanojeta_measure_cli.py --f-start 1e6 --f-stop 3e7 --n-datapoint 201 --t-interval 1.0 --n-sweeps 10
```

Notes:
- Calibration outputs are normalized into `Calibrations/`.
- Measurement outputs are normalized into `Measurements/`.

## Packaging

Build bundled app:

```bash
pyinstaller pyinstaller_nanojeta.spec
```

Build launcher variant:

```bash
pyinstaller pyinstaller_launcher.spec
```

## License

This project is licensed under the MIT License. See `LICENSE`.

## Attribution

This program is based on the `pynanovna` repository:
https://github.com/PICC-Group/pynanovna

This project is associated with the Bilbao Liquid Crystals Group:
https://bilbaolc.github.io
