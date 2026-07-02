#!/usr/bin/env python3
"""Streamlit frontend for NanoVNA calibration and S11 logging."""

from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


LIGHT_SPEED_M_S = 299_792_458.0
EPSILON_0_F_PER_M = 8.854187817e-12
CALIBRATIONS_DIR = Path("Calibrations")
MEASUREMENTS_DIR = Path("Measurements")


APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background:
      radial-gradient(1200px 500px at 5% -10%, rgba(255, 196, 0, 0.15), transparent),
      radial-gradient(900px 500px at 100% 0%, rgba(17, 115, 210, 0.14), transparent),
      linear-gradient(180deg, #f7f7f2 0%, #ece9df 100%);
}

h1, h2, h3 {
    letter-spacing: 0.01em;
}

.block-card {
    border: 1px solid rgba(0,0,0,0.12);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    background: rgba(255,255,255,0.85);
    backdrop-filter: blur(3px);
}

.metric-strip {
    border-left: 4px solid #1173d2;
    padding-left: 0.8rem;
}

.code-note {
    font-family: 'IBM Plex Mono', monospace;
    background: #fff;
    border: 1px solid #ddd;
    padding: 0.6rem;
    border-radius: 8px;
}
</style>
"""


def init_state():
    defaults = {
        "vna": None,
        "connected": False,
        "cal_active": False,
        "cal_steps": [],
        "cal_step_idx": 0,
        "cal_sweeps": 10,
        "active_cal_sweeps": 10,
        "last_output_path": "",
        "status_message": "",
        "status_type": "info",
        "stop_measurement_requested": False,
        "measurement_running": False,
        "start_measurement_requested": False,
        "calibration_enabled": False,
        "calibration_file": "",
        "last_live_freqs": None,
        "last_live_s11": None,
        "last_live_total_sweeps": 0,
        "last_live_sweep_idx": -1,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def ensure_data_folders():
    CALIBRATIONS_DIR.mkdir(parents=True, exist_ok=True)
    MEASUREMENTS_DIR.mkdir(parents=True, exist_ok=True)


def play_calibration_beep():
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_OK)
    except Exception:
        print("\a", end="", flush=True)


def resolve_calibration_path(name_or_path: str) -> Path:
    p = Path((name_or_path or "").strip() or "nanovna_calibration.cal")
    name = p.name
    if not name.lower().endswith(".cal"):
        name = f"{name}.cal"
    return CALIBRATIONS_DIR / name


def resolve_measurement_path(name_or_path: str) -> Path:
    p = Path((name_or_path or "").strip() or "s11_log_record.csv")
    name = p.name
    if not name.lower().endswith(".csv"):
        name = f"{name}.csv"
    return MEASUREMENTS_DIR / name


def list_calibration_files() -> list[Path]:
    return sorted(
        [p for p in CALIBRATIONS_DIR.glob("*.cal") if p.is_file()],
        key=lambda x: x.name.lower(),
    )


def set_status(message: str, status_type: str = "info"):
    st.session_state.status_message = message
    st.session_state.status_type = status_type


def show_status():
    msg = st.session_state.status_message
    if not msg:
        return
    status_type = st.session_state.status_type
    if status_type == "success":
        st.success(msg)
    elif status_type == "warning":
        st.warning(msg)
    elif status_type == "error":
        st.error(msg)
    else:
        st.info(msg)


def ensure_vna(vna_index: int, logging_level: str):
    if st.session_state.connected and st.session_state.vna is not None:
        return st.session_state.vna

    import pynanovna

    vna = pynanovna.VNA(vna_index=vna_index, logging_level=logging_level)
    if not getattr(vna, "connected", False):
        raise RuntimeError("Could not connect to NanoVNA")
    if getattr(vna, "vna", None) is None:
        raise RuntimeError("Connected interface but failed to initialize NanoVNA device handler")

    st.session_state.vna = vna
    st.session_state.connected = True
    return vna


def disconnect_vna():
    if st.session_state.vna is not None:
        try:
            st.session_state.vna.kill()
        except Exception:
            pass
    st.session_state.vna = None
    st.session_state.connected = False
    st.session_state.calibration_enabled = False
    st.session_state.calibration_file = ""


def choose_sweep_points(vna, n_datapoint: int, requested: int) -> int:
    if requested > 0:
        return requested

    try:
        valid_datapoints = sorted(set(vna.info().get("Valid Datapoints", [])))
    except Exception:
        valid_datapoints = []

    if not valid_datapoints:
        return n_datapoint

    target = max(n_datapoint, valid_datapoints[0])
    for points in valid_datapoints:
        if points >= target:
            return points
    return valid_datapoints[-1]


def complex_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Interpolate in log-frequency domain so responses follow the log-spaced grid.
    lx_new = np.log10(np.asarray(x_new, dtype=float))
    lx = np.log10(np.asarray(x, dtype=float))
    real = np.interp(lx_new, lx, y.real)
    imag = np.interp(lx_new, lx, y.imag)
    return real + 1j * imag


def capture_valid_sweep(vna, expected_points: int | None = None, max_attempts: int = 3):
    last_issue = "NanoVNA sweep failed before returning data."

    for attempt in range(1, max_attempts + 1):
        s11_raw, _, freqs_raw = vna.sweep()
        s11_raw = np.asarray(s11_raw, dtype=np.complex128)
        freqs_raw = np.asarray(freqs_raw, dtype=float)

        if s11_raw.size == 0 or freqs_raw.size == 0:
            last_issue = f"NanoVNA sweep returned no data on attempt {attempt}/{max_attempts}."
        elif s11_raw.shape != freqs_raw.shape:
            last_issue = (
                "NanoVNA sweep returned mismatched S11/frequency lengths "
                f"{s11_raw.shape} and {freqs_raw.shape} on attempt {attempt}/{max_attempts}."
            )
        elif expected_points is not None and s11_raw.size != expected_points:
            last_issue = (
                f"NanoVNA sweep returned {s11_raw.size} points, expected {expected_points}, "
                f"on attempt {attempt}/{max_attempts}."
            )
        else:
            return s11_raw, freqs_raw

    raise RuntimeError(last_issue)


def draw_smith_chart(ax, gamma: np.ndarray, title: str):
    theta = np.linspace(0.0, 2.0 * np.pi, 600)
    ax.plot(np.cos(theta), np.sin(theta), color="#555555", linewidth=1.1)
    ax.axhline(0.0, color="#cccccc", linewidth=0.8)
    ax.axvline(0.0, color="#cccccc", linewidth=0.8)

    x_dense = np.linspace(-40.0, 40.0, 1200)
    for r in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]:
        z_line = r + 1j * x_dense
        g_line = (z_line - 1.0) / (z_line + 1.0)
        mask = np.abs(g_line) <= 1.001
        ax.plot(g_line.real[mask], g_line.imag[mask], color="#d9d9d9", linewidth=0.7)

    r_dense = np.linspace(0.0, 20.0, 1200)
    for x in [-5.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 5.0]:
        z_line = r_dense + 1j * x
        g_line = (z_line - 1.0) / (z_line + 1.0)
        mask = np.abs(g_line) <= 1.001
        ax.plot(g_line.real[mask], g_line.imag[mask], color="#e3e3e3", linewidth=0.7)

    ax.plot(gamma.real, gamma.imag, color="#1173d2", linewidth=2.0, label="S11 trace")

    ax.set_title(title)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imag")
    ax.set_aspect("equal", "box")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.grid(False)
    ax.legend(loc="upper right")


def synthetic_s11(freqs: np.ndarray, sweep_index: int) -> np.ndarray:
    # Synthetic dry-run model: baseline reflection with moving resonances, ripple,
    # and small random noise so consecutive sweeps are visibly different.
    norm = (freqs - freqs.min()) / max(freqs.max() - freqs.min(), 1.0)
    rng = np.random.default_rng(12345 + sweep_index)

    base_mag = 0.14 + 0.008 * np.sin(2 * np.pi * (norm * 0.7 + sweep_index * 0.02))

    center1 = 0.28 + 0.07 * np.sin(sweep_index * 0.08)
    center2 = 0.73 + 0.05 * np.cos(sweep_index * 0.06)
    notch1 = 0.06 * np.exp(-((norm - center1) ** 2) / 0.0025)
    notch2 = 0.035 * np.exp(-((norm - center2) ** 2) / 0.006)

    ripple = 0.007 * np.sin(2 * np.pi * (norm * 7.5 + sweep_index * 0.03))
    noise = rng.normal(0.0, 0.0012, size=freqs.size)
    mag = np.clip(base_mag - notch1 - notch2 + ripple + noise, 0.01, 0.98)

    phase = (
        2 * np.pi * (1.2 * norm + 0.08 * np.sin(2 * np.pi * norm) + sweep_index * 0.015)
        + rng.normal(0.0, 0.015, size=freqs.size)
    )
    return mag * np.exp(1j * phase)


def render_help_tab():
    st.subheader("Help")
    st.markdown(
        """
### 1. Connect
- Plug NanoVNA via USB and click **Connect** in the sidebar.
- Confirm status shows **Connected**.
- Use **Dry-run** to test UI and file outputs without hardware.

### 2. Shared Sweep Settings
- Set start/stop frequency and shared points.
- These settings are used for both calibration and measurement.
- Start/stop and shared points must match calibration and measurement to avoid calibration mismatch.

### 3. Calibration Workflow
- Open **Guided Calibration** and click **Initialize Calibration Session**.
- Follow each step exactly (SHORT, OPEN, LOAD).
- Click capture for each standard.
- Finalize and save calibration to the **Calibrations** folder.

### 4. Measurement Workflow
- In **Measurement Launcher**, choose number of sweeps and averaging.
- Select calibration from the dropdown (loaded from **Calibrations**), or leave empty to measure uncalibrated.
- Set ramp and geometry inputs (initial temperature, gradient, electrode diameter, thickness).
- Optional: set electrical length offset after the calibration plane.
- Click **Launch Measurement**.
- While a run is active, controls are locked and **Stop Measurement** is the active control.
- Clicking **Stop Measurement** requests stop-after-current-sweep.

### 5. Output Files
- Calibration files are saved in **Calibrations/**.
- Measurement files are saved in **Measurements/** with the same base name:
    - `*.csv`: raw uncompensated S11 log.
    - `*.dil`: permittivity matrix snapshot updated after each completed sweep.
- CSV columns are:
    - `sweep_index, elapsed_time_s, temperature_c, freq_hz, s11_real, s11_imag`
- DIL format:
    - Metadata header lines:
        - `# sample: <name>`
        - `# analyzer: NanoVNA`
        - `# thickness: <m>`
        - `# area: <m^2>`
    - Tab-separated matrix.
    - First row is `0.0` then per-sweep temperatures.
    - Each following row starts with frequency in Hz and then complex permittivity values as `(epsilon'-epsilon''j)`.
- Files are flushed to disk after each completed sweep to reduce data loss risk.

### 6. Live and Result Plots
- Live view updates a Smith chart every completed sweep (after averaging).
- Live view also updates permittivity plots using the same geometry and electrical-length settings.
- Last measurement section shows the latest sweep and detailed traces.
"""
    )


def run_measurement(
    *,
    f_start: float,
    f_stop: float,
    n_datapoint: int,
    t_interval: float,
    n_sweeps: int,
    averages: int,
    initial_temp_c: float,
    temp_gradient_c_per_min: float,
    electrode_diameter_mm: float,
    sample_thickness_um: float,
    vna_index: int,
    logging_level: str,
    raw_sweep_points: int,
    output: Path,
    dry_run: bool,
    cal_file: str,
    electrical_length_m: float = 0.0,
    velocity_factor: float = 1.0,
    on_sweep: Callable[[int, int, np.ndarray, np.ndarray, np.ndarray], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
):
    if f_start <= 0:
        raise ValueError("Start frequency must be > 0")
    if f_stop <= f_start:
        raise ValueError("Stop frequency must be greater than start frequency")
    if n_datapoint < 2:
        raise ValueError("N datapoint must be at least 2")
    if t_interval <= 0:
        raise ValueError("Interval must be > 0")
    if n_sweeps < 1:
        raise ValueError("Number of sweeps must be >= 1")
    if averages < 1:
        raise ValueError("Averages must be >= 1")
    if velocity_factor <= 0 or velocity_factor > 1:
        raise ValueError("Velocity factor must be in (0, 1]")

    vna = None
    raw_points = raw_sweep_points if raw_sweep_points > 0 else n_datapoint
    delay_s = 0.0
    if electrical_length_m != 0.0:
        delay_s = float(electrical_length_m) / (LIGHT_SPEED_M_S * float(velocity_factor))

    if not dry_run:
        vna = ensure_vna(vna_index, logging_level)
        raw_points = choose_sweep_points(vna, n_datapoint, raw_sweep_points)
        # Ensure exported S11 remains raw (no electrical length correction applied in firmware pipeline).
        vna.set_offset_delay(0.0)

        vna.set_sweep(f_start, f_stop, raw_points)
        if cal_file.strip():
            vna.load_calibration(cal_file.strip())

        if cal_file.strip():
            measurement_freqs = np.asarray(vna.vna.read_frequencies(), dtype=int)
            calibration_freqs = np.asarray(sorted(vna.calibration.dataset.frequencies()), dtype=int)
            if measurement_freqs.size == 0 or calibration_freqs.size == 0:
                raise ValueError("Calibration file does not contain usable frequency data.")
            if measurement_freqs.shape != calibration_freqs.shape or not np.array_equal(measurement_freqs, calibration_freqs):
                raise ValueError(
                    "Calibration frequencies do not match the measurement sweep frequencies. "
                    "Load a calibration file captured with the same start/stop/points."
                )

    # Use geometric spacing for an explicitly even log grid.
    log_freqs = np.geomspace(f_start, f_stop, n_datapoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_output = output.with_suffix(".csv")
    dil_output = output.with_suffix(".dil")

    sweep_index = 0
    completed_sweeps = 0
    start_monotonic = time.monotonic()
    sweep_temps: list[float] = []
    eps_real_by_sweep: list[np.ndarray] = []
    eps_imag_by_sweep: list[np.ndarray] = []

    def write_dil_snapshot() -> None:
        sample_name = output.stem
        thickness_m = float(sample_thickness_um) * 1e-6
        radius_m = (float(electrode_diameter_mm) * 1e-3) / 2.0
        area_m2 = math.pi * (radius_m ** 2)

        with dil_output.open("w", newline="") as f_dil:
            f_dil.write(f"# sample: {sample_name}\n")
            f_dil.write("# analyzer: NanoVNA\n")
            f_dil.write(f"# thickness: {thickness_m:.6g}\n")
            f_dil.write(f"# area: {area_m2:.6g}\n")

            writer_dil = csv.writer(f_dil, delimiter="\t", lineterminator="\n")
            writer_dil.writerow(["0.0"] + [f"{t:.6f}" for t in sweep_temps])

            for i, freq in enumerate(log_freqs):
                row = [f"{freq:.3f}"]
                for s_idx in range(len(sweep_temps)):
                    er = float(eps_real_by_sweep[s_idx][i])
                    ei = float(eps_imag_by_sweep[s_idx][i])
                    if np.isfinite(er) and np.isfinite(ei):
                        row.append(f"({er:.4e}{-ei:+.4e}j)")
                    else:
                        row.append("(nan-nanj)")
                writer_dil.writerow(row)

            f_dil.flush()
            os.fsync(f_dil.fileno())

    # Initialize .dil with metadata/header even before first sweep.
    write_dil_snapshot()

    with raw_output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sweep_index",
                "elapsed_time_s",
                "temperature_c",
                "freq_hz",
                "s11_real",
                "s11_imag",
            ]
        )

        for sweep_index in range(n_sweeps):
            if should_stop is not None and should_stop():
                break

            # Timestamp this sweep at the moment its first frequency point starts.
            sweep_elapsed_s = time.monotonic() - start_monotonic
            sweep_temp_c = float(initial_temp_c) + (float(temp_gradient_c_per_min) * (sweep_elapsed_s / 60.0))

            if dry_run:
                freqs = np.linspace(f_start, f_stop, raw_points)
                s11_sum = np.zeros(raw_points, dtype=np.complex128)
                for avg_idx in range(averages):
                    s11_sum += synthetic_s11(freqs, sweep_index * max(1, averages) + avg_idx)
                s11 = s11_sum / float(averages)
            else:
                s11_sum = None
                freqs = None
                for _ in range(averages):
                    expected_points = None if s11_sum is None else s11_sum.size
                    s11_raw, freqs_raw = capture_valid_sweep(vna, expected_points=expected_points)
                    if s11_sum is None:
                        s11_sum = np.zeros_like(s11_raw, dtype=np.complex128)
                        freqs = freqs_raw
                    s11_sum += s11_raw
                s11 = s11_sum / float(averages)

            s11_log = complex_interp(log_freqs, freqs, s11)

            # Electrical length compensation is used for permittivity derivation only.
            if delay_s != 0.0:
                s11_for_perm = s11_log * np.exp(-1j * 4.0 * math.pi * log_freqs * delay_s)
            else:
                s11_for_perm = s11_log

            mag = np.abs(s11_log)
            db = np.where(mag > 0.0, 20.0 * np.log10(mag), -np.inf)
            phase_deg = np.angle(s11_log, deg=True)

            try:
                eps_real, eps_imag = compute_permittivity(
                    np.asarray(log_freqs, dtype=float),
                    np.asarray(s11_for_perm, dtype=np.complex128),
                    float(electrode_diameter_mm),
                    float(sample_thickness_um),
                )
            except ValueError:
                eps_real = np.full(log_freqs.shape, np.nan, dtype=float)
                eps_imag = np.full(log_freqs.shape, np.nan, dtype=float)

            sweep_temps.append(float(sweep_temp_c))
            eps_real_by_sweep.append(eps_real)
            eps_imag_by_sweep.append(eps_imag)

            if on_sweep is not None:
                on_sweep(sweep_index, n_sweeps, log_freqs, s11_log, db)

            for i in range(n_datapoint):
                writer.writerow(
                    [
                        sweep_index,
                        f"{sweep_elapsed_s:.6f}",
                        f"{sweep_temp_c:.6f}",
                        f"{log_freqs[i]:.3f}",
                        f"{s11_log[i].real:.12e}",
                        f"{s11_log[i].imag:.12e}",
                    ]
                )

            f.flush()
            os.fsync(f.fileno())
            write_dil_snapshot()
            completed_sweeps += 1
            next_deadline = start_monotonic + (sweep_index + 1) * t_interval
            sleep_s = next_deadline - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

    return completed_sweeps


def read_last_sweep_rows(csv_path: Path):
    if not csv_path.exists():
        return []

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return []

    max_idx = max(int(r["sweep_index"]) for r in rows)
    last_rows = [r for r in rows if int(r["sweep_index"]) == max_idx]
    return last_rows


def show_last_sweep(csv_path: Path):
    rows = read_last_sweep_rows(csv_path)
    if not rows:
        st.info("No sweep data found yet.")
        return

    freqs = np.array([float(r["freq_hz"]) for r in rows], dtype=float)
    s11_real = np.array([float(r["s11_real"]) for r in rows], dtype=float)
    s11_imag = np.array([float(r["s11_imag"]) for r in rows], dtype=float)
    s11_complex = s11_real + 1j * s11_imag
    s11_mag = np.abs(s11_complex)
    s11_db = np.where(s11_mag > 0.0, 20.0 * np.log10(s11_mag), -np.inf)
    s11_phase = np.angle(s11_complex, deg=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-strip"><b>Points</b><br>' + str(len(rows)) + "</div>", unsafe_allow_html=True)
    with c2:
        st.markdown(
            '<div class="metric-strip"><b>Min S11(dB)</b><br>' + f"{np.min(s11_db):.2f}" + " dB</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="metric-strip"><b>Max S11(dB)</b><br>' + f"{np.max(s11_db):.2f}" + " dB</div>",
            unsafe_allow_html=True,
        )
    if "elapsed_time_s" in rows[0]:
        st.caption(f"Sweep start elapsed time: {float(rows[0]['elapsed_time_s']):.3f} s")

    perm_diameter_mm = float(st.session_state.get("perm_diameter_mm", 5.0))
    perm_thickness_um = float(st.session_state.get("perm_thickness_um", 100.0))
    try:
        eps_r_real, eps_r_imag = compute_permittivity(
            freqs,
            s11_complex,
            perm_diameter_mm,
            perm_thickness_um,
        )
        fig = render_permittivity_figure(freqs, eps_r_real, eps_r_imag, "Last Sweep")
        st.pyplot(fig, width="content")
        st.caption(
            f"Permittivity geometry used: diameter={perm_diameter_mm:.1f} mm, thickness={perm_thickness_um:.1f} um"
        )
    except ValueError as exc:
        st.warning(f"Permittivity plot unavailable: {exc}")

    with st.expander("Show tabular data for last sweep"):
        st.dataframe(rows, width="stretch", height=300)

    with st.expander("Show magnitude and phase traces"):
        fig2, ax2 = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        ax2[0].semilogx(freqs / 1e6, s11_mag, color="#cf4a00", linewidth=2)
        ax2[0].set_ylabel("|S11|")
        ax2[0].grid(True, which="both", alpha=0.35)

        ax2[1].semilogx(freqs / 1e6, s11_phase, color="#228b22", linewidth=2)
        ax2[1].set_ylabel("Phase (deg)")
        ax2[1].set_xlabel("Frequency (MHz)")
        ax2[1].grid(True, which="both", alpha=0.35)
        st.pyplot(fig2, width="content")


def compute_permittivity(freqs: np.ndarray, gamma: np.ndarray, diameter_mm: float, thickness_um: float):
    diameter_m = float(diameter_mm) * 1e-3
    thickness_m = float(thickness_um) * 1e-6
    area_m2 = math.pi * (0.5 * diameter_m) ** 2

    if area_m2 <= 0.0 or thickness_m <= 0.0:
        raise ValueError("Geometry must be positive.")

    z0 = 50.0
    denom = 1.0 - gamma
    valid = np.abs(denom) > 1e-12
    if not np.any(valid):
        raise ValueError("Could not compute impedance from S11 (invalid reflection values).")

    z = np.full_like(gamma, np.nan + 1j * np.nan, dtype=np.complex128)
    z[valid] = z0 * (1.0 + gamma[valid]) / denom[valid]

    y = np.full_like(z, np.nan + 1j * np.nan, dtype=np.complex128)
    z_valid = np.abs(z) > 1e-18
    y[z_valid] = 1.0 / z[z_valid]

    omega = 2.0 * math.pi * freqs
    omega_valid = omega > 0.0

    eps_r_real = np.full(freqs.shape, np.nan, dtype=float)
    eps_r_imag = np.full(freqs.shape, np.nan, dtype=float)

    norm = thickness_m / (EPSILON_0_F_PER_M * area_m2)
    calc_valid = z_valid & omega_valid
    eps_r_real[calc_valid] = (np.imag(y[calc_valid]) / omega[calc_valid]) * norm
    eps_r_imag[calc_valid] = (np.real(y[calc_valid]) / omega[calc_valid]) * norm

    return eps_r_real, eps_r_imag


def render_permittivity_figure(freqs: np.ndarray, eps_r_real: np.ndarray, eps_r_imag: np.ndarray, title_prefix: str):
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax[0].semilogx(freqs / 1e6, eps_r_real, color="#1173d2", linewidth=2)
    ax[0].set_ylabel("epsilon_r real")
    ax[0].set_title(f"{title_prefix}: Real and Imaginary Permittivity")
    ax[0].grid(True, which="both", alpha=0.35)

    ax[1].semilogx(freqs / 1e6, eps_r_imag, color="#cf4a00", linewidth=2)
    ax[1].set_ylabel("epsilon_r imag")
    ax[1].set_xlabel("Frequency (MHz)")
    ax[1].grid(True, which="both", alpha=0.35)
    return fig


def show_permittivity_plot(csv_path: Path, diameter_mm: float, thickness_um: float):
    st.subheader("Permittivity From Last Sweep")

    rows = read_last_sweep_rows(csv_path)
    if not rows:
        st.info("No sweep data found yet for permittivity calculation.")
        return

    freqs = np.array([float(r["freq_hz"]) for r in rows], dtype=float)
    s11_real = np.array([float(r["s11_real"]) for r in rows], dtype=float)
    s11_imag = np.array([float(r["s11_imag"]) for r in rows], dtype=float)
    gamma = s11_real + 1j * s11_imag

    try:
        eps_r_real, eps_r_imag = compute_permittivity(freqs, gamma, diameter_mm, thickness_um)
    except ValueError as exc:
        st.error(str(exc))
        return

    fig = render_permittivity_figure(freqs, eps_r_real, eps_r_imag, "Last Sweep")
    st.pyplot(fig, width="content")

    st.caption(
        f"Geometry used: diameter={diameter_mm:.1f} mm, thickness={thickness_um:.1f} um"
    )


def render_app():
    st.set_page_config(page_title="NanoJeta 1.0 -  Bilbao Liquid Crystals Group", page_icon="📡", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    init_state()
    ensure_data_folders()
    controls_disabled = bool(st.session_state.measurement_running)

    st.title("NanoJeta 1.0 - Bilbao Liquid Crystals Group")
    st.markdown(
        '<div class="block-card">Use this control panel to calibrate, run S11 measurements, and inspect the most recent sweep without leaving one page.</div>',
        unsafe_allow_html=True,
    )

    show_status()

    tab_console, tab_help = st.tabs(["Console", "Help"])

    with tab_help:
        render_help_tab()

    with st.sidebar:
        st.header("Connection")
        vna_index = st.number_input("VNA index", min_value=0, value=0, step=1, disabled=controls_disabled)
        logging_level = st.selectbox("Logging", ["info", "critical", "debug"], index=0, disabled=controls_disabled)
        dry_run = st.checkbox("Dry-run (no hardware)", value=False, disabled=controls_disabled)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Connect", width="stretch", disabled=controls_disabled):
                try:
                    ensure_vna(vna_index, logging_level)
                    set_status("Connected to NanoVNA.", "success")
                except Exception as exc:
                    set_status(f"Connection failed: {exc}", "error")
        with c2:
            if st.button("Disconnect", width="stretch", disabled=controls_disabled):
                disconnect_vna()
                set_status("Disconnected.", "info")

        if st.session_state.connected:
            st.markdown('<span style="color:#1f7a1f;font-weight:700;">Status: Connected</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#9b1c1c;font-weight:700;">Status: Not connected</span>', unsafe_allow_html=True)

    with tab_console:
        st.subheader("Shared Sweep Settings")
    s1, s2, s3 = st.columns(3)
    with s1:
        shared_start_mhz = st.number_input(
            "Start frequency (MHz)",
            min_value=0.01,
            value=1.00,
            step=0.01,
            format="%.2f",
            key="shared_start",
            disabled=controls_disabled,
        )
    with s2:
        shared_stop_mhz = st.number_input(
            "Stop frequency (MHz)",
            min_value=0.01,
            value=1000.00,
            step=0.01,
            format="%.2f",
            key="shared_stop",
            disabled=controls_disabled,
        )
    with s3:
        shared_points = st.number_input(
            "Shared points (calibration + measurement)",
            min_value=2,
            value=201,
            step=1,
            key="shared_points",
            disabled=controls_disabled,
        )
    shared_start_hz = float(shared_start_mhz) * 1e6
    shared_stop_hz = float(shared_stop_mhz) * 1e6

    if shared_stop_hz <= shared_start_hz:
        st.warning("Stop frequency must be greater than start frequency.")

    st.markdown("---")
    st.subheader("Guided Calibration")

    if st.session_state.cal_active:
        st.info("Calibration session active: calibration is in progress.")
    elif st.session_state.calibration_enabled:
        if st.session_state.calibration_file:
            st.success(f"Calibration enabled: {st.session_state.calibration_file}")
        else:
            st.success("Calibration enabled on current VNA session.")
    else:
        st.warning("Calibration not enabled.")

    cal_output = st.text_input(
        "Calibration output filename",
        value=Path(st.session_state.calibration_file).name if st.session_state.calibration_file else "nanovna_calibration.cal",
        disabled=controls_disabled,
    )
    cal_sweeps = int(
        st.number_input(
            "Calibration sweeps per step",
            min_value=1,
            value=int(st.session_state.cal_sweeps),
            step=1,
            disabled=controls_disabled or st.session_state.cal_active,
        )
    )
    st.session_state.cal_sweeps = cal_sweeps

    if st.button("Initialize Calibration Session", disabled=controls_disabled):
        if shared_stop_hz <= shared_start_hz:
            set_status("Stop frequency must be greater than start frequency.", "error")
        else:
            try:
                vna = ensure_vna(vna_index, logging_level)
                vna.set_offset_delay(0.0)
                vna.set_sweep(shared_start_hz, shared_stop_hz, int(shared_points))

                steps = [
                    ("short", "Connect SHORT on CH0 then capture."),
                    ("open", "Connect OPEN on CH0 then capture."),
                    ("load", "Connect 50 ohm LOAD on CH0 then capture."),
                ]

                st.session_state.cal_steps = steps
                st.session_state.cal_step_idx = 0
                st.session_state.cal_active = True
                st.session_state.active_cal_sweeps = cal_sweeps
                st.session_state.cal_output = cal_output
                st.session_state.calibration_enabled = False
                set_status(
                    f"Calibration session initialized with shared sweep settings and {cal_sweeps} sweeps per step.",
                    "success",
                )
                st.rerun()
            except Exception as exc:
                set_status(f"Calibration setup failed: {exc}", "error")

    if st.session_state.cal_active:
        steps = st.session_state.cal_steps
        idx = st.session_state.cal_step_idx
        active_cal_sweeps = int(st.session_state.active_cal_sweeps)

        if idx < len(steps):
            step_name, instruction = steps[idx]
            st.caption("Calibration progress")
            st.progress(float(idx) / float(len(steps)))
            st.markdown(
                f'<div class="block-card"><b>Current Step {idx+1}/{len(steps)}</b><br>{instruction}<br><div class="code-note">vna.calibration_step("{step_name}", repeats={active_cal_sweeps})</div></div>',
                unsafe_allow_html=True,
            )
            if st.button(f"Capture Step {idx+1}: {step_name.upper()}", disabled=controls_disabled):
                try:
                    with st.spinner(
                        f"Sweeping {step_name.upper()} standard ({active_cal_sweeps} sweeps)..."
                    ):
                        st.session_state.vna.calibration_step(
                            step_name, repeats=active_cal_sweeps
                        )
                    play_calibration_beep()
                    st.session_state.cal_step_idx += 1
                    set_status(
                        f"Captured step: {step_name} ({active_cal_sweeps} sweeps averaged)",
                        "success",
                    )
                    st.rerun()
                except Exception as exc:
                    set_status(f"Failed to capture step {step_name}: {exc}", "error")
        else:
            st.progress(1.0)
            st.markdown(
                '<div class="block-card"><b>All calibration steps captured.</b><br>Finalize to compute coefficients and save the file.</div>',
                unsafe_allow_html=True,
            )
            if st.button("Finalize and Save Calibration", disabled=controls_disabled):
                try:
                    with st.spinner("Computing calibration coefficients..."):
                        st.session_state.vna.calibrate()
                    out_path = resolve_calibration_path(st.session_state.cal_output)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    ok = st.session_state.vna.save_calibration(str(out_path))
                    if not ok:
                        raise RuntimeError("save_calibration returned False")
                    st.session_state.cal_active = False
                    st.session_state.calibration_enabled = True
                    st.session_state.calibration_file = str(out_path)
                    set_status(f"Calibration saved to {out_path}", "success")
                    st.rerun()
                except Exception as exc:
                    set_status(f"Calibration finalize failed: {exc}", "error")

        if st.button("Cancel Calibration Session", disabled=controls_disabled):
            st.session_state.cal_active = False
            st.session_state.cal_steps = []
            st.session_state.cal_step_idx = 0
            set_status("Calibration session canceled.", "warning")
            st.rerun()

    st.markdown("---")
    st.subheader("Measurement Launcher")

    col_a, col_b = st.columns(2)
    with col_a:
        n_datapoint = int(shared_points)
        n_sweeps = st.number_input("N sweeps", min_value=1, value=10, step=1, disabled=controls_disabled)
        averages = st.number_input("Averages per sweep", min_value=1, value=1, step=1, disabled=controls_disabled)
    with col_b:
        t_interval = st.number_input("Interval (s)", min_value=1, value=1, step=1, format="%d", disabled=controls_disabled)
        output_name = st.text_input(
            "Output CSV filename (.dil with same name is also created)",
            value="s11_log_record.csv",
            disabled=controls_disabled,
        )

        cal_files = list_calibration_files()
        cal_options = [""] + [p.name for p in cal_files]
        if st.session_state.calibration_file:
            current_name = Path(st.session_state.calibration_file).name
            if current_name not in cal_options:
                cal_options.append(current_name)
        selected_name = ""
        if st.session_state.calibration_file:
            current_name = Path(st.session_state.calibration_file).name
            if current_name in cal_options:
                selected_name = current_name
        selected_cal_name = st.selectbox(
            "Load calibration file (from Calibrations)",
            options=cal_options,
            index=cal_options.index(selected_name) if selected_name in cal_options else 0,
            format_func=lambda x: "(None)" if x == "" else x,
            disabled=controls_disabled,
        )
        cal_file = str(CALIBRATIONS_DIR / selected_cal_name) if selected_cal_name else ""

    with st.container(border=True):
        st.markdown("**Ramp and Sample Parameters**")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            initial_temp_c = st.number_input(
                "Initial temperature (C)", value=25.0, step=0.1, format="%.1f", disabled=controls_disabled
            )
        with p2:
            temp_gradient_c_per_min = st.number_input(
                "Gradient (C/min)",
                value=1.0,
                step=0.1,
                format="%.1f",
                help="Positive for heating, negative for cooling.",
                disabled=controls_disabled,
            )
        with p3:
            st.number_input(
                "Electrode diameter (mm)",
                min_value=0.1,
                value=5.0,
                step=0.1,
                format="%.1f",
                key="perm_diameter_mm",
                disabled=controls_disabled,
            )
        with p4:
            st.number_input(
                "Sample thickness (um)",
                min_value=1.0,
                value=100.0,
                step=1.0,
                format="%.1f",
                key="perm_thickness_um",
                disabled=controls_disabled,
            )

    c_delay1, c_delay2 = st.columns(2)
    with c_delay1:
        electrical_length_mm = st.number_input(
            "Electrical length offset after cal plane (mm)",
            value=1.0,
            step=1.0,
            format="%.1f",
            help="Positive applies negative delay; negative applies positive delay.",
            disabled=controls_disabled,
        )
    with c_delay2:
        st.caption("Velocity factor fixed at 1.00")
        velocity_factor = 1.0

    effective_delay_ps = (-float(electrical_length_mm) * 1e-3) / (LIGHT_SPEED_M_S * float(velocity_factor)) * 1e12
    st.caption(f"Applied delay offset: {effective_delay_ps:.2f} ps")

    live_status = st.empty()
    live_progress = st.progress(0.0)
    live_smith_plot = st.empty()
    live_perm_plot = st.empty()

    if (
        (not st.session_state.measurement_running)
        and st.session_state.last_live_freqs is not None
        and st.session_state.last_live_s11 is not None
    ):
        freqs_idle = np.asarray(st.session_state.last_live_freqs, dtype=float)
        s11_idle = np.asarray(st.session_state.last_live_s11, dtype=np.complex128)
        sweep_idx_idle = int(st.session_state.get("last_live_sweep_idx", -1))
        total_sweeps_idle = int(st.session_state.get("last_live_total_sweeps", 0))

        if freqs_idle.size > 0 and s11_idle.size == freqs_idle.size:
            fig_idle = plt.subplots(figsize=(7.0, 7.0))[0]
            ax_idle = fig_idle.axes[0]
            title_idle = "Last Completed Sweep: Smith Chart"
            if sweep_idx_idle >= 0 and total_sweeps_idle > 0:
                title_idle = f"Last Completed Sweep {sweep_idx_idle + 1}/{total_sweeps_idle}: Smith Chart"
            draw_smith_chart(ax_idle, s11_idle, title_idle)
            live_smith_plot.pyplot(fig_idle, width="content")
            plt.close(fig_idle)

            try:
                delay_s_idle = 0.0
                if float(electrical_length_mm) != 0.0:
                    delay_s_idle = (-float(electrical_length_mm) * 1e-3) / (LIGHT_SPEED_M_S * float(velocity_factor))
                if delay_s_idle != 0.0:
                    s11_for_perm_idle = s11_idle * np.exp(-1j * 4.0 * math.pi * freqs_idle * delay_s_idle)
                else:
                    s11_for_perm_idle = s11_idle

                eps_idle_real, eps_idle_imag = compute_permittivity(
                    freqs_idle,
                    s11_for_perm_idle,
                    float(st.session_state.get("perm_diameter_mm", 5.0)),
                    float(st.session_state.get("perm_thickness_um", 100.0)),
                )
                fig_idle_perm = render_permittivity_figure(
                    freqs_idle,
                    eps_idle_real,
                    eps_idle_imag,
                    "Last Completed Sweep",
                )
                live_perm_plot.pyplot(fig_idle_perm, width="content")
                plt.close(fig_idle_perm)
            except Exception:
                pass

    m1, m2 = st.columns(2)
    with m1:
        launch_measurement = st.button("Launch Measurement", type="primary", width="stretch", disabled=controls_disabled)
    with m2:
        stop_measurement = st.button("Stop Measurement", width="stretch", disabled=not controls_disabled)

    if controls_disabled:
        st.info("Measurement in progress. Only Stop Measurement is active.")

    if stop_measurement:
        st.session_state.stop_measurement_requested = True
        # Avoid re-entering run_measurement on rerun after a stop click.
        st.session_state.start_measurement_requested = False
        st.session_state.measurement_running = False
        set_status("Stop requested. Measurement will stop after the current sweep.", "warning")

    if launch_measurement and not controls_disabled:
        st.session_state.stop_measurement_requested = False
        st.session_state.start_measurement_requested = True
        st.session_state.measurement_running = True
        st.rerun()

    if st.session_state.start_measurement_requested and not st.session_state.stop_measurement_requested:
        try:
            measurement_path = resolve_measurement_path(output_name)
            dil_path = measurement_path.with_suffix(".dil")

            if cal_file.strip():
                live_status.info(f"Measurement starting with calibration file: {cal_file.strip()}")
            elif st.session_state.calibration_enabled:
                live_status.info("Measurement starting with active session calibration.")
            else:
                live_status.warning("Measurement starting without calibration.")

            def on_sweep_update(
                sweep_idx: int,
                total_sweeps: int,
                freqs_hz: np.ndarray,
                s11_complex: np.ndarray,
                s11_db_vals: np.ndarray,
            ):
                st.session_state.last_live_freqs = np.asarray(freqs_hz, dtype=float)
                st.session_state.last_live_s11 = np.asarray(s11_complex, dtype=np.complex128)
                st.session_state.last_live_sweep_idx = int(sweep_idx)
                st.session_state.last_live_total_sweeps = int(total_sweeps)

                progress_val = float(sweep_idx + 1) / float(total_sweeps)
                live_progress.progress(progress_val)
                live_status.info(f"Sweep {sweep_idx + 1}/{total_sweeps} complete")

                fig_live = plt.subplots(figsize=(7.0, 7.0))[0]
                ax_live = fig_live.axes[0]
                draw_smith_chart(ax_live, s11_complex, f"Live Sweep {sweep_idx + 1}/{total_sweeps}: Smith Chart")
                live_smith_plot.pyplot(fig_live, width="content")
                plt.close(fig_live)

                try:
                    delay_s_live = 0.0
                    if float(electrical_length_mm) != 0.0:
                        delay_s_live = (-float(electrical_length_mm) * 1e-3) / (LIGHT_SPEED_M_S * float(velocity_factor))
                    if delay_s_live != 0.0:
                        s11_for_perm_live = np.asarray(s11_complex, dtype=np.complex128) * np.exp(
                            -1j * 4.0 * math.pi * np.asarray(freqs_hz, dtype=float) * delay_s_live
                        )
                    else:
                        s11_for_perm_live = np.asarray(s11_complex, dtype=np.complex128)

                    eps_r_real, eps_r_imag = compute_permittivity(
                        np.asarray(freqs_hz, dtype=float),
                        s11_for_perm_live,
                        float(st.session_state.get("perm_diameter_mm", 5.0)),
                        float(st.session_state.get("perm_thickness_um", 100.0)),
                    )

                    fig_perm_live_main = render_permittivity_figure(
                        np.asarray(freqs_hz, dtype=float),
                        eps_r_real,
                        eps_r_imag,
                        f"Live Sweep {sweep_idx + 1}/{total_sweeps}",
                    )
                    live_perm_plot.pyplot(fig_perm_live_main, width="content")
                    plt.close(fig_perm_live_main)

                except Exception:
                    pass

            with st.spinner("Running measurement..."):
                sweep_count = run_measurement(
                    f_start=float(shared_start_hz),
                    f_stop=float(shared_stop_hz),
                    n_datapoint=int(n_datapoint),
                    t_interval=float(t_interval),
                    n_sweeps=int(n_sweeps),
                    averages=int(averages),
                    initial_temp_c=float(initial_temp_c),
                    temp_gradient_c_per_min=float(temp_gradient_c_per_min),
                    electrode_diameter_mm=float(st.session_state.get("perm_diameter_mm", 5.0)),
                    sample_thickness_um=float(st.session_state.get("perm_thickness_um", 100.0)),
                    vna_index=int(vna_index),
                    logging_level=str(logging_level),
                    raw_sweep_points=int(shared_points),
                    output=measurement_path,
                    dry_run=bool(dry_run),
                    cal_file=str(cal_file),
                    electrical_length_m=-float(electrical_length_mm) * 1e-3,
                    velocity_factor=float(velocity_factor),
                    on_sweep=on_sweep_update,
                    should_stop=lambda: bool(st.session_state.stop_measurement_requested),
                )

            st.session_state.last_output_path = str(measurement_path)
            if cal_file.strip():
                st.session_state.calibration_enabled = True
                st.session_state.calibration_file = cal_file.strip()
            live_progress.progress(1.0)
            if st.session_state.stop_measurement_requested:
                set_status(
                    f"Measurement stopped. Wrote raw S11 to {measurement_path} and permittivity to {dil_path}",
                    "warning",
                )
                st.session_state.stop_measurement_requested = False
            else:
                set_status(
                    f"Measurement complete. Wrote raw S11 to {measurement_path} and permittivity to {dil_path}",
                    "success",
                )
        except Exception as exc:
            set_status(f"Measurement failed: {exc}", "error")
        finally:
            st.session_state.measurement_running = False
            st.session_state.start_measurement_requested = False
            st.rerun()

    if st.session_state.last_output_path:
        st.caption(f"Latest output file: {st.session_state.last_output_path}")

    st.caption(
        "Bilbao Liquid Crystals Group · [bilbaolc.github.io](https://bilbaolc.github.io) · MIT License"
    )

if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        is_streamlit_ctx = get_script_run_ctx() is not None
    except Exception:
        is_streamlit_ctx = False

    if is_streamlit_ctx:
        render_app()
    else:
        print("This is a Streamlit app.")
        print("Run it with:")
        print("  streamlit run nanojeta_app.py")
