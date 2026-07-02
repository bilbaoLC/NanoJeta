#!/usr/bin/env python3
"""Record NanoVNA S11 data on a logarithmic frequency grid every fixed interval."""

from __future__ import annotations

import argparse
import csv
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


MEASUREMENTS_DIR = Path("Measurements")


def resolve_measurement_output(name_or_path: Path | str) -> Path:
    p = Path(str(name_or_path).strip() or "s11_log_record.csv")
    name = p.name
    if not name.lower().endswith(".csv"):
        name = f"{name}.csv"
    return MEASUREMENTS_DIR / name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record S11 between two frequencies on a logarithmic frequency grid "
            "every t_interval seconds."
        )
    )
    parser.add_argument("--f-start", type=float, required=True, help="Start frequency in Hz")
    parser.add_argument("--f-stop", type=float, required=True, help="Stop frequency in Hz")
    parser.add_argument(
        "--n-datapoint",
        type=int,
        required=True,
        help="Number of logarithmically spaced frequency points",
    )
    parser.add_argument(
        "--t-interval",
        type=float,
        required=True,
        help="Acquisition interval in seconds",
    )
    parser.add_argument(
        "--n-sweeps",
        type=int,
        default=0,
        help="Number of sweeps to record (0 means run until Ctrl+C)",
    )
    parser.add_argument(
        "--vna-index",
        type=int,
        default=0,
        help="Index of connected VNA to use if several are present",
    )
    parser.add_argument(
        "--raw-sweep-points",
        type=int,
        default=0,
        help=(
            "Optional hardware sweep points for linear sweep before log interpolation "
            "(0 means auto choose)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("s11_log_record.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without connecting to hardware and generate synthetic S11 data",
    )
    return parser.parse_args()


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
    real = np.interp(x_new, x, y.real)
    imag = np.interp(x_new, x, y.imag)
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


def main() -> int:
    args = parse_args()
    args.output = resolve_measurement_output(args.output)

    if args.f_start <= 0:
        raise ValueError("--f-start must be > 0")
    if args.f_stop <= args.f_start:
        raise ValueError("--f-stop must be > --f-start")
    if args.n_datapoint < 2:
        raise ValueError("--n-datapoint must be at least 2")
    if args.t_interval <= 0:
        raise ValueError("--t-interval must be > 0")
    if args.n_sweeps < 0:
        raise ValueError("--n-sweeps cannot be negative")

    vna = None
    raw_points = args.raw_sweep_points if args.raw_sweep_points > 0 else args.n_datapoint

    if not args.dry_run:
        import pynanovna

        vna = pynanovna.VNA(vna_index=args.vna_index, logging_level="info")
        if not getattr(vna, "connected", False):
            raise RuntimeError("Could not connect to NanoVNA")

        raw_points = choose_sweep_points(vna, args.n_datapoint, args.raw_sweep_points)
        vna.set_sweep(args.f_start, args.f_stop, raw_points)

    log_freqs = np.logspace(
        math.log10(args.f_start),
        math.log10(args.f_stop),
        args.n_datapoint,
    )

    MEASUREMENTS_DIR.mkdir(parents=True, exist_ok=True)

    sweep_index = 0
    start_monotonic = time.monotonic()

    try:
        with args.output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "sweep_index",
                    "timestamp_iso_utc",
                    "timestamp_unix_s",
                    "freq_hz",
                    "s11_real",
                    "s11_imag",
                    "s11_mag",
                    "s11_db",
                    "s11_phase_deg",
                ]
            )

            while True:
                if args.n_sweeps > 0 and sweep_index >= args.n_sweeps:
                    break

                if args.dry_run:
                    freqs = np.linspace(args.f_start, args.f_stop, raw_points)
                    s11 = synthetic_s11(freqs, sweep_index)
                else:
                    s11, freqs = capture_valid_sweep(vna, expected_points=raw_points)

                s11_log = complex_interp(log_freqs, freqs, s11)
                mag = np.abs(s11_log)
                db = np.where(mag > 0.0, 20.0 * np.log10(mag), -np.inf)
                phase_deg = np.angle(s11_log, deg=True)

                now = time.time()
                now_iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()

                for i in range(args.n_datapoint):
                    writer.writerow(
                        [
                            sweep_index,
                            now_iso,
                            f"{now:.6f}",
                            f"{log_freqs[i]:.3f}",
                            f"{s11_log[i].real:.12e}",
                            f"{s11_log[i].imag:.12e}",
                            f"{mag[i]:.12e}",
                            f"{db[i]:.9f}",
                            f"{phase_deg[i]:.9f}",
                        ]
                    )

                f.flush()
                sweep_index += 1

                next_deadline = start_monotonic + sweep_index * args.t_interval
                sleep_s = next_deadline - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)

    except KeyboardInterrupt:
        pass
    finally:
        if vna is not None:
            vna.kill()

    print(f"Wrote {sweep_index} sweep(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
