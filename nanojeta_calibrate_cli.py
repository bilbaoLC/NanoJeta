#!/usr/bin/env python3
"""Interactive calibration guide for NanoVNA using pynanovna."""

from __future__ import annotations

import argparse
from pathlib import Path


CALIBRATIONS_DIR = Path("Calibrations")


def resolve_calibration_output(name_or_path: Path | str) -> Path:
    p = Path(str(name_or_path).strip() or "nanovna_calibration.cal")
    name = p.name
    if not name.lower().endswith(".cal"):
        name = f"{name}.cal"
    return CALIBRATIONS_DIR / name


def play_calibration_beep():
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_OK)
    except Exception:
        print("\a", end="", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guide the user through NanoVNA calibration steps and save calibration."
    )
    parser.add_argument("--f-start", type=float, required=True, help="Start frequency in Hz")
    parser.add_argument("--f-stop", type=float, required=True, help="Stop frequency in Hz")
    parser.add_argument("--points", type=int, required=True, help="Sweep point count")
    parser.add_argument(
        "--mode",
        choices=("one-port", "two-port"),
        default="one-port",
        help="Calibration mode: one-port (S11) or two-port (S11/S21)",
    )
    parser.add_argument(
        "--vna-index",
        type=int,
        default=0,
        help="Index of connected VNA to use when several are present",
    )
    parser.add_argument(
        "--logging-level",
        choices=("critical", "info", "debug"),
        default="info",
        help="pynanovna logging verbosity",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("nanovna_calibration.cal"),
        help="Calibration file path to save after successful calibration",
    )
    parser.add_argument(
        "--cal-sweeps",
        type=int,
        default=10,
        help="Number of sweeps to average for each calibration standard",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show step-by-step calibration flow without connecting to hardware",
    )
    return parser.parse_args()


def wait_for_enter(message: str):
    print()
    print(message)
    input("Press Enter when ready...")


def main() -> int:
    args = parse_args()
    args.output = resolve_calibration_output(args.output)

    if args.f_start <= 0:
        raise ValueError("--f-start must be > 0")
    if args.f_stop <= args.f_start:
        raise ValueError("--f-stop must be > --f-start")
    if args.points < 2:
        raise ValueError("--points must be at least 2")
    if args.cal_sweeps < 1:
        raise ValueError("--cal-sweeps must be at least 1")

    steps = [
        (
            "short",
            "Connect SHORT standard to port 1 (CH0). Ensure all adapters/cables are in final measurement configuration.",
        ),
        (
            "open",
            "Connect OPEN standard to port 1 (CH0).",
        ),
        (
            "load",
            "Connect 50 ohm LOAD standard to port 1 (CH0).",
        ),
    ]

    if args.mode == "two-port":
        steps.extend(
            [
                (
                    "isolation",
                    "Connect 50 ohm LOAD to both ports to capture isolation.",
                ),
                (
                    "through",
                    "Connect a THROUGH between CH0 and CH1.",
                ),
            ]
        )

    if args.dry_run:
        print("Dry-run mode enabled: no hardware connection will be attempted.")
        print(
            f"Planned sweep: start={args.f_start:.3f} Hz, stop={args.f_stop:.3f} Hz, points={args.points}"
        )
        print(f"Calibration mode: {args.mode}")
        print(f"Calibration sweeps per step: {args.cal_sweeps}")
        print()
        for i, (step_name, instruction) in enumerate(steps, start=1):
            print(f"Step {i}/{len(steps)}: {step_name}")
            print(f"  {instruction}")
            print(
                f"  Command to be executed: vna.calibration_step(\"{step_name}\", repeats={args.cal_sweeps})"
            )
        print()
        print("Final command to be executed: vna.calibrate()")
        print(f"Calibration file would be saved to: {args.output}")
        return 0

    import pynanovna

    vna = pynanovna.VNA(vna_index=args.vna_index, logging_level=args.logging_level)
    if not getattr(vna, "connected", False):
        raise RuntimeError("Could not connect to NanoVNA")

    try:
        print(
            f"Setting sweep: start={args.f_start:.3f} Hz, stop={args.f_stop:.3f} Hz, points={args.points}"
        )
        vna.set_sweep(args.f_start, args.f_stop, args.points)

        print("\nCalibration checklist:")
        print("1. Use the same cables/adapters as your final measurement setup.")
        print("2. Do not change sweep settings after calibration.")
        print("3. Recalibrate if you change fixtures, cable routing, or connectors.")

        for i, (step_name, instruction) in enumerate(steps, start=1):
            wait_for_enter(f"Step {i}/{len(steps)}: {instruction}")
            vna.calibration_step(step_name, repeats=args.cal_sweeps)
            play_calibration_beep()
            print(f"Captured step: {step_name} ({args.cal_sweeps} sweeps averaged)")

        print("\nComputing calibration coefficients...")
        vna.calibrate()

        CALIBRATIONS_DIR.mkdir(parents=True, exist_ok=True)
        saved = vna.save_calibration(str(args.output))
        if not saved:
            raise RuntimeError(f"Calibration computed, but saving failed: {args.output}")

        print("Calibration complete.")
        print(f"Saved calibration file: {args.output}")
        print("You can load this later with vna.load_calibration(path).")

    finally:
        vna.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
