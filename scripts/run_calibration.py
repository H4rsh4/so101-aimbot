"""Teach pad home from the current arm pose (robot-only, no camera)."""

from __future__ import annotations

import argparse

from so101_aimbot.planning.calibrate import (
    load_calibration,
    set_cursor_px_per_inch,
    set_cursor_scale_from_travel,
    set_max_radius_mm,
    teach_pad_home,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teach-home",
        action="store_true",
        help="Capture home / contact Z / tip orientation from the live arm pose.",
    )
    parser.add_argument(
        "--max-radius-mm",
        type=float,
        default=None,
        help="Write max_radius_mm into configs/robot.yaml.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="With --teach-home, print taught values without writing robot.yaml.",
    )
    parser.add_argument(
        "--cursor-px-per-inch",
        type=float,
        default=None,
        help="Write cursor pixels per inch of mouse travel into configs/mouse.yaml.",
    )
    parser.add_argument(
        "--cursor-px-per-inch-y",
        type=float,
        default=None,
        help="Vertical gain when it differs from --cursor-px-per-inch.",
    )
    parser.add_argument(
        "--mouse-mm",
        type=float,
        default=None,
        help="Pad millimetres travelled in a manual calibration move.",
    )
    parser.add_argument(
        "--cursor-px",
        type=float,
        default=None,
        help="Cursor pixels produced by --mouse-mm.",
    )
    parser.add_argument(
        "--mouse-mm-y",
        type=float,
        default=None,
        help="Vertical pad millimetres, if the vertical gain differs.",
    )
    parser.add_argument(
        "--cursor-px-y",
        type=float,
        default=None,
        help="Vertical cursor pixels produced by --mouse-mm-y.",
    )
    args = parser.parse_args()

    if args.max_radius_mm is not None:
        set_max_radius_mm(args.max_radius_mm)
        print(f"Updated max_radius_mm={args.max_radius_mm}")

    if args.teach_home:
        taught = teach_pad_home(save=not args.no_save)
        print("Taught pad home:")
        for key, value in taught.items():
            print(f"  {key}: {value}")
        return

    if args.cursor_px_per_inch is not None or args.mouse_mm is not None or args.cursor_px is not None:
        if args.cursor_px_per_inch is not None and (
            args.mouse_mm is not None or args.cursor_px is not None
        ):
            parser.error("use either --cursor-px-per-inch or --mouse-mm with --cursor-px")
        if args.cursor_px_per_inch is not None:
            cal = set_cursor_px_per_inch(
                args.cursor_px_per_inch,
                args.cursor_px_per_inch_y,
            )
        else:
            if args.mouse_mm is None or args.cursor_px is None:
                parser.error("--mouse-mm and --cursor-px must be set together")
            cal = set_cursor_scale_from_travel(
                args.mouse_mm,
                args.cursor_px,
                args.mouse_mm_y,
                args.cursor_px_y,
            )
        _print_cursor_calibration(cal, saved=True)
        return

    if args.cursor_px_per_inch_y is not None or args.mouse_mm_y is not None or args.cursor_px_y is not None:
        parser.error("vertical calibration needs --cursor-px-per-inch or --mouse-mm and --cursor-px")

    if args.max_radius_mm is None:
        _print_cursor_calibration(load_calibration(), saved=False)


def _print_cursor_calibration(cal, *, saved: bool) -> None:
    label = "Saved mouse↔cursor calibration:" if saved else "Mouse↔cursor calibration:"
    print(
        f"{label}\n"
        f"  px_per_mm_x={cal.px_per_mm_x}\n"
        f"  px_per_mm_y={cal.px_per_mm_y}\n"
        f"  cursor_px_per_inch_x={cal.px_per_mm_x * 25.4}\n"
        f"  cursor_px_per_inch_y={cal.px_per_mm_y * 25.4}\n"
    )


if __name__ == "__main__":
    main()
