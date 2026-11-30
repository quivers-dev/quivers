"""Execute the checked QVR and independent calculations from both demos."""

from pathlib import Path
from runpy import run_path

from quivers.cli.check import check_file


def test_adoption_demos() -> None:
    demos = Path(__file__).resolve().parents[1] / "demos"
    calibration = demos / "calibration"
    device_faults = demos / "device-faults"
    for source in (
        calibration / "calibration.qvr",
        device_faults / "device_faults.qvr",
    ):
        assert check_file(source) == []
    run_path(str(calibration / "check.py"))["check_calibration"]()
    run_path(str(device_faults / "check.py"))["check_device_faults"]()
