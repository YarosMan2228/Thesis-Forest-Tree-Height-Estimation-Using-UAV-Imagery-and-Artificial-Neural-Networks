"""Tree height measured with the drone itself (author's idea, 17.10.2026): a nadir "mark" frame above the tree gives its
position, a side frame with the camera near horizontal gives the height of the top above the take-off point."""
import math
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import side_view_height as svh  # noqa: E402
import uav_mock_flight as mock  # noqa: E402

F = 1906.25


def test_top_on_the_centre_line_of_a_level_camera_is_at_drone_height():
    assert svh.top_height(h_cam=18.4, pitch_deg=0.0, v_px=1500.0, cy=1500.0, f_px=F, dist_m=12.0) == pytest.approx(18.4)


def test_top_above_the_centre_adds_distance_times_pixel_angle():
    h = svh.top_height(h_cam=15.0, pitch_deg=0.0, v_px=1400.0, cy=1500.0, f_px=F, dist_m=10.0)
    assert h == pytest.approx(15.0 + 10.0 * 100.0 / F)


def test_gimbal_pitch_and_pixel_angle_add():
    h = svh.top_height(h_cam=20.0, pitch_deg=-5.0, v_px=1500.0 - F * math.tan(math.radians(2.0)), cy=1500.0, f_px=F, dist_m=20.0)
    assert h == pytest.approx(20.0 + 20.0 * math.tan(math.radians(-3.0)))


def test_base_offset_is_removed():
    assert svh.top_height(16.0, 0.0, 1500.0, 1500.0, F, 10.0, base_offset_m=1.5) == pytest.approx(14.5)


def test_distance_error_matters_only_off_the_centre_line():
    centred = svh.height_range(16.0, 0.0, 1500.0, 1500.0, F, 10.0, dist_err_m=2.0)
    assert centred[1] - centred[0] == pytest.approx(0.0, abs=1e-9)
    off = svh.height_range(16.0, 0.0, 1000.0, 1500.0, F, 10.0, dist_err_m=2.0)
    assert off[1] - off[0] == pytest.approx(2 * 2.0 * 500.0 / F)


def _xmp(alt, pitch) -> bytes:
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
            f'drone-dji:RelativeAltitude="+{alt:.2f}" drone-dji:GimbalPitchDegree="{pitch:.2f}" drone-dji:FlightYawDegree="0.00" '
            'drone-dji:GimbalYawDegree="0.00" drone-dji:GimbalRollDegree="+0.00"/></rdf:RDF></x:xmpmeta>').encode()


def _photo(path: Path, dn_m: float, alt: float, pitch: float) -> Path:
    exif = mock.exif_bytes("FC9470", 3.05, 16, 57.0 + dn_m / 111320.0, 24.14, 70.0, "2026:10:18 12:00:00")
    Image.new("RGB", (4000, 3000), (90, 120, 60)).save(path, "JPEG", exif=exif, xmp=_xmp(alt, pitch))
    return path


def test_cli_reads_heights_angles_and_distance_from_the_photos(tmp_path):
    _photo(tmp_path / "mark.JPG", 0.0, 50.0, -90.0)
    _photo(tmp_path / "side.JPG", 12.0, 17.0, 0.0)
    rows = tmp_path / "trees.csv"
    rows.write_text("tree,mark_photo,side_photo,top_v\nM1,mark.JPG,side.JPG,1400\nM2,mark.JPG,side.JPG,\n")
    out = tmp_path / "heights.csv"
    t = svh.main([str(rows), "--photos", str(tmp_path), "--out", str(out)]).set_index("tree")
    assert t.loc["M1", "dist_m"] == pytest.approx(12.0, abs=0.05)
    assert t.loc["M1", "height_m"] == pytest.approx(17.0 + 12.0 * 100.0 / F, abs=0.02)
    assert t.loc["M2", "height_m"] == pytest.approx(17.0) and not t.loc["M2", "top_clicked"]
    assert t.loc["M2", "height_hi_m"] - t.loc["M2", "height_lo_m"] > 0  # unclicked top: assumed centred, with a pixel margin
    assert t.loc["M1", "side_pitch_deg"] == pytest.approx(0.0)
    with pytest.raises(FileExistsError):
        svh.main([str(rows), "--photos", str(tmp_path), "--out", str(out)])


def test_cli_rejects_a_mark_photo_that_does_not_look_down(tmp_path):
    _photo(tmp_path / "mark.JPG", 0.0, 50.0, -60.0)
    _photo(tmp_path / "side.JPG", 12.0, 17.0, 0.0)
    rows = tmp_path / "trees.csv"
    rows.write_text("tree,mark_photo,side_photo,top_v\nM1,mark.JPG,side.JPG,1500\n")
    with pytest.raises(ValueError, match="nadir"):
        svh.main([str(rows), "--photos", str(tmp_path), "--out", str(tmp_path / "h.csv")])
