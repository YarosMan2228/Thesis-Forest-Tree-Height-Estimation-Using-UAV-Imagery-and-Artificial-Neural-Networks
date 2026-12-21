"""Ground-plane alignment and camera calibration for gimbal-less drones (journal 370); no model weights needed."""
import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from treeheight.inference import drone  # noqa: E402

F, W, H_IMG = 1371.0, 1920, 1080
K = np.array([[F, 0.0, (W - 1) / 2], [0.0, F, (H_IMG - 1) / 2], [0.0, 0.0, 1.0]])


def _rot(roll_deg, pitch_deg, yaw_deg):
    return cv2.Rodrigues(np.radians([roll_deg, pitch_deg, yaw_deg]))[0]


def _project(points_world, centre, r_cam_to_world):
    """World (X east, Y south, D down from the flight level) -> pixels of a camera at ``centre`` (x right, y down, z = D)."""
    cam = (points_world - centre) @ r_cam_to_world  # R^T (P - C) for row vectors
    return np.c_[cam[:, 0] / cam[:, 2], cam[:, 1] / cam[:, 2]] * F + K[:2, 2]


def _scene(rng, altitude=50.0, n_ground=250, n_canopy=900):
    ground = np.c_[rng.uniform(-30, 30, n_ground), rng.uniform(-18, 18, n_ground), np.full(n_ground, altitude)]
    heights = rng.uniform(5, 25, n_canopy)
    canopy = np.c_[rng.uniform(-30, 30, n_canopy), rng.uniform(-18, 18, n_canopy), altitude - heights]
    return ground, canopy, heights


def _matches(rng, pts, cam_a, cam_b, noise=0.3):
    pa = _project(pts, *cam_a) + rng.normal(0, noise, (len(pts), 2))
    pb = _project(pts, *cam_b) + rng.normal(0, noise, (len(pts), 2))
    keep = (pa[:, 0] > 0) & (pa[:, 0] < W) & (pa[:, 1] > 0) & (pa[:, 1] < H_IMG) & (pb[:, 0] > 0) & (pb[:, 0] < W) & (pb[:, 1] > 0) & (pb[:, 1] < H_IMG)
    return pd.DataFrame({"xa": pa[keep, 0], "ya": pa[keep, 1], "xb": pb[keep, 0], "yb": pb[keep, 1]}), keep


def test_ground_alignment_separates_camera_rotation_from_translation():
    rng = np.random.default_rng(0)
    altitude, baseline = 50.0, 6.0
    ground, canopy, heights = _scene(rng, altitude)
    pts = np.r_[ground, canopy]
    # camera B moved 6 m north (image up) and tilted like a hovering toy drone; canopy points outnumber ground points 3.6:1
    cam_a = (np.zeros(3), _rot(0.8, -0.5, 0.0))
    cam_b = (np.array([0.0, -baseline, 0.0]), _rot(-1.2, 1.5, 2.0))
    m, keep = _matches(rng, pts, cam_a, cam_b)
    meta = drone.DroneFrameMeta(path="a", width=W, height=H_IMG)
    geom = drone.solve_pair_geometry_ground(meta, meta, m, altitude_m=altitude, camera_matrix=K)
    # translation-only ground disparity f*B/H and baseline direction (image up), whatever the tilt
    assert geom.align == "ground" and geom.source == "ground_homography"
    assert geom.ground_disparity_px == pytest.approx(F * baseline / altitude, rel=0.02)
    assert geom.baseline_m == pytest.approx(baseline, rel=0.02)
    assert geom.direction_xy[1] < -0.99
    assert 1.0 < geom.rotation_deg < 4.0 and geom.normal_tilt_deg < 3.0
    assert geom.n_ground_inliers >= 0.8 * keep[: len(ground)].sum()
    # residual parallax after the ground alignment gives the heights back: h = H p / (d_g + p)
    par = drone.ground_parallax_matches(m, geom)
    d = -(par["dx"] * geom.direction_xy[0] + par["dy"] * geom.direction_xy[1])
    p = d - geom.ground_disparity_px
    h_est = altitude * p / (geom.ground_disparity_px + p)
    xy = m[["xa", "ya"]].to_numpy()
    truth = np.r_[np.zeros(len(ground)), heights][keep]
    lut = {(round(x, 6), round(y, 6)): t for (x, y), t in zip(xy, truth)}
    t_par = np.array([lut[(round(x, 6), round(y, 6))] for x, y in par[["xa", "ya"]].to_numpy()])
    tall = t_par > 5
    assert np.median(np.abs(h_est[tall] - t_par[tall]) / t_par[tall]) < 0.03
    assert np.median(np.abs(h_est[t_par == 0])) < 0.3


def test_translation_only_path_takes_a_camera_rotation_for_baseline():
    """Bare ground, camera B pitched by 2 deg: the dominant shift of the original path contains f * 2 deg ~ 48 px of
    rotation, the ground-aligned path recovers the translation alone."""
    rng = np.random.default_rng(4)
    ground, _, _ = _scene(rng, n_canopy=0)
    m, _ = _matches(rng, ground, (np.zeros(3), np.eye(3)), (np.array([0.0, -6.0, 0.0]), _rot(2.0, 0.0, 0.0)))
    meta = drone.DroneFrameMeta(path="a", width=W, height=H_IMG, focal_px=F)
    d_true = F * 6.0 / 50.0
    shifted = drone.solve_pair_geometry(meta, meta, m, altitude_m=50.0)
    aligned = drone.solve_pair_geometry_ground(meta, meta, m, altitude_m=50.0, camera_matrix=K)
    assert abs(shifted.ground_disparity_px / d_true - 1.0) > 0.2
    assert aligned.ground_disparity_px == pytest.approx(d_true, rel=0.01)


def test_ground_alignment_rejects_large_rotation():
    rng = np.random.default_rng(1)
    ground, canopy, _ = _scene(rng)
    m, _ = _matches(rng, np.r_[ground, canopy], (np.zeros(3), np.eye(3)), (np.array([0.0, -6.0, 0.0]), _rot(0.0, 0.0, 14.0)))
    meta = drone.DroneFrameMeta(path="a", width=W, height=H_IMG)
    with pytest.raises(ValueError, match="rotation"):
        drone.solve_pair_geometry_ground(meta, meta, m, altitude_m=50.0, camera_matrix=K)


def _board_views(rng, dist, board=(9, 6), square=0.025, n=14):
    objp = np.zeros((board[0] * board[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2) * square
    objp[:, :2] -= objp[:, :2].mean(0)
    views = []
    while len(views) < n:
        rvec = np.radians(rng.uniform(-35, 35, 3)) * np.array([1, 1, 0.3])
        tvec = np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.07, 0.07), rng.uniform(0.35, 0.6)])
        img, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        img = img.reshape(-1, 2)
        if (img[:, 0].min() > 5) and (img[:, 0].max() < W - 5) and (img[:, 1].min() > 5) and (img[:, 1].max() < H_IMG - 5):
            views.append(img + rng.normal(0, 0.1, img.shape))
    return views


def test_calibration_recovers_intrinsics_and_undistorts_points(tmp_path):
    rng = np.random.default_rng(2)
    dist = np.array([-0.15, 0.03, 0.0, 0.0, 0.0])
    calib = drone.calibrate_from_points(_board_views(rng, dist), (W, H_IMG))
    assert calib.fx == pytest.approx(F, rel=0.01) and calib.cy == pytest.approx(K[1, 2], abs=5)
    assert calib.dist[0] == pytest.approx(-0.15, abs=0.02) and calib.rms_px < 0.3
    loaded = drone.CameraCalibration.load(calib.save(tmp_path / "camera.json"))
    assert loaded == calib
    # a distorted pixel maps back onto the ideal pinhole projection
    truth = drone.CameraCalibration(W, H_IMG, F, F, K[0, 2], K[1, 2], tuple(dist))
    ray = np.array([[0.4, -0.25, 1.0]])
    distorted, _ = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), K, dist)
    ideal = ray[:, :2] / ray[:, 2:] * F + K[:2, 2]
    assert np.allclose(truth.undistort_points(distorted.reshape(-1, 2)), ideal, atol=0.05)
    with pytest.raises(ValueError, match="differs from the calibration"):
        truth.undistort_image(np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError, match="usable chessboard"):
        drone.calibrate_from_points(_board_views(rng, dist, n=3), (W, H_IMG))


def test_board_corners_are_found_on_a_rendered_board(tmp_path):
    from PIL import Image

    sq, board = 40, (9, 6)
    img = np.full((600, 800), 255, np.uint8)
    for i in range(board[0] + 1):
        for j in range(board[1] + 1):
            if (i + j) % 2 == 0:
                img[100 + j * sq : 100 + (j + 1) * sq, 150 + i * sq : 150 + (i + 1) * sq] = 0
    Image.fromarray(np.stack([img] * 3, -1)).save(tmp_path / "board.png")
    corners, size, used = drone.find_board_corners([tmp_path / "board.png"], board)
    assert size == (800, 600) and len(used) == 1 and corners[0].shape == (54, 2)
    assert np.allclose(np.sort(corners[0][:, 0])[[0, -1]], [150 + sq - 0.5, 150 + 9 * sq - 0.5], atol=1.0)


def test_downscaled_patches_are_antialiased_and_native_patches_unchanged():
    rng = np.random.default_rng(3)
    img = (rng.random((700, 700, 3)) * 255).astype(np.uint8)
    native = drone.extract_aligned_patch(img, (350, 350), 0.3, 1.0, 128)
    m = drone._patch_to_image_matrix((350, 350), 0.3, 1.0, 128)
    plain = cv2.warpAffine(img, m[:2], (128, 128), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    assert np.allclose(native, np.transpose(plain, (2, 0, 1)) / 255.0, atol=1e-6)
    down = drone.extract_aligned_patch(img, (350, 350), 0.3, 2.5, 128)
    assert down.std() < 0.6 * native.std()  # white noise: an anti-aliased 2.5x reduction averages ~6 pixels
    same = drone.extract_homography_patch(img, np.eye(3), (350, 350), 0.3, 2.5, 128)
    assert np.allclose(same, down, atol=1e-6)
