import cv2
import numpy as np

class Calibration:
    def __init__(self, board_pixels=800):
        self.homography = None
        self.board_pixels = board_pixels
        self._last_inner = None
        self._stable_count = 0
        self._miss_count = 0

    def compute_homography(self, src_pts, dst_pts):
        self.homography, _ = cv2.findHomography(src_pts, dst_pts)
        return self.homography is not None

    def load(self, path):
        try:
            self.homography = np.load(path)
            return self.homography is not None
        except Exception:
            self.homography = None
            return False

    def save(self, path):
        if self.homography is None:
            raise RuntimeError("Homography not computed")
        np.save(path, self.homography)

    def warp(self, frame):
        if self.homography is None:
            raise RuntimeError("Homography not computed")
        return cv2.warpPerspective(frame, self.homography, (self.board_pixels, self.board_pixels))

    def _extrapolate_corners(self, inner):
        rows, cols = inner.shape[:2]
        full = np.zeros((rows + 2, cols + 2, 2), dtype=np.float32)
        full[1:-1, 1:-1] = inner

        for r in range(1, rows + 1):
            full[r, 0] = full[r, 1] - (full[r, 2] - full[r, 1])
            full[r, -1] = full[r, -2] + (full[r, -2] - full[r, -3])

        for c in range(cols + 2):
            full[0, c] = full[1, c] - (full[2, c] - full[1, c])
            full[-1, c] = full[-2, c] + (full[-2, c] - full[-3, c])

        return full

    def _find_corners_multi(self, gray, pattern_size, flags):
        # Try raw and equalized, and a few scales
        for use_eq in (False, True):
            work = cv2.equalizeHist(gray) if use_eq else gray
            for scale in (1.0, 0.75, 0.5):
                if scale != 1.0:
                    resized = cv2.resize(work, None, fx=scale, fy=scale)
                else:
                    resized = work

                found, corners = cv2.findChessboardCorners(resized, pattern_size, flags)
                if not found and hasattr(cv2, "findChessboardCornersSB"):
                    found, corners = cv2.findChessboardCornersSB(resized, pattern_size)
                if found:
                    if scale != 1.0:
                        corners = corners / scale
                    return True, corners
        return False, None

    def auto_calibrate(
        self,
        frame,
        pattern_size=(7, 7),
        stable_frames=8,
        move_threshold=3.0,
        preview=False,
        preview_scale=1.0,
    ):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
            + cv2.CALIB_CB_FILTER_QUADS
        )
        found, corners = self._find_corners_multi(gray, pattern_size, flags)
        if not found:
            self._miss_count += 1
            if self._miss_count > 10:
                self._stable_count = 0
                self._last_inner = None
                self._miss_count = 0
            if preview:
                disp = frame if preview_scale == 1.0 else cv2.resize(frame, None, fx=preview_scale, fy=preview_scale)
                cv2.putText(
                    disp,
                    "Calibration: corners not found",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("Calibration", disp)
                cv2.waitKey(1)
            return False

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        rows = pattern_size[1]
        cols = pattern_size[0]
        inner = corners.reshape(rows, cols, 2)

        if self._last_inner is not None:
            dist = np.mean(np.linalg.norm(inner - self._last_inner, axis=2))
            if dist < move_threshold:
                self._stable_count += 1
            else:
                self._stable_count = 1
        else:
            self._stable_count = 1

        self._last_inner = inner
        if self._stable_count < stable_frames:
            if preview:
                disp = frame.copy()
                cv2.drawChessboardCorners(disp, pattern_size, corners, True)
                disp = disp if preview_scale == 1.0 else cv2.resize(disp, None, fx=preview_scale, fy=preview_scale)
                cv2.putText(
                    disp,
                    f"Calibration: stabilizing ({self._stable_count}/{stable_frames})",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Calibration", disp)
                cv2.waitKey(1)
            return False

        full = self._extrapolate_corners(inner)
        src_pts = np.array(
            [full[0, 0], full[0, -1], full[-1, -1], full[-1, 0]], dtype=np.float32
        )
        dst_pts = np.array(
            [
                [0, 0],
                [self.board_pixels - 1, 0],
                [self.board_pixels - 1, self.board_pixels - 1],
                [0, self.board_pixels - 1],
            ],
            dtype=np.float32,
        )
        ok = self.compute_homography(src_pts, dst_pts)
        if preview:
            disp = frame.copy()
            cv2.drawChessboardCorners(disp, pattern_size, corners, True)
            disp = disp if preview_scale == 1.0 else cv2.resize(disp, None, fx=preview_scale, fy=preview_scale)
            cv2.putText(
                disp,
                "Calibration: OK",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Calibration", disp)
            cv2.waitKey(1)
        return ok
