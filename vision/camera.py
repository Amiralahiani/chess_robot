import cv2


class Camera:
    def __init__(self, cam_id=0, width=None, height=None, fps=None, backend=None):
        self.cam_id = cam_id
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend
        self._tried_dshow = False
        self.cap = None

        self._open_capture()
        self._apply_settings()

        if not self._test_read():
            if not self._fallback_backend():
                raise RuntimeError("Camera not available or no frames returned")

    def _open_capture(self):
        if self.backend is None:
            self.cap = cv2.VideoCapture(self.cam_id)
        else:
            self.cap = cv2.VideoCapture(self.cam_id, self.backend)

    def _apply_settings(self):
        if self.width is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps is not None:
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

    def _test_read(self):
        if self.cap is None or not self.cap.isOpened():
            return False
        ret, _ = self.cap.read()
        return bool(ret)

    def _fallback_backend(self):
        if self._tried_dshow:
            return False
        if isinstance(self.cam_id, str):
            return False
        if not hasattr(cv2, "CAP_DSHOW"):
            return False

        self._tried_dshow = True
        if self.cap is not None:
            self.cap.release()

        self.backend = cv2.CAP_DSHOW
        self._open_capture()
        self._apply_settings()
        return self._test_read()

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            if self._fallback_backend():
                ret, frame = self.cap.read()
            if not ret:
                raise RuntimeError("Camera frame not available")
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
