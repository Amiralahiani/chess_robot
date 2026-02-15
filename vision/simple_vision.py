import time
import cv2
import numpy as np
import os


class SimpleVision:
    EMPTY = "empty"
    GOLD = "gold"
    SILVER = "silver"
    UNKNOWN = "unknown"

    def __init__(
        self,
        board_pixels=800,
        origin="a1_bottom_left",
        stable_frames=5,
        max_diffs=4,
    ):
        self.board_pixels = board_pixels
        self.origin = origin
        self.stable_frames = stable_frames
        self.max_diffs = max_diffs

        # Chessboard detection
        self.pattern_size = (7, 7)
        self.board_smooth_alpha = 0.35
        self.max_missed_frames = 12
        self._missed_frames = 0
        self.full_corners = None
        self.board_found = False

        # Occupancy from empty-board baseline
        self.empty_delta_min = 20.0
        self.empty_delta_mad_k = 2.2
        self.empty_baseline_scores = None
        self.empty_model_ready = False

        # Piece color model (gold/silver) from live calibration
        self.piece_centers = None  # shape (2, 5) for [h,s,v,a,b]
        self.gold_center_idx = None
        self.silver_center_idx = None
        self.piece_model_ready = False

        # Runtime outputs
        self.current_state = None
        self.last_state = None
        self.last_state_id = 0
        self.last_changed = None
        self.last_changed_squares = None
        self.last_counts = {self.EMPTY: 64}
        self.last_move = None

        # State stabilization
        self._candidate_state = None
        self._candidate_count = 0
        self._reference_state = None
        self._change_in_progress = False
        self._pending_state = None
        self._pending_count = 0

        # Display options
        self.show_square_names = False

        # Robot movement phase (ignore CV updates while robot arm moves)
        self.robot_phase = False
        self.robot_motion_seen = False
        self.robot_motion_threshold = 7.0
        self.robot_stable_frames = 8
        self._robot_prev_gray = None
        self._robot_stable_count = 0
        self.await_reference_sync = False

        # Debug
        self.debug = False
        self.debug_min_interval = 0.8
        self._last_debug = 0.0

    def _debug(self, message, force=False):
        if not self.debug:
            return
        now = time.time()
        if force or (now - self._last_debug) >= self.debug_min_interval:
            print(message)
            self._last_debug = now

    def _center_crop(self, img, margin=0.12):
        h, w = img.shape[:2]
        dy = int(h * margin)
        dx = int(w * margin)
        return img[dy:h - dy, dx:w - dx]

    def _prepare_gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _pos_to_square(self, row, col):
        files = "abcdefgh"
        file_char = files[col]
        rank = 8 - row if self.origin == "a1_bottom_left" else 1 + row
        return f"{file_char}{rank}"

    def _square_to_pos(self, square):
        files = "abcdefgh"
        col = files.index(square[0])
        rank = int(square[1])
        row = 8 - rank if self.origin == "a1_bottom_left" else rank - 1
        return row, col

    def _find_corners_multi(self, gray):
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
            + cv2.CALIB_CB_FILTER_QUADS
            + cv2.CALIB_CB_FAST_CHECK
        )

        for use_eq in (False, True):
            work = cv2.equalizeHist(gray) if use_eq else gray
            for scale in (1.0, 0.75, 0.5):
                img = work if scale == 1.0 else cv2.resize(work, None, fx=scale, fy=scale)
                found, corners = cv2.findChessboardCorners(img, self.pattern_size, flags)
                if not found and hasattr(cv2, "findChessboardCornersSB"):
                    found, corners = cv2.findChessboardCornersSB(img, self.pattern_size)
                if found:
                    if scale != 1.0:
                        corners = corners / scale
                    return True, corners

        return False, None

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

    def _update_board_geometry(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = self._find_corners_multi(gray)

        if not found:
            self._missed_frames += 1
            if self._missed_frames > self.max_missed_frames:
                self.full_corners = None
                self.board_found = False
            return self.board_found

        self._missed_frames = 0

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        rows = self.pattern_size[1]
        cols = self.pattern_size[0]
        inner = corners.reshape(rows, cols, 2)
        full = self._extrapolate_corners(inner)

        if self.full_corners is None:
            self.full_corners = full
        else:
            a = self.board_smooth_alpha
            self.full_corners = (1.0 - a) * self.full_corners + a * full

        self.board_found = True
        return True

    def _extract_square_tiles(self, frame, tile_size=72):
        if self.full_corners is None:
            return {}, {}

        tiles = {}
        infos = {}
        dst = np.array(
            [[0, 0], [tile_size - 1, 0], [tile_size - 1, tile_size - 1], [0, tile_size - 1]],
            dtype=np.float32,
        )

        for row in range(8):
            for col in range(8):
                quad = np.array(
                    [
                        self.full_corners[row, col],
                        self.full_corners[row, col + 1],
                        self.full_corners[row + 1, col + 1],
                        self.full_corners[row + 1, col],
                    ],
                    dtype=np.float32,
                )

                M = cv2.getPerspectiveTransform(quad, dst)
                tile = cv2.warpPerspective(frame, M, (tile_size, tile_size))
                pos = (row, col)
                tiles[pos] = tile
                infos[pos] = {
                    "quad": quad,
                    "center": (int(np.mean(quad[:, 0])), int(np.mean(quad[:, 1]))),
                    "name": self._pos_to_square(row, col),
                }

        return tiles, infos

    def _square_features(self, tile):
        roi = self._center_crop(tile, margin=0.12)
        blur = cv2.GaussianBlur(roi, (5, 5), 0)

        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

        edges = cv2.Canny(gray, 50, 140)
        edge_density = float(np.count_nonzero(edges) / max(edges.size, 1))
        gray_std = float(np.std(gray))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        a = lab[:, :, 1]
        b = lab[:, :, 2]

        valid = v > 30
        if np.count_nonzero(valid) < 25:
            valid = np.ones_like(v, dtype=bool)

        h_mean = float(np.mean(h[valid]))
        s_mean = float(np.mean(s[valid]))
        v_mean = float(np.mean(v[valid]))
        a_mean = float(np.mean(a[valid]))
        b_mean = float(np.mean(b[valid]))

        highlight_ratio = float(np.count_nonzero(v > 180) / max(v.size, 1))

        occupancy_score = (
            edge_density * 920.0
            + gray_std * 2.1
            + s_mean * 0.42
            + lap_var * 0.10
            + highlight_ratio * 35.0
        )

        vector = np.array([h_mean, s_mean, v_mean, a_mean, b_mean], dtype=np.float32)
        return {
            "occupancy_score": occupancy_score,
            "vector": vector,
            "hsv": hsv,
            "lab": lab,
        }

    def _build_features_map(self, frame):
        tiles, infos = self._extract_square_tiles(frame)
        if not tiles:
            return None, None
        features_map = {pos: self._square_features(tile) for pos, tile in tiles.items()}
        return features_map, infos

    def _occupied_map_from_baseline(self, features_map):
        if not self.empty_model_ready or not self.empty_baseline_scores:
            # Fallback if baseline not ready yet
            scores = np.array([feat["occupancy_score"] for feat in features_map.values()], dtype=np.float32)
            median = float(np.median(scores)) if scores.size else 0.0
            mad = float(np.median(np.abs(scores - median))) + 1e-6 if scores.size else 1.0
            threshold = max(self.empty_delta_min, median + self.empty_delta_mad_k * mad)
            occupied = {pos: (feat["occupancy_score"] >= threshold) for pos, feat in features_map.items()}
            delta_map = {pos: feat["occupancy_score"] for pos, feat in features_map.items()}
            return occupied, delta_map, threshold

        delta_map = {}
        for pos, feat in features_map.items():
            base_score = self.empty_baseline_scores.get(pos, 0.0)
            delta_map[pos] = feat["occupancy_score"] - base_score

        deltas = np.array(list(delta_map.values()), dtype=np.float32)
        median = float(np.median(deltas)) if deltas.size else 0.0
        mad = float(np.median(np.abs(deltas - median))) + 1e-6 if deltas.size else 1.0
        threshold = max(self.empty_delta_min, median + self.empty_delta_mad_k * mad)
        occupied = {pos: (delta_map[pos] >= threshold) for pos in delta_map}
        return occupied, delta_map, threshold

    def _gold_score(self, center):
        h, s, v, _, b = center
        hue = max(0.0, 45.0 - abs(h - 24.0))
        warm = max(0.0, b - 128.0)
        return hue * 1.7 + s * 0.55 + warm * 0.75 + v * 0.12

    def _classify_piece_from_model(self, feat):
        if not self.piece_model_ready or self.piece_centers is None:
            return self.UNKNOWN

        vec = feat["vector"]
        d0 = float(np.linalg.norm(vec - self.piece_centers[0]))
        d1 = float(np.linalg.norm(vec - self.piece_centers[1]))
        idx = 0 if d0 <= d1 else 1

        if idx == self.gold_center_idx:
            return self.GOLD
        if idx == self.silver_center_idx:
            return self.SILVER
        return self.UNKNOWN

    def capture_empty_baseline(self, frame):
        if not self._update_board_geometry(frame):
            return False, "Echec baseline vide: echiquier non detecte"

        features_map, _ = self._build_features_map(frame)
        if not features_map:
            return False, "Echec baseline vide: impossible d'extraire les cases"

        self.empty_baseline_scores = {
            pos: feat["occupancy_score"] for pos, feat in features_map.items()
        }
        self.empty_model_ready = True
        self.last_state = None
        self.current_state = None
        self._candidate_state = None
        self._candidate_count = 0
        self._reference_state = None
        self._change_in_progress = False
        self._pending_state = None
        self._pending_count = 0
        self.robot_phase = False
        self.robot_motion_seen = False
        self._robot_prev_gray = None
        self._robot_stable_count = 0
        self.await_reference_sync = False
        self.last_move = None
        self._debug("Empty baseline captured", force=True)
        return True, "Baseline vide capture"

    def calibrate_piece_colors(self, frame):
        if not self.empty_model_ready:
            return False, "Fais d'abord baseline vide (touche E)"

        if not self._update_board_geometry(frame):
            return False, "Echec calibration couleurs: echiquier non detecte"

        features_map, _ = self._build_features_map(frame)
        if not features_map:
            return False, "Echec calibration couleurs: impossible d'extraire les cases"

        occupied, _, _ = self._occupied_map_from_baseline(features_map)
        vectors = [features_map[pos]["vector"] for pos, occ in occupied.items() if occ]

        if len(vectors) < 8:
            return False, "Pas assez de pieces detectees pour calibrer (min 8)"

        data = np.array(vectors, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
        _, labels, centers = cv2.kmeans(data, 2, None, criteria, 12, cv2.KMEANS_PP_CENTERS)
        _ = labels

        score0 = self._gold_score(centers[0])
        score1 = self._gold_score(centers[1])
        gold_idx = 0 if score0 >= score1 else 1
        silver_idx = 1 - gold_idx

        self.piece_centers = centers
        self.gold_center_idx = gold_idx
        self.silver_center_idx = silver_idx
        self.piece_model_ready = True
        self.last_state = None
        self.current_state = None
        self._candidate_state = None
        self._candidate_count = 0
        self._reference_state = None
        self._change_in_progress = False
        self._pending_state = None
        self._pending_count = 0
        self.robot_phase = False
        self.robot_motion_seen = False
        self._robot_prev_gray = None
        self._robot_stable_count = 0
        self.await_reference_sync = False
        self.last_move = None

        return True, "Calibration couleurs capturee (gold/silver)"

    def _build_state_from_frame(self, frame):
        features_map, infos = self._build_features_map(frame)
        if not features_map:
            return None, None

        occupied, _, threshold = self._occupied_map_from_baseline(features_map)
        state = {}

        for pos, occ in occupied.items():
            if not occ:
                state[pos] = self.EMPTY
            else:
                state[pos] = self._classify_piece_from_model(features_map[pos])

        self._debug(f"Occupied threshold: {threshold:.2f}")
        return state, infos

    def _count_state(self, state):
        counts = {self.EMPTY: 0}
        for value in state.values():
            counts[value] = counts.get(value, 0) + 1
        if self.EMPTY not in counts:
            counts[self.EMPTY] = 0
        return counts

    def _scores_dict_to_array(self, scores_dict):
        arr = np.zeros((8, 8), dtype=np.float32)
        if not scores_dict:
            return arr
        for (row, col), value in scores_dict.items():
            arr[row, col] = float(value)
        return arr

    def _scores_array_to_dict(self, scores_array):
        scores = {}
        if scores_array is None or scores_array.shape != (8, 8):
            return scores
        for row in range(8):
            for col in range(8):
                scores[(row, col)] = float(scores_array[row, col])
        return scores

    def save_calibration(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        empty_scores = self._scores_dict_to_array(self.empty_baseline_scores)
        piece_centers = self.piece_centers if self.piece_centers is not None else np.empty((0, 5), dtype=np.float32)
        gold_idx = int(self.gold_center_idx) if self.gold_center_idx is not None else -1
        silver_idx = int(self.silver_center_idx) if self.silver_center_idx is not None else -1

        np.savez(
            path,
            empty_scores=empty_scores,
            piece_centers=piece_centers,
            gold_idx=np.int32(gold_idx),
            silver_idx=np.int32(silver_idx),
            empty_ready=np.int32(1 if self.empty_model_ready else 0),
            piece_ready=np.int32(1 if self.piece_model_ready else 0),
        )
        return True

    def load_calibration(self, path):
        if not os.path.exists(path):
            return False
        try:
            data = np.load(path, allow_pickle=False)
            empty_scores_arr = data.get("empty_scores", None)
            piece_centers = data.get("piece_centers", None)
            gold_idx = int(data.get("gold_idx", -1))
            silver_idx = int(data.get("silver_idx", -1))
            empty_ready = int(data.get("empty_ready", 0)) == 1
            piece_ready = int(data.get("piece_ready", 0)) == 1

            self.empty_baseline_scores = self._scores_array_to_dict(empty_scores_arr)
            self.empty_model_ready = empty_ready and len(self.empty_baseline_scores) == 64

            if piece_centers is not None and piece_centers.shape == (2, 5) and gold_idx in (0, 1) and silver_idx in (0, 1):
                self.piece_centers = piece_centers.astype(np.float32)
                self.gold_center_idx = gold_idx
                self.silver_center_idx = silver_idx
                self.piece_model_ready = piece_ready
            else:
                self.piece_centers = None
                self.gold_center_idx = None
                self.silver_center_idx = None
                self.piece_model_ready = False

            # Reset runtime tracking whenever a model is loaded.
            self.current_state = None
            self.last_state = None
            self.last_state_id = 0
            self.last_changed = None
            self.last_changed_squares = None
            self.last_counts = {self.EMPTY: 64}
            self.last_move = None
            self._candidate_state = None
            self._candidate_count = 0
            self._reference_state = None
            self._change_in_progress = False
            self._pending_state = None
            self._pending_count = 0
            self.robot_phase = False
            self.robot_motion_seen = False
            self._robot_prev_gray = None
            self._robot_stable_count = 0
            self.await_reference_sync = False

            return self.empty_model_ready and self.piece_model_ready
        except Exception:
            return False

    def _states_equal(self, a, b):
        if a is None or b is None:
            return False
        for key in a:
            if a.get(key) != b.get(key):
                return False
        return True

    def _stable_state(self, state):
        if self._candidate_state is None or not self._states_equal(self._candidate_state, state):
            self._candidate_state = state
            self._candidate_count = 1
            return None

        self._candidate_count += 1
        if self._candidate_count < self.stable_frames:
            return None
        return self._candidate_state

    def begin_robot_phase(self):
        self.robot_phase = True
        self.robot_motion_seen = False
        self._robot_prev_gray = None
        self._robot_stable_count = 0
        self.await_reference_sync = False
        self._pending_state = None
        self._pending_count = 0
        self._candidate_state = None
        self._candidate_count = 0
        self._change_in_progress = False

    def update_robot_phase(self, frame):
        if not self.robot_phase:
            return False

        gray = self._prepare_gray(frame)
        if self._robot_prev_gray is None:
            self._robot_prev_gray = gray
            return False

        diff = float(
            np.mean(np.abs(gray.astype(np.float32) - self._robot_prev_gray.astype(np.float32)))
        )
        self._robot_prev_gray = gray

        if diff > self.robot_motion_threshold:
            self.robot_motion_seen = True
            self._robot_stable_count = 0
            return False

        if self.robot_motion_seen:
            self._robot_stable_count += 1

        if self.robot_motion_seen and self._robot_stable_count >= self.robot_stable_frames:
            self.robot_phase = False
            self.await_reference_sync = True
            self.robot_motion_seen = False
            self._robot_stable_count = 0
            self._robot_prev_gray = None
            return True

        return False

    def _changed_positions(self, old_state, new_state):
        if old_state is None:
            return []
        return [pos for pos in new_state if old_state.get(pos) != new_state.get(pos)]

    def _infer_move(self, prev_state, new_state, changed):
        if len(changed) == 2:
            from_pos = None
            to_pos = None
            for pos in changed:
                before = prev_state[pos]
                after = new_state[pos]
                if before != self.EMPTY and after == self.EMPTY:
                    from_pos = pos
                elif after != self.EMPTY and (before == self.EMPTY or before != after):
                    to_pos = pos
            if from_pos is not None and to_pos is not None:
                return self._pos_to_square(*from_pos), self._pos_to_square(*to_pos)

        if len(changed) == 3:
            to_pos = None
            mover = None
            for pos in changed:
                if prev_state[pos] == self.EMPTY and new_state[pos] != self.EMPTY:
                    to_pos = pos
                    mover = new_state[pos]
                    break
            if to_pos is not None:
                from_pos = None
                for pos in changed:
                    if prev_state[pos] == mover and new_state[pos] == self.EMPTY:
                        from_pos = pos
                        break
                if from_pos is not None:
                    return self._pos_to_square(*from_pos), self._pos_to_square(*to_pos)

        if len(changed) == 4:
            from_sqs = []
            to_sqs = []
            for pos in changed:
                before = prev_state[pos]
                after = new_state[pos]
                if before != self.EMPTY and after == self.EMPTY:
                    from_sqs.append(pos)
                elif after != self.EMPTY and (before == self.EMPTY or before != after):
                    to_sqs.append(pos)
            if len(from_sqs) == 2 and len(to_sqs) == 2:
                for f_pos in from_sqs:
                    for t_pos in to_sqs:
                        if f_pos[0] == t_pos[0] and abs(f_pos[1] - t_pos[1]) == 2:
                            return self._pos_to_square(*f_pos), self._pos_to_square(*t_pos)

        return None

    def classify_live_state(self, frame):
        self._update_board_geometry(frame)
        if not self.board_found:
            self.current_state = None
            return None

        # Before models are ready, keep display minimal to avoid misleading labels.
        if not self.empty_model_ready or not self.piece_model_ready:
            self.current_state = None
            return None

        state, _ = self._build_state_from_frame(frame)
        self.current_state = state
        return state

    def get_board_state_from_frame(self, frame):
        if self.robot_phase:
            return None

        state = self.classify_live_state(frame)
        if state is None:
            return None

        stable_state = self._stable_state(state)
        if stable_state is None:
            return None

        if self.await_reference_sync:
            self._reference_state = stable_state
            self.last_state = stable_state
            self.last_changed = []
            self.last_changed_squares = []
            self.last_counts = self._count_state(stable_state)
            self.last_move = None
            self.await_reference_sync = False
            self._change_in_progress = False
            self._pending_state = None
            self._pending_count = 0
            return None

        if self._reference_state is None:
            self._reference_state = stable_state
            self.last_state = stable_state
            self.last_state_id += 1
            self.last_changed = []
            self.last_changed_squares = []
            self.last_counts = self._count_state(stable_state)
            self.last_move = None
            return stable_state

        # Start tracking a change only when state diverges from last validated state.
        if not self._change_in_progress:
            if self._states_equal(stable_state, self._reference_state):
                return None
            self._change_in_progress = True
            self._pending_state = stable_state
            self._pending_count = 1
            return None

        # If state returns to reference, cancel current pending change.
        if self._states_equal(stable_state, self._reference_state):
            self._change_in_progress = False
            self._pending_state = None
            self._pending_count = 0
            return None

        if self._pending_state is None or not self._states_equal(stable_state, self._pending_state):
            self._pending_state = stable_state
            self._pending_count = 1
            return None

        self._pending_count += 1
        if self._pending_count < self.stable_frames:
            return None

        committed_state = self._pending_state
        changed = self._changed_positions(self._reference_state, committed_state)
        if not changed or len(changed) > self.max_diffs:
            # Ignore noisy/occluded updates and keep the last validated reference.
            self._change_in_progress = False
            self._pending_state = None
            self._pending_count = 0
            return None

        move = None
        if len(changed) in (2, 3, 4):
            move = self._infer_move(self._reference_state, committed_state, changed)

        self._reference_state = committed_state
        self.last_state = committed_state
        self.last_state_id += 1
        self.last_changed = changed
        self.last_changed_squares = [self._pos_to_square(*p) for p in changed]
        self.last_counts = self._count_state(committed_state)
        self.last_move = move

        self._change_in_progress = False
        self._pending_state = None
        self._pending_count = 0
        return committed_state

    def detect_changed_squares_from_frame(self, frame):
        before_id = self.last_state_id
        self.get_board_state_from_frame(frame)
        if self.last_state_id != before_id:
            return self.last_changed_squares
        return None

    def detect_human_move_from_frame(self, frame):
        self.get_board_state_from_frame(frame)
        return None

    def _label_for_value(self, value):
        mapping = {
            self.EMPTY: ".",
            self.GOLD: "Go",
            self.SILVER: "Si",
            self.UNKNOWN: "??",
        }
        return mapping.get(value, value[:2].title())

    def _color_for_value(self, value):
        colors = {
            self.EMPTY: (70, 70, 70),
            self.GOLD: (0, 190, 245),
            self.SILVER: (175, 180, 205),
            self.UNKNOWN: (130, 80, 220),
        }
        return colors.get(value, (110, 110, 110))

    def _text_color_for_bgr(self, color):
        b, g, r = color
        luminance = 0.114 * b + 0.587 * g + 0.299 * r
        return (20, 20, 20) if luminance > 150 else (245, 245, 245)

    def _draw_legend(self, output, counts):
        items = [(k, v) for k, v in sorted(counts.items()) if v > 0]
        if not items:
            return

        x0 = max(10, output.shape[1] - 230)
        y0 = 42
        line_h = 22
        box_h = 12 + line_h * len(items)
        cv2.rectangle(output, (x0, y0), (x0 + 220, y0 + box_h), (20, 20, 20), -1)
        cv2.rectangle(output, (x0, y0), (x0 + 220, y0 + box_h), (80, 80, 80), 1)

        for idx, (name, count) in enumerate(items):
            y = y0 + 17 + idx * line_h
            color = self._color_for_value(name)
            cv2.rectangle(output, (x0 + 8, y - 11), (x0 + 24, y + 5), color, -1)
            cv2.rectangle(output, (x0 + 8, y - 11), (x0 + 24, y + 5), (35, 35, 35), 1)
            cv2.putText(
                output,
                f"{name}: {count}",
                (x0 + 32, y + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

    def render_grid_overlay(self, frame, state=None):
        # Keep geometry updated for display even before calibration steps.
        self._update_board_geometry(frame)

        output = frame.copy()

        if self.full_corners is None:
            cv2.putText(
                output,
                "Board not found",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            return output

        if state is None:
            state = self.current_state

        overlay = output.copy()

        if state:
            for row in range(8):
                for col in range(8):
                    value = state.get((row, col), self.EMPTY)
                    if value == self.EMPTY:
                        continue
                    quad = np.array(
                        [
                            self.full_corners[row, col],
                            self.full_corners[row, col + 1],
                            self.full_corners[row + 1, col + 1],
                            self.full_corners[row + 1, col],
                        ],
                        dtype=np.int32,
                    )
                    cv2.fillConvexPoly(overlay, quad, self._color_for_value(value))

        output = cv2.addWeighted(overlay, 0.34, output, 0.66, 0.0)

        # Grid lines
        for r in range(9):
            for c in range(8):
                p1 = tuple(self.full_corners[r, c].astype(int))
                p2 = tuple(self.full_corners[r, c + 1].astype(int))
                cv2.line(output, p1, p2, (30, 255, 30), 1)
        for c in range(9):
            for r in range(8):
                p1 = tuple(self.full_corners[r, c].astype(int))
                p2 = tuple(self.full_corners[r + 1, c].astype(int))
                cv2.line(output, p1, p2, (30, 255, 30), 1)

        # Labels
        if state:
            for row in range(8):
                for col in range(8):
                    value = state.get((row, col), self.EMPTY)
                    label = self._label_for_value(value)
                    quad = np.array(
                        [
                            self.full_corners[row, col],
                            self.full_corners[row, col + 1],
                            self.full_corners[row + 1, col + 1],
                            self.full_corners[row + 1, col],
                        ],
                        dtype=np.float32,
                    )
                    cx = int(np.mean(quad[:, 0]))
                    cy = int(np.mean(quad[:, 1]))
                    txt_color = self._text_color_for_bgr(self._color_for_value(value))
                    cv2.putText(
                        output,
                        label,
                        (cx - 12, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        txt_color,
                        2,
                        cv2.LINE_AA,
                    )
                    if self.show_square_names:
                        name = self._pos_to_square(row, col)
                        cv2.putText(
                            output,
                            name,
                            (cx - 16, cy + 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.33,
                            (25, 25, 25),
                            1,
                            cv2.LINE_AA,
                        )

        counts = self._count_state(state) if state else {self.EMPTY: 64}
        status = (
            f"Board:{'FOUND' if self.board_found else 'SEARCHING'} "
            f"E(empty):{'OK' if self.empty_model_ready else 'PENDING'} "
            f"P(pieces):{'OK' if self.piece_model_ready else 'PENDING'} "
            f"R(robot):{'WAIT' if self.robot_phase else 'IDLE'}"
        )
        cv2.putText(
            output,
            status,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            "Keys: E=empty baseline, P=piece colors, Q/Esc=quit",
            (10, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        self._draw_legend(output, counts)
        return output

    def format_board(self, state=None):
        state = self.last_state if state is None else state
        if not state:
            return "(no state)"

        rows = []
        rows.append("  A  B  C  D  E  F  G  H")
        for row in range(8):
            rank = 8 - row if self.origin == "a1_bottom_left" else row + 1
            labels = [self._label_for_value(state.get((row, col), self.EMPTY)) for col in range(8)]
            rows.append(f"{rank} " + " ".join(labels))
        return "\n".join(rows)
