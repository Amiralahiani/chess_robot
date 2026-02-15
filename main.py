import cv2
import time
import chess
from config import *
from vision.camera import Camera
from vision.simple_vision import SimpleVision
from chess_logic.board_manager import BoardManager
from chess_logic.move_validator import MoveValidator
from engine.stockfish_engine import StockfishEngine
from robot.robot_controller import RobotController
from robot.robot_planner import build_robot_action
try:
    from ui.board_viewer import BoardViewer
except Exception:
    BoardViewer = None


camera = Camera(CAMERA_ID, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS)
vision = SimpleVision(
    board_pixels=BOARD_PIXELS,
    origin=BOARD_ORIGIN,
    stable_frames=MOVE_STABLE_FRAMES,
    max_diffs=MOVE_MAX_DIFFS,
)
vision.frame_stable_diff = FRAME_STABLE_DIFF
vision.robot_motion_threshold = ROBOT_MOTION_DIFF
vision.robot_stable_frames = ROBOT_STABLE_FRAMES
vision.debug = DEBUG_VISION
vision.debug_min_interval = DEBUG_VISION_INTERVAL

print("Mode CV: detection echiquier + tracage des 64 cases + couleur piece par case.")
print("Calibration conseillée: 1) plateau vide puis touche E, 2) pieces en place puis touche P.")
print("Fenetre OpenCV active: 'CV Live Grid' (q ou ESC pour quitter).")
print("UI board: activé si pygame dispo. Touches: B=reset board, E/P calibration, Q/Esc quitter.")
print(
    f"Robot mode: auto_apply={AUTO_APPLY_ROBOT_MOVE}, "
    f"motion_diff={ROBOT_MOTION_DIFF}, stable_frames={ROBOT_STABLE_FRAMES}, "
    f"enabled={ROBOT_ENABLED}, dry_run={ROBOT_DRY_RUN}"
)
if vision.load_calibration(VISION_MODEL_FILE):
    print(f"Modeles E+P charges depuis {VISION_MODEL_FILE}.")
else:
    print("Modeles E+P non charges. Fais E puis P, ils seront sauvegardes.")

board_manager = BoardManager()
validator = MoveValidator(board_manager.board)
engine = None
try:
    engine = StockfishEngine(STOCKFISH_PATH, ENGINE_TIME_LIMIT)
    print(f"Stockfish charge: {STOCKFISH_PATH}")
except Exception as exc:
    print(f"Stockfish indisponible: {exc}")
viewer = None
if UI_ENABLED and BoardViewer is not None:
    viewer = BoardViewer(square_size=UI_SQUARE_SIZE, fps=UI_FPS)
    viewer.update(board_manager.get_fen())
robot = RobotController(enabled=ROBOT_ENABLED, dry_run=ROBOT_DRY_RUN)

last_state_id = 0
status_text = ""
status_until = 0.0


def format_counts(counts):
    ordered = sorted(counts.items(), key=lambda kv: kv[0])
    return " ".join([f"{k}={v}" for k, v in ordered])

try:
    while True:
        frame = camera.get_frame()

        if viewer is not None:
            if not viewer.process_events():
                break
            viewer.draw()

        robot_done = vision.update_robot_phase(frame)
        if robot_done:
            msg = "Mouvement robot termine. Reprise detection joueur."
            print(msg)
            status_text = msg
            status_until = time.time() + 2.5

        state_update = vision.get_board_state_from_frame(frame)
        overlay = vision.render_grid_overlay(frame)
        if time.time() < status_until and status_text:
            cv2.putText(
                overlay,
                status_text,
                (10, overlay.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow("CV Live Grid", overlay)

        if state_update is not None and vision.last_state_id != last_state_id:
            last_state_id = vision.last_state_id
            counts = vision.last_counts
            counts_text = format_counts(counts)

            if vision.last_changed_squares:
                print(
                    f"Update #{last_state_id}: "
                    f"{counts_text} "
                    f"changed={vision.last_changed_squares}"
                )
                if vision.last_move:
                    from_sq, to_sq = vision.last_move
                    uci = validator.resolve_uci(from_sq, to_sq)
                    if uci and board_manager.is_legal(uci):
                        board_manager.apply_move(uci)
                        if viewer is not None:
                            viewer.update(board_manager.get_fen())
                        print(f"Coup detecte: {from_sq} -> {to_sq} | applique: {uci}")
                        robot_color = chess.BLACK if HUMAN_PLAYS_WHITE else chess.WHITE
                        if engine is not None and board_manager.board.turn == robot_color:
                            try:
                                robot_move = engine.get_best_move(board_manager.get_fen())
                                print(f"Coup propose pour le robot: {robot_move}")
                                if AUTO_APPLY_ROBOT_MOVE and board_manager.is_legal(robot_move):
                                    try:
                                        robot_action = build_robot_action(
                                            board_manager.board,
                                            robot_move,
                                            capture_bin=ROBOT_CAPTURE_BIN,
                                        )
                                    except Exception as exc:
                                        msg = f"Plan robot impossible: {exc}"
                                        print(msg)
                                        status_text = msg
                                        status_until = time.time() + 3.0
                                    else:
                                        ok_exec, exec_msg = robot.execute(robot_action)
                                        print(exec_msg)
                                        if ok_exec:
                                            board_manager.apply_move(robot_move)
                                            if viewer is not None:
                                                viewer.update(board_manager.get_fen())
                                            vision.begin_robot_phase()
                                            msg = f"Robot joue: {robot_move} | CV en pause jusqu'a fin bras"
                                            print(msg)
                                            status_text = msg
                                            status_until = time.time() + 3.0
                                        else:
                                            msg = f"Echec execution robot: {exec_msg}"
                                            print(msg)
                                            status_text = msg
                                            status_until = time.time() + 3.0
                                else:
                                    status_text = f"Robot propose: {robot_move}"
                                    status_until = time.time() + 3.0
                            except Exception as exc:
                                print(f"Erreur Stockfish: {exc}")
                    else:
                        print(f"Coup detecte: {from_sq} -> {to_sq} | ignore (illegal/ambigu)")
            else:
                print(f"Etat initial verrouille: {counts_text}")

            if DEBUG_VISION:
                print(vision.format_board(state_update))

        key = cv2.waitKey(10) & 0xFF
        if key in (ord("e"), ord("E")):
            ok, msg = vision.capture_empty_baseline(frame)
            print(msg)
            if ok:
                vision.save_calibration(VISION_MODEL_FILE)
                print(f"Baseline vide sauvegardee dans {VISION_MODEL_FILE}")
            status_text = msg
            status_until = time.time() + 2.5
        elif key in (ord("p"), ord("P")):
            ok, msg = vision.calibrate_piece_colors(frame)
            print(msg)
            if ok:
                vision.save_calibration(VISION_MODEL_FILE)
                print(f"Calibration couleurs sauvegardee dans {VISION_MODEL_FILE}")
            status_text = msg
            status_until = time.time() + 2.5
        elif key in (ord("b"), ord("B")):
            board_manager.board.reset()
            if viewer is not None:
                viewer.update(board_manager.get_fen())
            print("Board digital reset.")
            status_text = "Board digital reset."
            status_until = time.time() + 2.5
        elif key == ord("q") or key == 27:
            break

finally:
    camera.release()
    if engine is not None:
        engine.close()
    if viewer is not None:
        viewer.close()
    cv2.destroyAllWindows()
