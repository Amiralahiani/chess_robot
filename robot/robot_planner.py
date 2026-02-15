import chess


def _sq_name(square):
    return chess.square_name(square)


def _build_rook_castling_step(move):
    rank = chess.square_rank(move.from_square)
    is_kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)

    rook_from_file = chess.H_FILE if is_kingside else chess.A_FILE
    rook_to_file = chess.F_FILE if is_kingside else chess.D_FILE

    rook_from = chess.square(rook_from_file, rank)
    rook_to = chess.square(rook_to_file, rank)
    return {
        "op": "move",
        "from": _sq_name(rook_from),
        "to": _sq_name(rook_to),
    }


def _capture_square(board, move):
    if board.is_en_passant(move):
        if board.turn == chess.WHITE:
            return move.to_square - 8
        return move.to_square + 8
    return move.to_square


def build_robot_action(board, move_uci, capture_bin="capture_bin"):
    """
    Build a robot-friendly action plan from a legal UCI move.
    Returned dict includes a high-level type and ordered execution steps.
    """
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move for current board: {move_uci}")

    tags = []
    if board.is_capture(move):
        tags.append("capture")
    if board.is_castling(move):
        tags.append("castling")
    if board.is_en_passant(move):
        tags.append("en_passant")
    if move.promotion:
        tags.append("promotion")
    if not tags:
        tags.append("move")

    action = {
        "uci": move.uci(),
        "type": "+".join(tags),
        "from": _sq_name(move.from_square),
        "to": _sq_name(move.to_square),
        "capture": board.is_capture(move),
        "capture_square": None,
        "capture_bin": capture_bin,
        "promotion": chess.piece_name(move.promotion) if move.promotion else None,
        "steps": [],
    }

    if action["capture"]:
        cap_sq = _capture_square(board, move)
        action["capture_square"] = _sq_name(cap_sq)
        action["steps"].append(
            {
                "op": "remove",
                "from": action["capture_square"],
                "to": capture_bin,
            }
        )

    action["steps"].append(
        {
            "op": "move",
            "from": action["from"],
            "to": action["to"],
        }
    )

    if board.is_castling(move):
        action["steps"].append(_build_rook_castling_step(move))

    if move.promotion:
        action["steps"].append(
            {
                "op": "promote",
                "square": action["to"],
                "piece": action["promotion"],
            }
        )

    return action
