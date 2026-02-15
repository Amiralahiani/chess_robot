import chess

class MoveValidator:
    def __init__(self, board):
        self.board = board

    def resolve_uci(self, from_sq, to_sq):
        base_move = chess.Move.from_uci(f"{from_sq}{to_sq}")
        if base_move in self.board.legal_moves:
            return base_move.uci()

        # Promotions
        for promo in ["q", "r", "b", "n"]:
            move = chess.Move.from_uci(f"{from_sq}{to_sq}{promo}")
            if move in self.board.legal_moves:
                return move.uci()

        return None
