import chess

class BoardManager:
    def __init__(self):
        self.board = chess.Board()

    def is_legal(self, move_uci):
        move = chess.Move.from_uci(move_uci)
        return move in self.board.legal_moves

    def apply_move(self, move_uci):
        move = chess.Move.from_uci(move_uci)
        self.board.push(move)

    def get_fen(self):
        return self.board.fen()
