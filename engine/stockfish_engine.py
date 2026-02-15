import chess.engine

class StockfishEngine:
    def __init__(self, path, time_limit):
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.time_limit = time_limit

    def get_best_move(self, fen):
        board = chess.Board(fen)
        result = self.engine.play(
            board,
            chess.engine.Limit(time=self.time_limit)
        )
        return result.move.uci()

    def close(self):
        self.engine.quit()
