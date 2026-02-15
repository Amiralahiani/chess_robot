import pygame
import chess


class BoardViewer:
    def __init__(self, square_size=80, fps=30):
        pygame.init()
        pygame.display.set_caption("Chess Viewer")
        self.square_size = square_size
        self.fps = fps
        self.size = self.square_size * 8
        self.window = pygame.display.set_mode((self.size, self.size))
        self.clock = pygame.time.Clock()
        self.running = True
        self.last_draw_ms = 0

        self.board = chess.Board()

        self.bg_light = (240, 217, 181)
        self.bg_dark = (181, 136, 99)
        self.piece_white = (245, 245, 245)
        self.piece_black = (20, 20, 20)

        self.symbol_map = {
            "P": "♙",
            "N": "♘",
            "B": "♗",
            "R": "♖",
            "Q": "♕",
            "K": "♔",
            "p": "♟",
            "n": "♞",
            "b": "♝",
            "r": "♜",
            "q": "♛",
            "k": "♚",
        }

        self.font = pygame.font.SysFont("Segoe UI Symbol", int(self.square_size * 0.8))
        self.fallback_font = pygame.font.SysFont("Arial", int(self.square_size * 0.7), bold=True)

    def update(self, fen):
        try:
            self.board = chess.Board(fen)
        except Exception:
            pass

    def process_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
        return self.running

    def _should_draw(self):
        if self.fps is None or self.fps <= 0:
            return True
        now = pygame.time.get_ticks()
        interval = int(1000 / self.fps)
        if now - self.last_draw_ms < interval:
            return False
        self.last_draw_ms = now
        return True

    def draw(self):
        if not self._should_draw():
            return

        for rank in range(8):
            for file in range(8):
                x = file * self.square_size
                y = (7 - rank) * self.square_size
                is_dark = (file + rank) % 2 == 1
                color = self.bg_dark if is_dark else self.bg_light
                pygame.draw.rect(self.window, color, (x, y, self.square_size, self.square_size))

                piece = self.board.piece_at(chess.square(file, rank))
                if piece:
                    symbol = self.symbol_map.get(piece.symbol(), piece.symbol().upper())
                    piece_color = self.piece_white if piece.color == chess.WHITE else self.piece_black
                    text = self.font.render(symbol, True, piece_color)

                    if text.get_width() == 0:
                        text = self.fallback_font.render(piece.symbol().upper(), True, piece_color)

                    text_rect = text.get_rect(center=(x + self.square_size / 2, y + self.square_size / 2))
                    self.window.blit(text, text_rect)

        pygame.display.flip()

    def close(self):
        pygame.quit()
