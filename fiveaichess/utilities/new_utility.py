import chess

from fiveaichess.utilities.utility import Utility


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}

# Index 0 = eigen eerste rij. Index 6 = eigen zevende rij.
PASSED_BONUS = (0, 0, 0, 0, 10, 30, 50, 0)


class NewUtility(Utility):
    def board_value(self, board):
        if board.is_checkmate():
            return -100000 if board.turn == chess.WHITE else 100000

        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        phase = self.game_phase(board)
        white = self.side_score(board, chess.WHITE, phase)
        black = self.side_score(board, chess.BLACK, phase)
        return white - black

    def game_phase(self, board):
        # Telt de stukken van beide kleuren samen.
        points = (board.knights | board.bishops).bit_count()
        points += 2 * board.rooks.bit_count()
        points += 4 * board.queens.bit_count()
        return min(points, 24)

    def side_score(self, board, color, phase):
        score = 0

        for piece, value in PIECE_VALUES.items():
            score += value * len(board.pieces(piece, color))

        score += self.passed_pawns(board, color)
        score += self.mobility(board, color)
        score += self.pawn_shield(board, color) * phase // 24
        return score

    def passed_pawns(self, board, color):
        bonus = 0
        enemy_pawns = board.pieces(chess.PAWN, not color)

        for pawn in board.pieces(chess.PAWN, color):
            rank = chess.square_rank(pawn)
            file = chess.square_file(pawn)
            relative_rank = rank if color == chess.WHITE else 7 - rank

            if PASSED_BONUS[relative_rank] == 0:
                continue

            is_passed = True
            for enemy in enemy_pawns:
                enemy_rank = chess.square_rank(enemy)
                ahead = enemy_rank > rank if color == chess.WHITE else enemy_rank < rank
                nearby_file = abs(chess.square_file(enemy) - file) <= 1

                if ahead and nearby_file:
                    is_passed = False
                    break

            if is_passed:
                bonus += PASSED_BONUS[relative_rank]

        return bonus

    def mobility(self, board, color):
        # Verzamel alle velden die vijandelijke pionnen aanvallen.
        unsafe = chess.SquareSet()
        for pawn in board.pieces(chess.PAWN, not color):
            unsafe |= board.attacks(pawn)

        bonus = 0
        for piece in (chess.KNIGHT, chess.BISHOP):
            for square in board.pieces(piece, color):
                targets = board.attacks(square) & board.pin(color, square)
                targets -= board.occupied_co[color]
                targets -= unsafe
                bonus += 2 * len(targets)

        return bonus

    def pawn_shield(self, board, color):
        king = board.king(color)
        home_rank = 0 if color == chess.WHITE else 7
        if king is None or chess.square_rank(king) != home_rank:
            return 0

        file = chess.square_file(king)
        if file in (3, 4):  # Geen flankbonus op de centrale d- en e-lijn.
            return 0

        front_rank = 1 if color == chess.WHITE else 6
        pawns = board.pieces(chess.PAWN, color)
        shield = 0

        for f in range(max(0, file - 1), min(8, file + 2)):
            if chess.square(f, front_rank) in pawns:
                shield += 8

        return shield


