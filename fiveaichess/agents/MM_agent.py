import time
import random

import chess

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility



class MMAgent(Agent):

    name = "NewChessAgent"

    author = "Jarn&Loïc"

    def __init__(self, utility: Utility, time_limit_move: float, depth: int = 5):
        super().__init__(utility, time_limit_move)
        # initialize your agent with additional parameters if needed
        self.PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                        chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
        self.depth = depth
        self.max_depth = depth

        self.tt_size = 1 << 20
        self.tt_mask = self.tt_size - 1
        self.tt = [None] * self.tt_size    #transposition table
        self.EXACT, self.LOWER, self.UPPER = 0, 1, 2
        self.age = 0

        self.nodes = 0
        self.deadline = 0.0
        self.iter_best = None

        self.MATE = 100000
        self.MATE_BOUND = self.MATE - 1000 

    def to_tt(self,score: int, ply: int) -> int:
        if score >= self.MATE_BOUND:
            return score + ply
        if score <= -self.MATE_BOUND:
            return score - ply
        return score


    def from_tt(self,score: int, ply: int) -> int:
        if score >= self.MATE_BOUND:
            return score - ply
        if score <= -self.MATE_BOUND:
            return score + ply
        return score

    def tt_probe(self, key):
        entry = self.tt[hash(key) & self.tt_mask]
        if entry is not None and entry[0] == key:   # verify, slots are shared
            return entry
        return None

    def tt_store(self, key, depth, score, flag, move, ply):
        idx = hash(key) & self.tt_mask
        old = self.tt[idx]
        # Depth-preferred, but entries from earlier moves (old age) always lose.
        if old is None or old[0] == key or old[5] != self.age or depth >= old[1]:
            self.tt[idx] = (key, depth, self.to_tt(score, ply), flag, move, self.age)


    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        self.deadline = time.time() + self.time_limit_move * 0.9
        self.nodes = 0
        self.age += 1

        board = board.copy(stack=True)
        best_move = next(iter(board.legal_moves))

        for depth in range(1, self.max_depth + 1):
            try:
                move, score = self.search_root(board, depth)
            except SearchTimeout:
                if self.iter_best is not None:
                    best_move = self.iter_best[0]
                break                    # discard the unfinished iteration
            best_move = move
            if abs(score) > self.MATE_BOUND:       # forced mate found, deeper search won't help
                break

        return best_move

    def search_root(self, board: Board, depth: int):
        alpha, beta = float("-inf"), float("inf")
        self.iter_best = None

        entry = self.tt.get(board._transposition_key())
        tt_move = entry[3] if entry else None

        best_move = None

        moves = self.order_moves(board, list(board.legal_moves), depth, tt_move)

        for i, move in enumerate(moves):
            board.push(move)
            try:
                if i==0:
                    value = -self.negamax(board, depth - 1, -beta, -alpha, 1)
                else:
                    value = -self.negamax(board, depth - 1, -alpha - 1, -alpha, 1)
                    if value > alpha:
                        value = -self.negamax(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()              # the timeout exception flies through here
            if self.iter_best is None or value > alpha:
                self.iter_best = (move, value)
                alpha = value

        best_move, best_score = self.iter_best
        self.tt[board._transposition_key()] = (depth, alpha, self.EXACT, best_move)
        return best_move, best_score

    def evaluate(self, board: Board, ply: int) -> float:
        v = self.utility.board_value(board)   #add ply
        return v if board.turn == chess.WHITE else -v

    def check_time(self):
        self.nodes += 1
        if self.nodes & 1023 == 0 and time.time() > self.deadline:
            raise SearchTimeout

    @staticmethod
    def has_non_pawn_material(board: Board) -> bool:
        """True if the side to move has at least one knight, bishop, rook or queen."""
        return bool(board.occupied_co[board.turn] & ~(board.pawns | board.kings))
    
    def negamax(self, board: Board, depth: int, alpha: float, beta: float, ply: int = 0, allow_null: bool = True, constraints: dict[str, int] = {}) -> float:
        self.check_time()
        if board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material():
            return 0  #probably redundant but game_over triggers after 5 repetitions
        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply)
        
        moves = list(board.legal_moves)
        if not moves:
            return -self.MATE + ply if board.is_check() else 0

        key = board._transposition_key()
        alpha_orig = alpha
        tt_move = None

        entry = self.tt_probe(key)
        if entry:
            _, e_depth, e_score, e_flag, e_move, _ = entry
            tt_move = e_move
            if e_depth >= depth:
                if e_flag == self.EXACT:
                    return e_score
                elif e_flag == self.LOWER:
                    alpha = max(alpha, e_score)
                else:  # UPPER
                    beta = min(beta, e_score)
                if alpha >= beta:
                    return e_score

        if (allow_null
                and depth >= 3
                and beta - alpha == 1                      # non-PV (null-window) nodes only
                and abs(beta) < self.MATE_BOUND                 # don't trust it near mate scores
                and not board.is_check()
                and self.has_non_pawn_material(board)      # avoid zugzwang positions
                and self.evaluate(board, ply) >= beta):    # only try when we already look good
            R = 3 if depth >= 6 else 2
            board.push(Move.null())
            value = -self.negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1, False)
            board.pop()
            if value >= beta:
                # Never return an unproven mate score from a null search.
                return beta if value >= self.MATE_BOUND else value
        

        best = float("-inf")
        best_move = None

        for i, move in enumerate(self.order_moves(board, moves, tt_move)):
            board.push(move)
            if i == 0:
                # full window
                value = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                # null window
                value = -self.negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < value < beta:
                    value = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()

            if value > best:
                best = value
                best_move = move
            alpha = max(alpha, value)
            if alpha >= beta:
                break

        if best <= alpha_orig:
            flag = self.UPPER
        elif best >= beta:
            flag = self.LOWER
        else:
            flag = self.EXACT
        self.tt_store(key, depth, best, flag, best_move, ply)

        return best

    def quiescence(self, board: Board, alpha: float, beta: float, ply: int, qdepth: int = 8) -> float:
        self.check_time()
        if board.is_check():
            moves = list(board.legal_moves)
            if not moves:
                return -self.MATE + ply
            best = float("-inf")
        else: 
            stand_pat = self.evaluate(board,ply)
            if qdepth == 0 or stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            best = stand_pat

            moves = list(board.generate_legal_captures())
            moves += [m for m in board.generate_legal_moves(chess.BB_ALL, chess.BB_RANK_1 | chess.BB_RANK_8)
                    if m.promotion and not board.is_capture(m)]

        for move in self.order_moves(board, moves):
            board.push(move)
            value = -self.quiescence(board, -beta, -alpha, ply + 1, qdepth - 1)
            board.pop()

            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break

        return best

    def order_moves(self, board: Board, moves: list, depth: int, tt_move=None) -> list[Move]:
        values = self.PIECE_VALUES

        if depth <= 1:
            # cheap: TT move, then captures/promotions, then quiet moves in generated order
            first, captures, quiet = [], [], []
            for m in moves:
                if m == tt_move:
                    first.append(m)
                elif m.promotion or board.is_capture(m):
                    captures.append(m)
                else:
                    quiet.append(m)
            return first + captures + quiet

        def score(move: Move) -> int:
            if move == tt_move:
                return 1_000_000
            s = 0

            if board.is_capture(move):
                victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
                attacker = board.piece_type_at(move.from_square)
                # big victim, small attacker => high score; +10000 keeps captures above quiet moves
                s += 10000 + 10 * values[victim] - values[attacker]

            if move.promotion:
                s += 9000 + values[move.promotion]

            if board.gives_check(move) and depth <=5:
                s += 500

            return s

        moves.sort(key=score, reverse=True)
        return moves


class SearchTimeout(Exception):
    pass