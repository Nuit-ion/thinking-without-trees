"""Board tokenizer and move vocabulary.

Everything is expressed in the side-to-move frame: when Black is to move the board is
mirrored vertically (square ^ 56) and colours are swapped, so the model always plays
"up the board". Moves are mirrored the same way.

Token layout (N_TOKENS = 68), raw values per slot:
    0..63  squares a1..h8   0 empty, 1-6 own P N B R Q K, 7-12 opponent P N B R Q K
    64     castling rights  4-bit mask: own K, own Q, opp K, opp Q  (0..15)
    65     en passant file  0 none, 1..8 file a..h (only if an ep capture is legal)
    66     halfmove clock   min(clock, 100)
    67     side to move     0 white, 1 black (absolute colour; everything else is relative);
                            + 2 if the position occurred before in this game, for models with
                            repetition input only (model.BoardEmbedding rep=True)

The model adds TOKEN_OFFSETS so all slots share one embedding table of size VOCAB_SIZE.
"""
from __future__ import annotations

import numpy as np
import chess

N_SQUARES = 64
N_TOKENS = 68
_SLOT_SIZES = [13] * 64 + [16, 9, 101, 2]
TOKEN_OFFSETS = np.concatenate([[0], np.cumsum(_SLOT_SIZES)[:-1]]).astype(np.int32)
VOCAB_SIZE = int(sum(_SLOT_SIZES))
HALFMOVE_CAP = 100

PROMO_PIECES = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
_PROMO_INDEX = {p: i for i, p in enumerate(PROMO_PIECES)}


# --------------------------------------------------------------------------- moves
def _build_move_vocab():
    """All (from, to, promo) moves a piece could ever make, in the white frame.

    1792 queen/knight-shaped from->to pairs + 88 promotions (22 pawn moves x 4 pieces) = 1880.
    """
    moves: list[tuple[int, int, int | None]] = []
    for frm in range(64):
        fr, ff = divmod(frm, 8)
        for to in range(64):
            if to == frm:
                continue
            tr, tf = divmod(to, 8)
            dr, df = tr - fr, tf - ff
            queen_like = dr == 0 or df == 0 or abs(dr) == abs(df)
            knight_like = (abs(dr), abs(df)) in ((1, 2), (2, 1))
            if queen_like or knight_like:
                moves.append((frm, to, None))
    for ff in range(8):
        frm = chess.square(ff, 6)
        for df in (-1, 0, 1):
            tf = ff + df
            if 0 <= tf < 8:
                for piece in PROMO_PIECES:
                    moves.append((frm, chess.square(tf, 7), piece))
    return moves


MOVES = _build_move_vocab()
N_MOVES = len(MOVES)
MOVE_TO_INDEX = {m: i for i, m in enumerate(MOVES)}

# Arrays the policy head uses to turn a 64x64 from/to score grid into vocab logits.
MOVE_FROM = np.array([m[0] for m in MOVES], dtype=np.int32)
MOVE_TO = np.array([m[1] for m in MOVES], dtype=np.int32)
# index into a flattened (64 * 4 + 1) promo-offset table; 256 is the "no promotion" zero slot
MOVE_PROMO_SLOT = np.array(
    [m[1] * 4 + _PROMO_INDEX[m[2]] if m[2] is not None else 256 for m in MOVES], dtype=np.int32
)


def _mirror_sq(sq: int) -> int:
    return sq ^ 56


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Absolute python-chess move -> vocab index in the side-to-move frame."""
    frm, to = move.from_square, move.to_square
    if turn == chess.BLACK:
        frm, to = _mirror_sq(frm), _mirror_sq(to)
    return MOVE_TO_INDEX[(frm, to, move.promotion)]


def index_to_move(idx: int, turn: chess.Color) -> chess.Move:
    frm, to, promo = MOVES[idx]
    if turn == chess.BLACK:
        frm, to = _mirror_sq(frm), _mirror_sq(to)
    return chess.Move(frm, to, promotion=promo)


def legal_move_indices(board: chess.Board) -> np.ndarray:
    return np.fromiter((move_to_index(m, board.turn) for m in board.legal_moves), dtype=np.int16)


# --------------------------------------------------------------------------- board
def encode_board(board: chess.Board, repeated: bool = False) -> np.ndarray:
    """Board -> uint8[68] raw token values (see module docstring)."""
    t = np.zeros(N_TOKENS, dtype=np.uint8)
    us = board.turn
    for sq, piece in board.piece_map().items():
        rel_sq = sq if us == chess.WHITE else _mirror_sq(sq)
        t[rel_sq] = piece.piece_type + (0 if piece.color == us else 6)
    them = not us
    t[64] = (
        int(board.has_kingside_castling_rights(us))
        | int(board.has_queenside_castling_rights(us)) << 1
        | int(board.has_kingside_castling_rights(them)) << 2
        | int(board.has_queenside_castling_rights(them)) << 3
    )
    if board.ep_square is not None and board.has_legal_en_passant():
        t[65] = chess.square_file(board.ep_square) + 1
    t[66] = min(board.halfmove_clock, HALFMOVE_CAP)
    t[67] = (0 if us == chess.WHITE else 1) + 2 * bool(repeated)
    return t


def decode_board(t: np.ndarray) -> chess.Board:
    """The position behind encode_board's 68 values, with its real colours. The mark of a repetition is not part of it."""
    b = chess.Board(None)
    for sq in np.flatnonzero(t[:64]):
        b.set_piece_at(int(sq), chess.Piece((int(t[sq]) - 1) % 6 + 1, bool(t[sq] <= 6)))
    b.castling_rights = sum(m for i, m in enumerate((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)) if int(t[64]) >> i & 1)
    b.ep_square, b.halfmove_clock = chess.square(int(t[65]) - 1, 5) if t[65] else None, int(t[66])
    return b.mirror() if t[67] & 1 else b


def board_from_fen(fen: str) -> chess.Board:
    """Accepts 4-field FENs (Lichess eval DB) as well as full FENs."""
    parts = fen.split()
    if len(parts) == 4:
        fen = fen + " 0 1"
    return chess.Board(fen)


def fen_key(board: chess.Board) -> str:
    """Position identity without move counters (used for dedup / train-eval exclusion)."""
    return " ".join(board.fen(en_passant="legal").split()[:4])
