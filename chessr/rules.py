"""Chess move rules in keras.ops, for following an imagined line inside a training step.

apply_line(tokens, moves) plays a line of vocab moves from a position (the model's 68 raw
tokens) and returns the board after each move, in the starting position's frame, plus whether
the line is still plausible. A move is plausible when the mover owns the piece on its from
square, the piece can move that way (slides not blocked, pawn pushes onto empty squares,
captures onto enemy pieces, en passant only right after the double push, castling only with
the right and an empty path, promotions only by pawns reaching the last rank, and every pawn
reaching it promotes), it does not land on its own piece and it does not capture a king.
Checks are not tested: a move that leaves its own king in check counts as plausible.

Boards use the token values of chessr.encoding (0 empty, 1-6 own P N B R Q K, 7-12 the
opponent's), in the frame of the side to move. Each ply is applied in its mover's frame
(the vocab's frame), then the board is flipped for the next mover: squares mirrored
(sq ^ 56) and colours swapped. Works on numpy arrays and inside a traced graph.
"""
from __future__ import annotations

import numpy as np
from keras import ops

from . import encoding as enc

EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5, 6
OPP = 6                                   # opponent piece = own piece + 6
_PROMO_TYPE = {None: 0, 2: KNIGHT, 3: BISHOP, 4: ROOK, 5: QUEEN}   # python-chess piece types


def _tables():
    frm = np.array([m[0] for m in enc.MOVES])
    to = np.array([m[1] for m in enc.MOVES])
    promo = np.array([_PROMO_TYPE[m[2]] for m in enc.MOVES])
    dr, df = to // 8 - frm // 8, to % 8 - frm % 8
    straight = (dr == 0) | (df == 0)
    diag = np.abs(dr) == np.abs(df)
    knight = ~(straight | diag)
    between = np.zeros((enc.N_MOVES, 64), np.float32)
    for i in np.flatnonzero(~knight):
        n = max(abs(dr[i]), abs(df[i]))
        sr, sf = np.sign(dr[i]), np.sign(df[i])
        for j in range(1, n):
            between[i, frm[i] + j * (8 * sr + sf)] = 1.0
    dist = np.maximum(np.abs(dr), np.abs(df))
    return dict(frm=frm, to=to, promo=promo, dr=dr, df=df, straight=straight, diag=diag, knight=knight,
                dist=dist, between=between)


_T = _tables()
_MIRROR = np.array([sq ^ 56 for sq in range(64)], np.int32)
_SWAP = np.array([0] + [v + OPP for v in range(1, 7)] + [v - OPP for v in range(7, 13)], np.int32)


def _take(table, idx, dtype="int32"):
    return ops.take(ops.convert_to_tensor(table.astype(dtype)), idx, axis=0)


def _at(board, sq):
    """board[b, sq[b]] for each row (sq is clipped into 0..63)."""
    return ops.take_along_axis(board, ops.clip(sq, 0, 63)[:, None], axis=1)[:, 0]


def _put(board, sq, value, where):
    """board[b, sq[b]] = value[b] on rows where `where` is true."""
    hit = ops.logical_and(ops.equal(ops.arange(64)[None, :], sq[:, None]), where[:, None])
    return ops.where(hit, value[:, None], board)


def flip(board, rights, ep):
    """To the other side's frame: mirror the squares, swap colours and castling rights."""
    board = ops.take(ops.convert_to_tensor(_SWAP), ops.take(board, ops.convert_to_tensor(_MIRROR), axis=1), axis=0)
    rights = ops.bitwise_or(ops.bitwise_and(ops.right_shift(rights, 2), 3),
                            ops.left_shift(ops.bitwise_and(rights, 3), 2))
    return board, rights, ep


def apply_move(board, rights, ep, move):
    """One ply in the mover's frame. board (B, 64) int32, rights (B,) castling mask (own K,
    own Q, opp K, opp Q), ep (B,) en passant file + 1 or 0, move (B,) vocab ids.
    Returns the new board, rights and ep for the *same* frame (not yet flipped), and ok (B,)."""
    i32 = lambda x: ops.cast(x, "int32")  # noqa: E731
    frm, to, promo = _take(_T["frm"], move), _take(_T["to"], move), _take(_T["promo"], move)
    dr, df = _take(_T["dr"], move), _take(_T["df"], move)
    straight = ops.cast(_take(_T["straight"], move), "bool")
    diag = ops.cast(_take(_T["diag"], move), "bool")
    knight = ops.cast(_take(_T["knight"], move), "bool")
    dist = _take(_T["dist"], move)
    occupied = ops.cast(board > 0, "float32")
    clear = ops.sum(_take(_T["between"], move, "float32") * occupied, axis=1) == 0

    p, t = _at(board, frm), _at(board, to)
    own_p = ops.logical_and(p >= 1, p <= 6)
    own_t = ops.logical_and(t >= 1, t <= 6)
    empty_t, opp_t = ops.equal(t, 0), t >= 7
    fr, tr, tf = frm // 8, to // 8, to % 8
    one_side = ops.equal(ops.abs(df), 1)

    push1 = ops.logical_and(ops.logical_and(ops.equal(dr, 1), ops.equal(df, 0)), empty_t)
    push2 = ops.logical_and(ops.logical_and(ops.equal(dr, 2), ops.equal(df, 0)),
                            ops.logical_and(ops.equal(fr, 1), ops.logical_and(empty_t, clear)))
    pawn_cap = ops.logical_and(ops.logical_and(ops.equal(dr, 1), one_side), opp_t)
    ep_cap = ops.logical_and(ops.logical_and(ops.equal(dr, 1), one_side),
                             ops.logical_and(ops.logical_and(empty_t, ops.equal(fr, 4)),
                                             ops.logical_and(ops.equal(ep, tf + 1),
                                                             ops.equal(_at(board, to - 8), PAWN + OPP))))
    pawn_ok = ops.logical_and(ops.logical_or(ops.logical_or(push1, push2), ops.logical_or(pawn_cap, ep_cap)),
                              ops.equal(ops.equal(tr, 7), promo > 0))
    slide_ok = ops.logical_and(clear, ops.logical_not(knight))
    castle_k = ops.logical_and(ops.logical_and(ops.equal(frm, 4), ops.equal(to, 6)),
                               ops.logical_and(ops.bitwise_and(rights, 1) > 0,
                                               ops.logical_and(ops.equal(_at(board, 7 + 0 * to), ROOK),
                                                               ops.logical_and(empty_t, clear))))
    castle_q = ops.logical_and(ops.logical_and(ops.equal(frm, 4), ops.equal(to, 2)),
                               ops.logical_and(ops.bitwise_and(rights, 2) > 0,
                                               ops.logical_and(ops.equal(_at(board, 0 * to), ROOK),
                                                               ops.logical_and(ops.logical_and(empty_t, clear),
                                                                               ops.equal(_at(board, 1 + 0 * to), 0)))))
    king_ok = ops.logical_or(ops.logical_and(ops.equal(dist, 1), ops.logical_not(knight)),
                             ops.logical_or(castle_k, castle_q))
    geom = ops.where(ops.equal(p, PAWN), pawn_ok,
           ops.where(ops.equal(p, KNIGHT), knight,
           ops.where(ops.equal(p, BISHOP), ops.logical_and(diag, slide_ok),
           ops.where(ops.equal(p, ROOK), ops.logical_and(straight, slide_ok),
           ops.where(ops.equal(p, QUEEN), slide_ok,
           ops.where(ops.equal(p, KING), king_ok, False))))))
    ok = ops.logical_and(ops.logical_and(own_p, ops.logical_not(own_t)), ops.not_equal(t, KING + OPP))
    ok = ops.logical_and(ok, geom)
    ok = ops.logical_and(ok, ops.logical_or(ops.equal(promo, 0), ops.equal(p, PAWN)))

    # apply (also for implausible moves: the caller stops trusting the line there)
    new_piece = ops.where(promo > 0, promo, p)
    true = ops.ones_like(ok)
    zero = ops.zeros_like(p)
    b = _put(board, frm, zero, true)
    b = _put(b, to, new_piece, true)
    is_king, is_pawn = ops.equal(p, KING), ops.equal(p, PAWN)
    ck, cq = ops.logical_and(is_king, castle_k), ops.logical_and(is_king, castle_q)
    rook = ops.full_like(p, ROOK)
    b = _put(_put(b, 7 + 0 * to, zero, ck), 5 + 0 * to, rook, ck)
    b = _put(_put(b, 0 * to, zero, cq), 3 + 0 * to, rook, cq)
    b = _put(b, to - 8, zero, ops.logical_and(is_pawn, ep_cap))

    keep = ops.full_like(rights, 15)
    keep = ops.where(is_king, ops.bitwise_and(keep, 12), keep)
    keep = ops.where(ops.logical_or(ops.equal(frm, 7), ops.equal(to, 7)), ops.bitwise_and(keep, 14), keep)
    keep = ops.where(ops.logical_or(ops.equal(frm, 0), ops.equal(to, 0)), ops.bitwise_and(keep, 13), keep)
    keep = ops.where(ops.equal(to, 63), ops.bitwise_and(keep, 11), keep)
    keep = ops.where(ops.equal(to, 56), ops.bitwise_and(keep, 7), keep)
    rights = ops.bitwise_and(rights, keep)
    ep = ops.where(ops.logical_and(is_pawn, push2), i32(tf + 1), ops.zeros_like(ep))
    return b, rights, ep, ok


def apply_line(tokens, moves):
    """tokens (B, 68) raw token values; moves (B, P) vocab ids, ply p in its mover's frame.
    Returns boards (B, P + 1, 64), the starting board then the board after each ply, all in
    the starting frame; and ok (B, P): the line is plausible up to and including ply p."""
    tokens = ops.cast(tokens, "int32")
    moves = ops.cast(moves, "int32")
    board = tokens[:, :64]
    rights, ep = tokens[:, 64], tokens[:, 65]
    boards, oks = [board], []
    still = ops.ones_like(rights) > 0
    for p in range(moves.shape[1]):
        board, rights, ep, ok = apply_move(board, rights, ep, moves[:, p])
        still = ops.logical_and(still, ok)
        oks.append(still)
        board, rights, ep = flip(board, rights, ep)          # now the next mover's frame
        root = flip(board, rights, ep)[0] if p % 2 == 0 else board
        boards.append(root)
    return ops.stack(boards, axis=1), ops.stack(oks, axis=1)
