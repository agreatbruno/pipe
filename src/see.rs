use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::types::{Color, Move, Piece};

pub const SEE_VALUES: [i32; 6] = [100, 325, 340, 500, 975, 20_000];

#[inline(always)]
fn all_attackers_to(board: &Board, sq: u8, occ: u64, attacks: &AttackTables) -> u64 {
    let mut atk = 0u64;
    atk |= attacks.pawn_attacks(Color::Black, sq) & board.pieces[0][Piece::Pawn.index()];
    atk |= attacks.pawn_attacks(Color::White, sq) & board.pieces[1][Piece::Pawn.index()];
    atk |= attacks.knight[sq as usize]
        & (board.pieces[0][Piece::Knight.index()] | board.pieces[1][Piece::Knight.index()]);
    atk |= attacks.king[sq as usize]
        & (board.pieces[0][Piece::King.index()] | board.pieces[1][Piece::King.index()]);
    let bq = board.pieces[0][Piece::Bishop.index()]
        | board.pieces[1][Piece::Bishop.index()]
        | board.pieces[0][Piece::Queen.index()]
        | board.pieces[1][Piece::Queen.index()];
    atk |= attacks.bishop_attacks(sq, occ) & bq;
    let rq = board.pieces[0][Piece::Rook.index()]
        | board.pieces[1][Piece::Rook.index()]
        | board.pieces[0][Piece::Queen.index()]
        | board.pieces[1][Piece::Queen.index()];
    atk |= attacks.rook_attacks(sq, occ) & rq;
    atk
}

/// Static Exchange Evaluation (SEE): retorna true se o lance tem saldo material >= threshold.
/// Usa o algoritmo rápido de troca com descoberta de raios-X via Magic Bitboards.
pub fn see_ge(board: &Board, mv: Move, threshold: i32, attacks: &AttackTables) -> bool {
    if mv.is_castle() {
        return threshold <= 0;
    }

    let from = mv.from();
    let to = mv.to();

    let attacker_piece = match board.mailbox[from as usize] {
        Some((_, p)) => p,
        None => return threshold <= 0,
    };

    let mut gain = if mv.is_ep() {
        SEE_VALUES[Piece::Pawn.index()]
    } else if let Some((_, cap)) = board.mailbox[to as usize] {
        SEE_VALUES[cap.index()]
    } else {
        0
    };

    if let Some(promo) = mv.promo_piece() {
        gain += SEE_VALUES[promo.index()] - SEE_VALUES[Piece::Pawn.index()];
    }

    let mut value = gain - threshold;
    if value < 0 {
        return false;
    }

    let next_victim_val = mv
        .promo_piece()
        .map(|p| SEE_VALUES[p.index()])
        .unwrap_or(SEE_VALUES[attacker_piece.index()]);

    value -= next_victim_val;
    if value >= 0 {
        return true;
    }

    let mut occ = board.occ[2] ^ (1u64 << from) ^ (1u64 << to);
    if mv.is_ep() {
        let cap_sq = if board.side == Color::White {
            to - 8
        } else {
            to + 8
        };
        occ ^= 1u64 << cap_sq;
    }

    let mut attackers = all_attackers_to(board, to, occ, attacks) & occ;
    let bq = board.pieces[0][Piece::Bishop.index()]
        | board.pieces[1][Piece::Bishop.index()]
        | board.pieces[0][Piece::Queen.index()]
        | board.pieces[1][Piece::Queen.index()];
    let rq = board.pieces[0][Piece::Rook.index()]
        | board.pieces[1][Piece::Rook.index()]
        | board.pieces[0][Piece::Queen.index()]
        | board.pieces[1][Piece::Queen.index()];

    let mut side = board.side.flip();
    let mut res = 1; // 1 = nosso lado mantém o saldo

    loop {
        let side_atks = attackers & board.occ[side.index()];
        if side_atks == 0 {
            break;
        }

        res ^= 1;

        // Escolhe o atacante menos valioso
        let mut chosen_piece = Piece::King;
        let mut chosen_bb = 0u64;
        for p_idx in 0..6 {
            let bb = side_atks & board.pieces[side.index()][p_idx];
            if bb != 0 {
                chosen_piece = Piece::from_index(p_idx);
                chosen_bb = bb & bb.wrapping_neg(); // apenas LSB
                break;
            }
        }

        let pv = SEE_VALUES[chosen_piece.index()];
        value = -value - 1 - pv;
        if value >= 0 {
            if chosen_piece == Piece::King && (attackers & board.occ[side.flip().index()]) != 0 {
                res ^= 1;
            }
            break;
        }

        occ ^= chosen_bb;
        attackers &= occ;

        // Descobre novos atacantes por raio-X
        if matches!(chosen_piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            attackers |= attacks.bishop_attacks(to, occ) & bq & occ;
        }
        if matches!(chosen_piece, Piece::Rook | Piece::Queen) {
            attackers |= attacks.rook_attacks(to, occ) & rq & occ;
        }

        side = side.flip();
    }

    res != 0
}
