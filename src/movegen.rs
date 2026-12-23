use crate::bitboard::{pop_lsb, AttackTables};
use crate::board::Board;
use crate::types::{Color, Move, MoveList, Piece, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ};

#[inline(always)]
pub fn generate_pseudo_legal(board: &Board, attacks: &AttackTables, list: &mut MoveList) {
    generate_moves(board, attacks, list, false);
}

#[inline(always)]
pub fn generate_noisy(board: &Board, attacks: &AttackTables, list: &mut MoveList) {
    generate_moves(board, attacks, list, true);
}

fn generate_moves(board: &Board, attacks: &AttackTables, list: &mut MoveList, noisy_only: bool) {
    let us = board.side;
    let them = us.flip();
    let us_i = us.index();
    let them_occ = board.occ[them.index()];
    let all_occ = board.occ[2];
    let empty = !all_occ;
    let target_mask = if noisy_only {
        them_occ
    } else {
        !board.occ[us_i]
    };

    // Peões
    let mut pawns = board.pieces[us_i][Piece::Pawn.index()];
    let promo_rank = if us == Color::White { 6 } else { 1 };
    let start_rank = if us == Color::White { 1 } else { 6 };

    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let rank = from >> 3;

        let to_one = if us == Color::White {
            from + 8
        } else {
            from - 8
        };
        if (empty & (1u64 << to_one)) != 0 {
            if rank == promo_rank {
                list.push(Move::new(from, to_one, Move::FLAG_PROMO_Q));
                list.push(Move::new(from, to_one, Move::FLAG_PROMO_R));
                list.push(Move::new(from, to_one, Move::FLAG_PROMO_B));
                list.push(Move::new(from, to_one, Move::FLAG_PROMO_N));
            } else if !noisy_only {
                list.push(Move::new(from, to_one, Move::FLAG_QUIET));
                if rank == start_rank {
                    let to_two = if us == Color::White {
                        from + 16
                    } else {
                        from - 16
                    };
                    if (empty & (1u64 << to_two)) != 0 {
                        list.push(Move::new(from, to_two, Move::FLAG_DOUBLE_PUSH));
                    }
                }
            }
        }

        let mut caps = attacks.pawn_attacks(us, from) & them_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if rank == promo_rank {
                list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_Q));
                list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_R));
                list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_B));
                list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_N));
            } else {
                list.push(Move::new(from, to, Move::FLAG_CAPTURE));
            }
        }

        if let Some(ep) = board.ep_sq {
            if (attacks.pawn_attacks(us, from) & (1u64 << ep)) != 0 {
                list.push(Move::new(from, ep, Move::FLAG_EP));
            }
        }
    }

    // Cavalos
    let mut knights = board.pieces[us_i][Piece::Knight.index()];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut bb = attacks.knight[from as usize] & target_mask;
        while bb != 0 {
            let to = pop_lsb(&mut bb);
            let flag = if (them_occ & (1u64 << to)) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Bispos
    let mut bishops = board.pieces[us_i][Piece::Bishop.index()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut bb = attacks.bishop_attacks(from, all_occ) & target_mask;
        while bb != 0 {
            let to = pop_lsb(&mut bb);
            let flag = if (them_occ & (1u64 << to)) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Torres
    let mut rooks = board.pieces[us_i][Piece::Rook.index()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut bb = attacks.rook_attacks(from, all_occ) & target_mask;
        while bb != 0 {
            let to = pop_lsb(&mut bb);
            let flag = if (them_occ & (1u64 << to)) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Damas
    let mut queens = board.pieces[us_i][Piece::Queen.index()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut bb = attacks.queen_attacks(from, all_occ) & target_mask;
        while bb != 0 {
            let to = pop_lsb(&mut bb);
            let flag = if (them_occ & (1u64 << to)) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Rei + Roque
    let ksq = board.king_sq(us);
    if ksq < 64 {
        let mut bb = attacks.king[ksq as usize] & target_mask;
        while bb != 0 {
            let to = pop_lsb(&mut bb);
            let flag = if (them_occ & (1u64 << to)) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(ksq, to, flag));
        }

        if !noisy_only {
            if us == Color::White {
                if (board.castling & CASTLE_WK) != 0
                    && (all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !board.is_square_attacked(4, Color::Black, attacks)
                    && !board.is_square_attacked(5, Color::Black, attacks)
                    && !board.is_square_attacked(6, Color::Black, attacks)
                {
                    list.push(Move::new(4, 6, Move::FLAG_CASTLE_K));
                }
                if (board.castling & CASTLE_WQ) != 0
                    && (all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !board.is_square_attacked(4, Color::Black, attacks)
                    && !board.is_square_attacked(3, Color::Black, attacks)
                    && !board.is_square_attacked(2, Color::Black, attacks)
                {
                    list.push(Move::new(4, 2, Move::FLAG_CASTLE_Q));
                }
            } else {
                if (board.castling & CASTLE_BK) != 0
                    && (all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !board.is_square_attacked(60, Color::White, attacks)
                    && !board.is_square_attacked(61, Color::White, attacks)
                    && !board.is_square_attacked(62, Color::White, attacks)
                {
                    list.push(Move::new(60, 62, Move::FLAG_CASTLE_K));
                }
                if (board.castling & CASTLE_BQ) != 0
                    && (all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !board.is_square_attacked(60, Color::White, attacks)
                    && !board.is_square_attacked(59, Color::White, attacks)
                    && !board.is_square_attacked(58, Color::White, attacks)
                {
                    list.push(Move::new(60, 58, Move::FLAG_CASTLE_Q));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::pst::PstTables;
    use crate::types::{Move, Piece};
    use crate::zobrist::Zobrist;

    #[test]
    fn quiescence_move_generation_includes_all_underpromotions() {
        let zobrist = Zobrist::new();
        let pst = PstTables::new();
        let attacks = AttackTables::new();
        let board = Board::from_fen("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", &zobrist, &pst).unwrap();
        let mut list = MoveList::new();
        generate_noisy(&board, &attacks, &mut list);

        let promotions: Vec<Move> = list
            .as_slice()
            .iter()
            .copied()
            .filter(|mv| mv.from() == 48 && mv.is_promo())
            .collect();
        assert_eq!(promotions.len(), 8);
        for promo in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
            assert!(promotions
                .iter()
                .any(|mv| mv.to() == 56 && mv.promo_piece() == Some(promo)));
            assert!(promotions
                .iter()
                .any(|mv| mv.to() == 57 && mv.promo_piece() == Some(promo)));
        }
    }
}
