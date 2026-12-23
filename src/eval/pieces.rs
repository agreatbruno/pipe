use super::attacks::AttackMap;
use super::Score;
use crate::bitboard::{pop_lsb, AttackTables};
use crate::board::Board;
use crate::types::{Color, Piece};

#[inline]
fn enemy_pawn_attackers(board: &Board, attacks: &AttackTables, sq: u8, enemy: Color) -> u64 {
    attacks.pawn_attacks(enemy.flip(), sq) & board.pieces[enemy.index()][Piece::Pawn.index()]
}

pub fn evaluate(board: &Board, attacks: &AttackTables, maps: &AttackMap) -> [Score; 2] {
    let pawns = [
        board.pieces[0][Piece::Pawn.index()],
        board.pieces[1][Piece::Pawn.index()],
    ];
    let mut scores = [Score::default(); 2];
    for side in [Color::White, Color::Black] {
        let c = side.index();
        let enemy = side.flip();
        let ec = enemy.index();
        let safe = !board.occ[c] & !maps.pawns[ec];

        let mut knights = board.pieces[c][Piece::Knight.index()];
        while knights != 0 {
            let sq = pop_lsb(&mut knights);
            let moves = attacks.knight[sq as usize] & safe;
            let mobility = moves.count_ones() as i32;
            scores[c].mg += (mobility - 4).clamp(-4, 8) * 4;
            scores[c].eg += (mobility - 4).clamp(-4, 8) * 3;
            let rel_rank = if side == Color::White {
                sq >> 3
            } else {
                7 - (sq >> 3)
            };
            let file = (sq & 7) as usize;
            let supported = (attacks.pawn_attacks(enemy, sq) & pawns[c]) != 0;
            let can_be_challenged = enemy_pawn_attackers(board, attacks, sq, enemy) != 0;
            if (3..=5).contains(&rel_rank) && supported && !can_be_challenged {
                scores[c].mg += 24;
                scores[c].eg += 17;
            } else if (3..=5).contains(&rel_rank) && supported {
                scores[c].mg += 9;
                scores[c].eg += 7;
            }
            if (2..=5).contains(&file) && (2..=5).contains(&rel_rank) {
                scores[c].mg += 4;
                scores[c].eg += 5;
            }
            if mobility <= 2 && rel_rank <= 2 {
                scores[c].mg -= 8;
            }
        }

        let mut bishops = board.pieces[c][Piece::Bishop.index()];
        while bishops != 0 {
            let sq = pop_lsb(&mut bishops);
            let moves = attacks.bishop_attacks(sq, board.occ[2]);
            let mobility = (moves & safe).count_ones() as i32;
            scores[c].mg += (mobility - 6).clamp(-5, 9) * 3;
            scores[c].eg += (mobility - 6).clamp(-5, 9) * 4;

            let light = (1u64 << sq) & 0x55AA_55AA_55AA_55AA != 0;
            let same_color = if light {
                0x55AA_55AA_55AA_55AA
            } else {
                !0x55AA_55AA_55AA_55AA
            };
            let central_own_pawns =
                (pawns[c] & same_color & 0x0000_3C3C_3C3C_0000).count_ones() as i32;
            let own_same_color = (pawns[c] & same_color).count_ones() as i32;
            let badness = (central_own_pawns * 4 + own_same_color.saturating_sub(4) * 2).min(22);
            scores[c].mg -= badness;
            scores[c].eg -= badness / 2;

            // Bispo ativo numa diagonal longa recebe um sinal modesto; não
            // recompensa uma diagonal que termina imediatamente num peão próprio.
            let long_diagonal = moves & 0x0000_3C3C_3C3C_0000;
            if long_diagonal.count_ones() >= 4 {
                scores[c].mg += 5;
                scores[c].eg += 7;
            }
        }

        let mut rooks = board.pieces[c][Piece::Rook.index()];
        while rooks != 0 {
            let sq = pop_lsb(&mut rooks);
            let file = (sq & 7) as usize;
            let own_file_pawns = pawns[c] & attacks.file_mask[file];
            let enemy_file_pawns = pawns[ec] & attacks.file_mask[file];
            if own_file_pawns == 0 {
                if enemy_file_pawns == 0 {
                    scores[c].mg += 27;
                    scores[c].eg += 18;
                } else {
                    scores[c].mg += 14;
                    scores[c].eg += 10;
                }
            }
            let rel_rank = if side == Color::White {
                sq >> 3
            } else {
                7 - (sq >> 3)
            };
            if rel_rank == 6 {
                scores[c].mg += 18;
                scores[c].eg += 27;
            }
            let rook_attacks = attacks.rook_attacks(sq, board.occ[2]);
            if (rook_attacks & board.pieces[c][Piece::Rook.index()]) != 0 {
                scores[c].mg += 7;
                scores[c].eg += 9;
            }
            let mobility = (rook_attacks & safe).count_ones() as i32;
            scores[c].mg += (mobility - 7).clamp(-4, 8) * 2;
            scores[c].eg += (mobility - 7).clamp(-4, 8) * 3;
        }

        let mut queens = board.pieces[c][Piece::Queen.index()];
        while queens != 0 {
            let sq = pop_lsb(&mut queens);
            let mobility = (attacks.queen_attacks(sq, board.occ[2]) & safe).count_ones() as i32;
            scores[c].mg += (mobility - 12).clamp(-8, 10);
            scores[c].eg += (mobility - 12).clamp(-8, 10) * 2;
        }

        // Rei ativo no final; a segurança defensiva é calculada em king.rs.
        if board.phase <= 10 {
            let sq = board.king_sq(side);
            let r = (sq >> 3) as i32;
            let f = (sq & 7) as i32;
            let center_distance = (r * 2 - 7).abs() + (f * 2 - 7).abs();
            scores[c].eg += 14 - center_distance * 2;
        }
    }
    scores
}
