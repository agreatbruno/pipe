use super::attacks::{attackers_to, AttackMap};
use super::Score;
use crate::bitboard::pop_lsb;
use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::types::{Color, Piece};

const VICTIM_MG: [i32; 6] = [0, 12, 13, 18, 28, 0];
const VICTIM_EG: [i32; 6] = [0, 7, 8, 12, 19, 0];

pub fn evaluate(board: &Board, attacks: &AttackTables, maps: &AttackMap) -> [Score; 2] {
    let mut scores = [Score::default(); 2];
    for attacker in [Color::White, Color::Black] {
        let enemy = attacker.flip();
        let ac = attacker.index();
        let ec = enemy.index();

        // Ataques de peões contra peças: uma alavanca tática concreta, não um
        // bônus genérico por simplesmente avançar peões.
        let pawn_targets =
            maps.pawns[ac] & (board.occ[ec] & !board.pieces[ec][Piece::King.index()]);
        let mut targets = pawn_targets;
        while targets != 0 {
            let sq = pop_lsb(&mut targets);
            if let Some((_, victim)) = board.mailbox[sq as usize] {
                if victim != Piece::Pawn {
                    scores[ac].mg += match victim {
                        Piece::Knight | Piece::Bishop => 10,
                        Piece::Rook => 14,
                        Piece::Queen => 20,
                        _ => 0,
                    };
                    scores[ac].eg += match victim {
                        Piece::Knight | Piece::Bishop => 5,
                        Piece::Rook => 8,
                        Piece::Queen => 12,
                        _ => 0,
                    };
                }
            }
        }

        // Peças menores e torres atacando peças adversárias; a recompensa é
        // maior quando o alvo está insuficientemente defendido.
        for victim in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
        ] {
            let mut pieces = board.pieces[ec][victim.index()];
            while pieces != 0 {
                let sq = pop_lsb(&mut pieces);
                let bit = 1u64 << sq;
                if (maps.all[ac] & bit) == 0 {
                    continue;
                }
                let our_attackers = attackers_to(board, attacks, sq, attacker);
                let their_defenders = attackers_to(board, attacks, sq, enemy);
                let mut mg = 0;
                let mut eg = 0;
                if victim != Piece::Pawn {
                    let idx = victim.index();
                    mg += VICTIM_MG[idx] / 2;
                    eg += VICTIM_EG[idx] / 2;
                }
                if our_attackers > their_defenders {
                    mg += VICTIM_MG[victim.index()];
                    eg += VICTIM_EG[victim.index()];
                } else if our_attackers >= 2 {
                    mg += VICTIM_MG[victim.index()] / 3;
                    eg += VICTIM_EG[victim.index()] / 3;
                }
                if (maps.twice[ac] & bit) != 0 && (maps.twice[ec] & bit) == 0 {
                    mg += 4;
                    eg += 3;
                }
                scores[ac].mg += mg;
                scores[ac].eg += eg;
            }
        }

        // Casas e peças restringidas. Uma peça sob ataque e sem casa segura
        // perde alguma atividade mesmo quando não pode ser capturada de imediato.
        let enemy_non_pawns = board.occ[ec]
            & !board.pieces[ec][Piece::Pawn.index()]
            & !board.pieces[ec][Piece::King.index()];
        let restricted = enemy_non_pawns & maps.all[ac] & !maps.all[ec];
        let count = restricted.count_ones() as i32;
        scores[ac].mg += count.min(8) * 2;
        scores[ac].eg += count.min(8);
    }
    scores
}
