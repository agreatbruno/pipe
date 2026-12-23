use super::attacks::AttackMap;
use super::Score;
use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::types::{Color, Piece};

const ATTACK_WEIGHT: [i32; 6] = [0, 2, 2, 3, 5, 0];

#[inline]
fn square(file: i32, rank: i32) -> Option<u8> {
    if (0..8).contains(&file) && (0..8).contains(&rank) {
        Some((rank * 8 + file) as u8)
    } else {
        None
    }
}

pub fn evaluate(board: &Board, attacks: &AttackTables, maps: &AttackMap) -> [Score; 2] {
    let mut scores = [Score::default(); 2];
    for side in [Color::White, Color::Black] {
        let c = side.index();
        let enemy = side.flip();
        let ec = enemy.index();
        let king_sq = board.king_sq(side);
        if king_sq >= 64 {
            continue;
        }
        let file = (king_sq & 7) as i32;
        let rank = (king_sq >> 3) as i32;
        let forward = if side == Color::White { 1 } else { -1 };
        let friendly_pawns = board.pieces[c][Piece::Pawn.index()];
        let enemy_pawns = board.pieces[ec][Piece::Pawn.index()];
        let mut shelter = 0i32;

        for df in -1..=1 {
            let f = file + df;
            if !(0..8).contains(&f) {
                continue;
            }
            let one = square(f, rank + forward);
            let two = square(f, rank + 2 * forward);
            let three = square(f, rank + 3 * forward);
            let has_one = one
                .map(|sq| friendly_pawns & (1u64 << sq) != 0)
                .unwrap_or(false);
            let has_two = two
                .map(|sq| friendly_pawns & (1u64 << sq) != 0)
                .unwrap_or(false);
            if has_one {
                shelter += 13;
            } else if has_two {
                shelter += 7;
            } else if (friendly_pawns & attacks.file_mask[f as usize]) == 0 {
                shelter -= 10;
            }
            if two
                .map(|sq| enemy_pawns & (1u64 << sq) != 0)
                .unwrap_or(false)
            {
                shelter -= 7;
            } else if three
                .map(|sq| enemy_pawns & (1u64 << sq) != 0)
                .unwrap_or(false)
            {
                shelter -= 4;
            }
        }

        // Torre ou dama numa coluna aberta adjacente ao rei agrava o perigo.
        for f in (file - 1)..=(file + 1) {
            if !(0..8).contains(&f) {
                continue;
            }
            let file_mask = attacks.file_mask[f as usize];
            if (friendly_pawns & file_mask) == 0 {
                let enemy_heavy =
                    board.pieces[ec][Piece::Rook.index()] | board.pieces[ec][Piece::Queen.index()];
                if (enemy_heavy & file_mask) != 0 {
                    shelter -= 8;
                }
            }
        }
        scores[c].mg += shelter;
        scores[c].eg += shelter / 6;

        let ring = attacks.king[king_sq as usize] | (1u64 << king_sq);
        let mut attackers = 0i32;
        let mut attack_weight = 0i32;
        let mut ring_hits = 0i32;
        for piece_idx in [
            Piece::Knight.index(),
            Piece::Bishop.index(),
            Piece::Rook.index(),
            Piece::Queen.index(),
        ] {
            let hit = maps.by_piece[ec][piece_idx] & ring;
            if hit != 0 {
                attackers += 1;
                attack_weight += ATTACK_WEIGHT[piece_idx];
                ring_hits += hit.count_ones() as i32;
            }
        }
        if attackers >= 2 && ring_hits >= 2 {
            let weak_ring = (ring & !maps.all[c] & maps.all[ec]).count_ones() as i32;
            let mut danger = attackers * 11 + attack_weight * 5 + ring_hits * 3 + weak_ring * 2;
            if board.pieces[ec][Piece::Queen.index()] == 0 {
                danger = danger * 55 / 100;
            }
            let penalty = (danger * danger / 34).clamp(0, 520);
            scores[c].mg -= penalty;
            scores[c].eg -= penalty / 8;
        }
    }
    scores
}
