use crate::bitboard::{pop_lsb, AttackTables};
use crate::board::Board;
use crate::types::{Color, Piece};

const PASSED_MG: [i32; 8] = [0, 4, 10, 19, 34, 58, 96, 0];
const PASSED_EG: [i32; 8] = [0, 8, 18, 34, 58, 100, 170, 0];

#[derive(Copy, Clone, Default)]
pub struct PawnEntry {
    pub key: u64,
    pub mg: [i32; 2],
    pub eg: [i32; 2],
    pub passed: [u64; 2],
    pub candidates: [u64; 2],
}

pub struct PawnCache {
    entries: Vec<PawnEntry>,
}

impl PawnCache {
    pub fn new() -> Self {
        Self {
            entries: vec![PawnEntry::default(); 16_384],
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.entries.fill(PawnEntry::default());
    }

    #[inline(always)]
    fn probe(&self, key: u64) -> Option<PawnEntry> {
        let entry = self.entries[(key as usize) & (self.entries.len() - 1)];
        if key != 0 && entry.key == key {
            Some(entry)
        } else {
            None
        }
    }

    #[inline(always)]
    fn store(&mut self, entry: PawnEntry) {
        if entry.key != 0 {
            let idx = (entry.key as usize) & (self.entries.len() - 1);
            self.entries[idx] = entry;
        }
    }
}

#[inline]
fn support_span(attacks: &AttackTables, color: Color, sq: u8) -> u64 {
    let rank = (sq >> 3) as usize;
    let file = (sq & 7) as usize;
    let mut ranks = 0u64;
    if color == Color::White {
        for r in 0..=rank {
            ranks |= 0xFFu64 << (r * 8);
        }
    } else {
        for r in rank..8 {
            ranks |= 0xFFu64 << (r * 8);
        }
    }
    ranks & attacks.adjacent_files[file]
}

#[inline]
fn king_distance(a: u8, b: u8) -> i32 {
    let dr = ((a >> 3) as i32 - (b >> 3) as i32).abs();
    let df = ((a & 7) as i32 - (b & 7) as i32).abs();
    dr.max(df)
}

/// Parte cacheável: depende somente dos peões e do pawn hash. Nenhuma
/// informação de reis, peças maiores ou ocupação não-péon entra nesta fase.
fn evaluate_structure(board: &Board, attacks: &AttackTables) -> PawnEntry {
    let pawns = [
        board.pieces[Color::White.index()][Piece::Pawn.index()],
        board.pieces[Color::Black.index()][Piece::Pawn.index()],
    ];
    let mut entry = PawnEntry {
        key: board.pawn_hash,
        ..PawnEntry::default()
    };

    for side in [Color::White, Color::Black] {
        let c = side.index();
        let opp = side.flip().index();
        let mut files_present = 0u8;
        let mut own = pawns[c];
        while own != 0 {
            let sq = pop_lsb(&mut own);
            let file = (sq & 7) as usize;
            let rank = (sq >> 3) as usize;
            let rel = if side == Color::White { rank } else { 7 - rank };
            files_present |= 1 << file;

            let same_file_ahead = pawns[c] & attacks.forward_mask[c][sq as usize];
            if same_file_ahead != 0 {
                entry.mg[c] -= 10;
                entry.eg[c] -= 18;
            }

            let adjacent = pawns[c] & attacks.adjacent_files[file];
            let supported = (attacks.pawn_attacks(side.flip(), sq) & pawns[c]) != 0;
            let phalanx = (adjacent & (0xFFu64 << (rank * 8))) != 0;
            if adjacent == 0 {
                entry.mg[c] -= 13;
                entry.eg[c] -= 17;
            } else if supported {
                entry.mg[c] += 7 + rel as i32;
                entry.eg[c] += 6 + rel as i32;
            } else if phalanx {
                entry.mg[c] += 5 + rel as i32 / 2;
                entry.eg[c] += 4 + rel as i32 / 2;
            }

            let push_sq_i = sq as i32 + if side == Color::White { 8 } else { -8 };
            if (0..64).contains(&push_sq_i) {
                let push_sq = push_sq_i as u8;
                let enemy_controls_push = (attacks.pawn_attacks(side, push_sq) & pawns[opp]) != 0;
                let potential_support = (support_span(attacks, side, sq) & pawns[c]) != 0;
                let enemy_on_file_ahead = (pawns[opp] & attacks.forward_mask[c][sq as usize]) != 0;
                if enemy_controls_push && !potential_support && !enemy_on_file_ahead {
                    entry.mg[c] -= 10 + rel as i32 * 2;
                    entry.eg[c] -= 8 + rel as i32;
                }
            }

            let enemy_in_span = pawns[opp] & attacks.passed_mask[c][sq as usize];
            if enemy_in_span == 0 {
                entry.passed[c] |= 1u64 << sq;
                entry.mg[c] += PASSED_MG[rel];
                entry.eg[c] += PASSED_EG[rel];
            } else {
                let supporters =
                    (attacks.pawn_attacks(side.flip(), sq) & pawns[c]).count_ones() as i32;
                let blockers = enemy_in_span.count_ones() as i32;
                let push_sq_unsafe = if (0..64).contains(&push_sq_i) {
                    (attacks.pawn_attacks(side, push_sq_i as u8) & pawns[opp]) != 0
                } else {
                    true
                };
                if supporters > 0 && blockers <= supporters && !push_sq_unsafe {
                    entry.candidates[c] |= 1u64 << sq;
                    entry.mg[c] += PASSED_MG[rel] / 3;
                    entry.eg[c] += PASSED_EG[rel] / 3;
                }
            }
        }

        // Peões separados em muitas ilhas exigem mais coordenação.
        let mut islands = 0i32;
        let mut previous = false;
        for file in 0..8 {
            let present = (files_present & (1 << file)) != 0;
            if present && !previous {
                islands += 1;
            }
            previous = present;
        }
        if islands > 1 {
            entry.mg[c] -= (islands - 1) * 3;
            entry.eg[c] -= (islands - 1) * 5;
        }
    }
    entry
}

/// Parte dinâmica: a corrida de promoção depende de peças, casas controladas,
/// ocupação e posição dos reis; portanto, nunca pode ser armazenada só por
/// `pawn_hash`. É recalculada mesmo quando a estrutura veio do cache.
fn add_passed_pawn_routes(board: &Board, attacks: &AttackTables, entry: &mut PawnEntry) {
    for side in [Color::White, Color::Black] {
        let c = side.index();
        let opp = side.flip().index();
        let mut passed = entry.passed[c];
        while passed != 0 {
            let sq = pop_lsb(&mut passed);
            let rank = (sq >> 3) as i32;
            let rel = if side == Color::White { rank } else { 7 - rank };
            let forward = if side == Color::White { 8 } else { -8 };
            let file = (sq & 7) as i32;
            let promo = (if side == Color::White {
                56 + file
            } else {
                file
            }) as u8;
            let steps = 7 - rel;
            let next = sq as i32 + forward;
            let mut route_clear = true;
            let mut route_safe = true;
            let mut first_step_unsafe = false;
            let mut promotion_square_unsafe = false;

            for step in 1..=steps {
                let path_i = sq as i32 + forward * step;
                if !(0..64).contains(&path_i) {
                    route_clear = false;
                    route_safe = false;
                    break;
                }
                let path_sq = path_i as u8;
                if (board.occ[2] & (1u64 << path_sq)) != 0 {
                    route_clear = false;
                }
                let enemy_attacks = board.is_square_attacked(path_sq, side.flip(), attacks);
                let friendly_attacks = board.is_square_attacked(path_sq, side, attacks);
                if enemy_attacks && !friendly_attacks {
                    route_safe = false;
                    if step == 1 {
                        first_step_unsafe = true;
                    }
                    if path_sq == promo {
                        promotion_square_unsafe = true;
                    }
                }
            }

            if (0..64).contains(&next) {
                let front_sq = next as u8;
                if (board.occ[2] & (1u64 << front_sq)) != 0 {
                    entry.mg[c] -= 5;
                    entry.eg[c] -= PASSED_EG[rel as usize] / 3;
                } else if first_step_unsafe {
                    entry.eg[c] -= 8 + rel * 2;
                } else {
                    entry.eg[c] += rel * 2;
                }
            }
            if promotion_square_unsafe {
                let penalty = if steps <= 2 {
                    PASSED_EG[rel as usize] * 3 / 4 + 55 + rel * 7
                } else if steps <= 4 {
                    16 + rel * 3
                } else {
                    7 + rel * 2
                };
                entry.eg[c] -= penalty;
            }
            if steps > 0 && route_clear && route_safe {
                let enemy_non_pawns = board.pieces[opp][Piece::Knight.index()]
                    | board.pieces[opp][Piece::Bishop.index()]
                    | board.pieces[opp][Piece::Rook.index()]
                    | board.pieces[opp][Piece::Queen.index()];
                let enemy_moves = steps + if board.side != side { 1 } else { 0 };
                if enemy_non_pawns == 0
                    && king_distance(board.king_sq(side.flip()), promo) > enemy_moves
                {
                    entry.eg[c] += 30 + (rel - 4).max(0) * 8;
                }
            }
            if rel >= 4 {
                let own_king = board.king_sq(side);
                let enemy_king = board.king_sq(side.flip());
                let own_d = king_distance(own_king, promo);
                let enemy_d = king_distance(enemy_king, promo);
                entry.eg[c] += ((own_d - enemy_d) * (rel - 3) * 2).clamp(-24, 24);
                if steps > 0 {
                    let block_sq = if (0..64).contains(&next) {
                        next as u8
                    } else {
                        promo
                    };
                    let enemy_block = king_distance(enemy_king, block_sq);
                    let own_block = king_distance(own_king, block_sq);
                    entry.eg[c] += ((enemy_block - own_block) * (rel - 3)).clamp(-18, 18);
                }
            }
        }
    }
}

pub fn evaluate(board: &Board, attacks: &AttackTables, cache: &mut PawnCache) -> PawnEntry {
    let mut entry = if let Some(hit) = cache.probe(board.pawn_hash) {
        hit
    } else {
        let fresh = evaluate_structure(board, attacks);
        cache.store(fresh);
        fresh
    };
    add_passed_pawn_routes(board, attacks, &mut entry);
    entry
}
