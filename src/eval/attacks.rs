use crate::bitboard::{pop_lsb, AttackTables};
use crate::board::Board;
use crate::types::{Color, Piece};

/// Ataques agregados por lado e por tipo de peça. `twice` identifica casas
/// alcançadas por pelo menos duas peças distintas do mesmo lado.
#[derive(Clone, Copy, Default)]
pub struct AttackMap {
    pub by_piece: [[u64; 6]; 2],
    pub all: [u64; 2],
    pub twice: [u64; 2],
    pub pawns: [u64; 2],
}

impl AttackMap {
    pub fn build(board: &Board, attacks: &AttackTables) -> Self {
        let mut map = Self::default();
        for side in [Color::White, Color::Black] {
            let c = side.index();
            for piece_idx in 0..6 {
                let piece = Piece::from_index(piece_idx);
                let mut pieces = board.pieces[c][piece_idx];
                while pieces != 0 {
                    let sq = pop_lsb(&mut pieces);
                    let targets = match piece {
                        Piece::Pawn => attacks.pawn_attacks(side, sq),
                        Piece::Knight => attacks.knight[sq as usize],
                        Piece::Bishop => attacks.bishop_attacks(sq, board.occ[2]),
                        Piece::Rook => attacks.rook_attacks(sq, board.occ[2]),
                        Piece::Queen => attacks.queen_attacks(sq, board.occ[2]),
                        Piece::King => attacks.king[sq as usize],
                    };
                    map.twice[c] |= map.all[c] & targets;
                    map.all[c] |= targets;
                    map.by_piece[c][piece_idx] |= targets;
                    if piece == Piece::Pawn {
                        map.pawns[c] |= targets;
                    }
                }
            }
        }
        map
    }
}

/// Número de atacantes geométricos de `by` sobre `sq`. Peças cravadas são
/// contabilizadas como atacantes, aproximação deliberada e barata para HCE.
#[inline]
pub fn attackers_to(board: &Board, attacks: &AttackTables, sq: u8, by: Color) -> u32 {
    if sq >= 64 {
        return 0;
    }
    let c = by.index();
    let occ = board.occ[2];
    let pawns = attacks.pawn_attacks(by.flip(), sq) & board.pieces[c][Piece::Pawn.index()];
    let knights = attacks.knight[sq as usize] & board.pieces[c][Piece::Knight.index()];
    let bishops = attacks.bishop_attacks(sq, occ)
        & (board.pieces[c][Piece::Bishop.index()] | board.pieces[c][Piece::Queen.index()]);
    let rooks = attacks.rook_attacks(sq, occ)
        & (board.pieces[c][Piece::Rook.index()] | board.pieces[c][Piece::Queen.index()]);
    let kings = attacks.king[sq as usize] & board.pieces[c][Piece::King.index()];
    (pawns | knights | bishops | rooks | kings).count_ones()
}
