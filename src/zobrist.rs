use crate::types::{Color, Piece};

pub struct Zobrist {
    pub pieces: [[[u64; 64]; 6]; 2],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Zobrist {
    pub fn new() -> Self {
        let mut seed: u64 = 0x5049_5045_5F56_3032; // "PIPE_V02"
        let mut pieces = [[[0u64; 64]; 6]; 2];
        for c in 0..2 {
            for p in 0..6 {
                for sq in 0..64 {
                    pieces[c][p][sq] = splitmix64(&mut seed);
                }
            }
        }
        let side = splitmix64(&mut seed);
        let mut castling = [0u64; 16];
        for i in 0..16 {
            castling[i] = splitmix64(&mut seed);
        }
        let mut ep_file = [0u64; 8];
        for f in 0..8 {
            ep_file[f] = splitmix64(&mut seed);
        }
        Self {
            pieces,
            side,
            castling,
            ep_file,
        }
    }

    #[inline(always)]
    pub fn piece_key(&self, color: Color, piece: Piece, sq: u8) -> u64 {
        self.pieces[color.index()][piece.index()][sq as usize]
    }
}
