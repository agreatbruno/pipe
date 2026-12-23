use crate::types::Color;

const CORR_SIZE: usize = 16_384; // potência de 2
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_GRAIN: i32 = 256;
const MAX_CORR: i32 = 64 * CORR_GRAIN;

/// Pawn Correction History: aprende o erro sistemático da avaliação estática
/// em cada estrutura de peões (indexada por `pawn_hash`), corrigindo a nota
/// antes das podas e decisões da busca.
pub struct CorrectionHistory {
    pawn_table: Box<[[i32; CORR_SIZE]; 2]>,
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self {
            pawn_table: Box::new([[0i32; CORR_SIZE]; 2]),
        }
    }

    pub fn clear(&mut self) {
        for c in 0..2 {
            self.pawn_table[c].fill(0);
        }
    }

    #[inline(always)]
    pub fn correct(&self, side: Color, pawn_hash: u64, raw_eval: i32) -> i32 {
        let entry = self.pawn_table[side.index()][(pawn_hash as usize) & CORR_MASK];
        (raw_eval + entry / CORR_GRAIN).clamp(-20_000, 20_000)
    }

    #[inline(always)]
    pub fn update(&mut self, side: Color, pawn_hash: u64, depth: i32, diff: i32) {
        let idx = (pawn_hash as usize) & CORR_MASK;
        let entry = &mut self.pawn_table[side.index()][idx];
        let weight = (depth * depth).min(16);
        let scaled = (diff * CORR_GRAIN).clamp(-MAX_CORR / 2, MAX_CORR / 2);
        let new_val = (*entry * (128 - weight) + scaled * weight) / 128;
        *entry = new_val.clamp(-MAX_CORR, MAX_CORR);
    }
}
