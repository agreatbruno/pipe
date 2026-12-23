use crate::board::Board;
use crate::types::{Color, Piece};

#[derive(Clone, Copy, Debug, Default)]
pub struct MinorContext {
    /// 0 = centro aberto; 12 = centro muito bloqueado.
    pub closedness: i32,
    pub knight_mg: i32,
    pub bishop_mg: i32,
    pub knight_eg: i32,
    pub bishop_eg: i32,
    pub bishop_pair_mg: i32,
    pub bishop_pair_eg: i32,
}

/// Ajusta modestamente o valor prático das peças menores à estrutura. Não
/// altera o valor-base de material do tabuleiro: acrescenta apenas um termo
/// contextual, limitado, para não transformar tendências em regras absolutas.
pub fn minor_context(board: &Board) -> MinorContext {
    const CENTER: u64 = 0x0000_3C3C_3C3C_0000;
    let wp = board.pieces[Color::White.index()][Piece::Pawn.index()];
    let bp = board.pieces[Color::Black.index()][Piece::Pawn.index()];
    let center_pawns = ((wp | bp) & CENTER).count_ones() as i32;
    let locked_center = (wp & ((bp << 8) | (bp >> 8)) & CENTER).count_ones() as i32;
    let closedness = (center_pawns * 2 + locked_center * 3).clamp(0, 12);
    let openness = 12 - closedness;

    MinorContext {
        closedness,
        knight_mg: (closedness - 6) * 2,
        bishop_mg: (openness - 6) * 2,
        knight_eg: (closedness - 6),
        bishop_eg: (openness - 6),
        bishop_pair_mg: 20 + openness * 2,
        bishop_pair_eg: 28 + openness * 2,
    }
}

pub fn evaluate(board: &Board, ctx: MinorContext) -> [i32; 4] {
    let mut result = [0i32; 4]; // MG white, MG black, EG white, EG black
    for side in [Color::White, Color::Black] {
        let c = side.index();
        let knights = board.pieces[c][Piece::Knight.index()].count_ones() as i32;
        let bishops = board.pieces[c][Piece::Bishop.index()].count_ones() as i32;
        result[c] += knights * ctx.knight_mg + bishops * ctx.bishop_mg;
        result[2 + c] += knights * ctx.knight_eg + bishops * ctx.bishop_eg;
        if bishops >= 2 {
            result[c] += ctx.bishop_pair_mg;
            result[2 + c] += ctx.bishop_pair_eg;
        }
    }
    result
}
