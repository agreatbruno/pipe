//! Avaliação clássica modular da Pipe 1.
//!
//! Cada subsistema produz scores MG/EG separados. O orquestrador realiza a
//! interpolação tapered, a escala de regra dos 50 lances e o tempo.

pub mod attacks;
pub mod king;
pub mod material;
pub mod pawns;
pub mod pieces;
pub mod threats;

use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::nnue::PipeNnue;
use crate::types::Color;
use attacks::AttackMap;
pub use pawns::PawnCache;

#[derive(Copy, Clone, Debug, Default)]
pub struct Score {
    pub mg: i32,
    pub eg: i32,
}

/// Diagnóstico por componente. Os campos antigos são mantidos para que o
/// comando UCI `eval detail` continue compatível com scripts anteriores.
#[derive(Copy, Clone, Debug)]
pub struct EvalBreakdown {
    pub base_mg: i32,
    pub base_eg: i32,
    pub pawn_mg: i32,
    pub pawn_eg: i32,
    pub positional_mg: i32,
    pub positional_eg: i32,
    pub king_safety_mg: i32,
    pub king_safety_eg: i32,
    pub mg_total: i32,
    pub eg_total: i32,
    pub threats_mg: i32,
    pub threats_eg: i32,
    pub minor_context_mg: i32,
    pub minor_context_eg: i32,
    pub phase: i32,
    pub tapered_white: i32,
    pub mop_up_white: i32,
    pub rule50_numerator: i32,
    pub side_to_move: Color,
    pub tempo: i32,
    pub score: i32,
}

#[inline(always)]
pub fn evaluate(
    board: &Board,
    attacks: &AttackTables,
    pawn_cache: &mut PawnCache,
    nnue: Option<&PipeNnue>,
) -> i32 {
    if let Some(net) = nnue {
        net.evaluate(board)
    } else {
        evaluate_classical(board, attacks, pawn_cache)
    }
}

#[inline(always)]
pub fn evaluate_classical(
    board: &Board,
    attacks: &AttackTables,
    pawn_cache: &mut PawnCache,
) -> i32 {
    evaluate_classical_detailed(board, attacks, pawn_cache).score
}

pub fn evaluate_classical_detailed(
    board: &Board,
    attacks: &AttackTables,
    pawn_cache: &mut PawnCache,
) -> EvalBreakdown {
    let base_mg = board.mg_score[0] - board.mg_score[1];
    let base_eg = board.eg_score[0] - board.eg_score[1];
    let pawn = pawns::evaluate(board, attacks, pawn_cache);
    let maps = AttackMap::build(board, attacks);
    let minor_context = material::minor_context(board);
    let material = material::evaluate(board, minor_context);
    let piece_scores = pieces::evaluate(board, attacks, &maps);
    let threat_scores = threats::evaluate(board, attacks, &maps);
    let king_scores = king::evaluate(board, attacks, &maps);

    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    for c in 0..2 {
        mg[c] = board.mg_score[c]
            + pawn.mg[c]
            + material[c]
            + piece_scores[c].mg
            + threat_scores[c].mg
            + king_scores[c].mg;
        eg[c] = board.eg_score[c]
            + pawn.eg[c]
            + material[2 + c]
            + piece_scores[c].eg
            + threat_scores[c].eg
            + king_scores[c].eg;
    }

    let pawn_mg = pawn.mg[0] - pawn.mg[1];
    let pawn_eg = pawn.eg[0] - pawn.eg[1];
    let minor_context_mg = material[0] - material[1];
    let minor_context_eg = material[2] - material[3];
    let piece_mg = piece_scores[0].mg - piece_scores[1].mg;
    let piece_eg = piece_scores[0].eg - piece_scores[1].eg;
    let threats_mg = threat_scores[0].mg - threat_scores[1].mg;
    let threats_eg = threat_scores[0].eg - threat_scores[1].eg;
    let king_safety_mg = king_scores[0].mg - king_scores[1].mg;
    let king_safety_eg = king_scores[0].eg - king_scores[1].eg;

    let positional_mg = minor_context_mg + piece_mg + threats_mg;
    let positional_eg = minor_context_eg + piece_eg + threats_eg;
    let mg_diff = mg[0] - mg[1];
    let eg_diff = eg[0] - eg[1];
    let phase = board.phase.clamp(0, 24);
    let tapered_white = (mg_diff * phase + eg_diff * (24 - phase)) / 24;

    let mut mop_up_white = 0;
    let mut score_white = tapered_white;
    let kings = [board.king_sq(Color::White), board.king_sq(Color::Black)];
    if phase <= 5 && score_white.abs() > 420 && kings[0] < 64 && kings[1] < 64 {
        let winner = if score_white > 0 { 0 } else { 1 };
        let loser = 1 - winner;
        let winner_color = if winner == 0 {
            Color::White
        } else {
            Color::Black
        };
        let winner_has_force = board.has_non_pawn_material(winner_color);
        let loser_has_heavy = board.pieces[loser][crate::types::Piece::Queen.index()] != 0
            || board.pieces[loser][crate::types::Piece::Rook.index()] != 0;
        if winner_has_force && !loser_has_heavy {
            let lr = (kings[loser] >> 3) as i32;
            let lf = (kings[loser] & 7) as i32;
            let wr = (kings[winner] >> 3) as i32;
            let wf = (kings[winner] & 7) as i32;
            let center_distance = (lr * 2 - 7).abs() + (lf * 2 - 7).abs();
            let king_distance = (wr - lr).abs().max((wf - lf).abs());
            let mop = (center_distance * 2 + (7 - king_distance) * 2).clamp(0, 48);
            mop_up_white = if winner == 0 { mop } else { -mop };
            score_white += mop_up_white;
        }
    }

    // Escala gradual perto do limite de 50 lances, preservando uma margem
    // mínima porque o motor ainda precisa reconhecer progresso/ameaças.
    let rule50_numerator = if board.halfmove > 50 {
        (100 - board.halfmove.min(100) as i32).max(10)
    } else {
        50
    };
    if board.halfmove > 50 {
        score_white = score_white * rule50_numerator / 50;
    }

    let tempo = 10;
    let side_score = if board.side == Color::White {
        score_white
    } else {
        -score_white
    };
    EvalBreakdown {
        base_mg,
        base_eg,
        pawn_mg,
        pawn_eg,
        positional_mg,
        positional_eg,
        king_safety_mg,
        king_safety_eg,
        mg_total: mg_diff,
        eg_total: eg_diff,
        threats_mg,
        threats_eg,
        minor_context_mg,
        minor_context_eg,
        phase,
        tapered_white,
        mop_up_white,
        rule50_numerator,
        side_to_move: board.side,
        tempo,
        score: side_score + tempo,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::STARTPOS_FEN;
    use crate::pst::PstTables;
    use crate::zobrist::Zobrist;

    fn board(fen: &str) -> (Board, AttackTables) {
        let z = Zobrist::new();
        let pst = PstTables::new();
        let attacks = AttackTables::new();
        (Board::from_fen(fen, &z, &pst).unwrap(), attacks)
    }

    fn score(fen: &str) -> i32 {
        let (b, a) = board(fen);
        let mut cache = PawnCache::new();
        evaluate_classical(&b, &a, &mut cache)
    }

    #[test]
    fn repeated_evaluation_is_stable_with_and_without_pawn_cache() {
        let (b, a) = board(STARTPOS_FEN);
        let mut one = PawnCache::new();
        let mut two = PawnCache::new();
        assert_eq!(
            evaluate_classical(&b, &a, &mut one),
            evaluate_classical(&b, &a, &mut one)
        );
        assert_eq!(
            evaluate_classical(&b, &a, &mut one),
            evaluate_classical(&b, &a, &mut two)
        );
    }

    #[test]
    fn detailed_components_reconcile_with_board_incremental_score() {
        let (b, a) = board(STARTPOS_FEN);
        let mut cache = PawnCache::new();
        let d = evaluate_classical_detailed(&b, &a, &mut cache);
        assert_eq!(
            d.base_mg + d.pawn_mg + d.positional_mg + d.king_safety_mg,
            d.mg_total
        );
        assert_eq!(
            d.base_eg + d.pawn_eg + d.positional_eg + d.king_safety_eg,
            d.eg_total
        );
        assert_eq!(
            d.score,
            d.tempo
                + if b.side == Color::White {
                    d.tapered_white + d.mop_up_white
                } else {
                    -(d.tapered_white + d.mop_up_white)
                }
        );
    }

    #[test]
    fn advanced_passed_pawn_is_valued_above_distant_passed_pawn() {
        let d4 = score("7k/8/8/8/3P4/8/8/7K w - - 0 1");
        let d5 = score("7k/8/8/3P4/8/8/8/7K w - - 0 1");
        assert!(d5 > d4, "d4={d4}, d5={d5}");
    }

    #[test]
    fn enemy_control_of_queening_square_reduces_passed_pawn_value() {
        let controlled = score("2k5/8/1p2p1pp/4PpP1/5P2/3B4/1p3K1P/8 b - - 0 1");
        let uncontrolled = score("2k5/8/1p2p1pp/4PpP1/5P2/1B6/1p3K1P/8 b - - 0 1");
        assert!(
            uncontrolled > controlled,
            "controlled={controlled}, uncontrolled={uncontrolled}"
        );
    }

    #[test]
    fn pawn_cache_does_not_reuse_non_pawn_promotion_route_terms() {
        let (controlled, attacks) = board("2k5/8/1p2p1pp/4PpP1/5P2/3B4/1p3K1P/8 b - - 0 1");
        let (uncontrolled, attacks2) = board("2k5/8/1p2p1pp/4PpP1/5P2/1B6/1p3K1P/8 b - - 0 1");
        assert_eq!(controlled.pawn_hash, uncontrolled.pawn_hash);
        let mut shared = PawnCache::new();
        let _ = evaluate_classical(&controlled, &attacks, &mut shared);
        let shared_score = evaluate_classical(&uncontrolled, &attacks2, &mut shared);
        let mut fresh = PawnCache::new();
        let fresh_score = evaluate_classical(&uncontrolled, &attacks2, &mut fresh);
        assert_eq!(
            shared_score, fresh_score,
            "route terms depend on non-pawn pieces and must not leak through pawn hash cache"
        );
    }

    #[test]
    fn closed_center_increases_knight_context_and_open_center_increases_bishop_context() {
        let (closed, _) = board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
        let (open, _) = board("rnbqkbnr/pppp1ppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
        let closed_ctx = material::minor_context(&closed);
        let open_ctx = material::minor_context(&open);
        assert!(closed_ctx.knight_mg > open_ctx.knight_mg);
        assert!(open_ctx.bishop_mg > closed_ctx.bishop_mg);
    }

    #[test]
    fn bishop_pair_bonus_is_contextual_not_a_constant() {
        let (closed, _) = board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
        let (open, _) = board("rnbqkbnr/pppp1ppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
        assert!(
            material::minor_context(&open).bishop_pair_mg
                > material::minor_context(&closed).bishop_pair_mg
        );
    }
}
