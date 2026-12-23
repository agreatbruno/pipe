use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::corrhist::CorrectionHistory;
use crate::eval::{evaluate, PawnCache};
use crate::movegen::{generate_noisy, generate_pseudo_legal};
use crate::nnue::{NnueAccumulator, PipeNnue};
use crate::pst::PstTables;
use crate::see::see_ge;
use crate::timeman::TimeLimits;
use crate::tt::{TranspositionTable, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER};
use crate::types::{
    Color, Move, MoveList, Piece, DRAW_SCORE, INF, MATE_BOUND, MATE_SCORE, MAX_MOVES, MAX_PLY,
};
use crate::zobrist::Zobrist;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

const MVV_LVA: [[i32; 6]; 6] = [
    [105, 104, 103, 102, 101, 100],
    [205, 204, 203, 202, 201, 200],
    [305, 304, 303, 302, 301, 300],
    [405, 404, 403, 402, 401, 400],
    [505, 504, 503, 502, 501, 500],
    [605, 604, 603, 602, 601, 600],
];

const PIECE_VALUE_QS: [i32; 6] = [100, 325, 340, 500, 975, 20_000];
const MAX_HISTORY: i32 = 16_384;
const MAX_CHECK_EXTENSIONS_PER_LINE: u8 = 2;
// Re-search an LMR result that lands close to alpha: reduced fail-lows can
// otherwise hide moves whose full-depth score would improve the bound.
const LMR_RESEARCH_MARGIN_CP: i32 = 50;
const INITIAL_ASPIRATION_DELTA_CP: i32 = 8;
const MAX_ASPIRATION_FAILURES: u8 = 4;
// SEE pruning is deliberately more permissive in the principal variation so
// exchanges that are material-losing but tactically justified are not hidden.
const PV_QSEARCH_SEE_THRESHOLD: i32 = -200;
const NON_PV_QSEARCH_SEE_THRESHOLD: i32 = -100;
// A PV quiescence line may include quiet checks for its first three plies.
// This is bounded to expose forcing sacrificial attacks without opening an
// unbounded quiet-check tree.
const PV_QSEARCH_QUIET_CHECK_PLIES: u8 = 3;
const KING_ZONE_CAPTURE_ORDER_BASE: i32 = 1_050_000;

#[inline(always)]
fn correction_residual(best_score: i32, corrected_static_eval: i32) -> i32 {
    (best_score - corrected_static_eval).clamp(-300, 300)
}

#[inline(always)]
fn root_score_drop(previous: i32, current: i32) -> i32 {
    previous.saturating_sub(current).max(0)
}

#[inline(always)]
fn is_improving_position(
    current_eval: i32,
    two_plies_ago_eval: i32,
    ply: usize,
    in_check: bool,
) -> bool {
    !in_check && ply >= 2 && two_plies_ago_eval != -INF && current_eval > two_plies_ago_eval
}

#[derive(Clone, Copy)]
enum SingularProbeOutcome {
    ExtendOne,
    MultiCut,
    NoExtension,
}

#[inline(always)]
fn singular_probe_outcome(s_score: i32, singular_beta: i32, beta: i32) -> SingularProbeOutcome {
    if s_score < singular_beta {
        SingularProbeOutcome::ExtendOne
    } else if singular_beta >= beta {
        SingularProbeOutcome::MultiCut
    } else {
        SingularProbeOutcome::NoExtension
    }
}

#[inline(always)]
fn should_stop_after_mate_found(
    score: i32,
    depth: i32,
    infinite: bool,
    exact_search_limit: bool,
) -> bool {
    // A forced win is already optimal; a forced loss is not. Explicit UCI
    // limits (depth/nodes/movetime) are honored instead of ending early.
    !infinite && !exact_search_limit && depth >= 4 && score > MATE_BOUND
}

#[inline(always)]
fn has_null_move_material(board: &Board) -> bool {
    // A single minor piece is not enough to make a null move safe in many
    // pawn endings: zugzwang can invalidate the null-move assumption. Keep
    // NMP for positions with a rook/queen or at least two minor pieces.
    let side = board.side.index();
    let majors = board.pieces[side][Piece::Rook.index()] | board.pieces[side][Piece::Queen.index()];
    if majors != 0 {
        return true;
    }
    let minors = board.pieces[side][Piece::Knight.index()].count_ones()
        + board.pieces[side][Piece::Bishop.index()].count_ones();
    minors >= 2
}

#[inline(always)]
fn qsearch_prunes_move(
    in_check: bool,
    gives_check: bool,
    see_passes: bool,
    delta_prunable: bool,
) -> bool {
    !in_check && !gives_check && (!see_passes || delta_prunable)
}

#[inline(always)]
fn should_research_lmr(reduced_score: i32, alpha: i32, reduction: i32) -> bool {
    reduction > 0 && reduced_score > alpha - LMR_RESEARCH_MARGIN_CP
}

#[inline(always)]
fn constrain_lmr_reduction(
    reduction: i32,
    is_quiet: bool,
    is_pv: bool,
    is_promotion: bool,
) -> i32 {
    if !is_quiet || is_promotion || is_pv {
        0
    } else {
        reduction.max(0)
    }
}

#[inline]
fn is_legal_root_move(
    board: &mut Board,
    candidate: Move,
    root_moves: Option<&[Move]>,
    ctx: &SearchContext,
) -> bool {
    if candidate.is_null()
        || root_moves.map_or(false, |allowed| !allowed.contains(&candidate))
    {
        return false;
    }

    let mut list = MoveList::new();
    generate_pseudo_legal(board, &ctx.attacks, &mut list);
    if !list.as_slice().contains(&candidate) {
        return false;
    }

    if let Some(undo) = board.make_move(candidate, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
        board.unmake_move(candidate, undo, &ctx.zobrist, &ctx.pst);
        true
    } else {
        false
    }
}

#[inline(always)]
fn move_lands_in_enemy_king_zone(board: &Board, mv: Move, attacks: &AttackTables) -> bool {
    let enemy_king = board.king_sq(board.side.flip());
    if enemy_king >= 64 {
        return false;
    }
    let zone = attacks.king[enemy_king as usize] | (1u64 << enemy_king);
    (zone & (1u64 << mv.to())) != 0
}

#[inline(always)]
fn limit_king_ring_quiet_lmr_reduction(
    reduction: i32,
    is_quiet: bool,
    lands_in_enemy_king_zone: bool,
    attacks_enemy_king_zone: bool,
) -> i32 {
    if is_quiet && (lands_in_enemy_king_zone || attacks_enemy_king_zone) {
        reduction.min(1)
    } else {
        reduction
    }
}

// A quiet move can be tactically forcing without landing next to the king.
// For example, Rc3-g3 attacks the g7 pawn in the king ring around Kg8. Inspect
// the moved piece after the move, rather than relying only on its destination.
#[inline(always)]
fn quiet_move_attacks_enemy_king_zone_after_move(
    board_after: &Board,
    mv: Move,
    moving_piece: usize,
    attacks: &AttackTables,
) -> bool {
    let enemy_king = board_after.king_sq(board_after.side);
    if enemy_king >= 64 {
        return false;
    }

    let king_zone = attacks.king[enemy_king as usize] | (1u64 << enemy_king);
    let from = mv.to() as usize;
    let occupancy = board_after.occ[2];
    let moving_color = board_after.side.flip().index();
    let attacked = match Piece::from_index(moving_piece) {
        Piece::Pawn => attacks.pawn[moving_color][from],
        Piece::Knight => attacks.knight[from],
        Piece::Bishop => attacks.bishop_attacks(mv.to(), occupancy),
        Piece::Rook => attacks.rook_attacks(mv.to(), occupancy),
        Piece::Queen => attacks.queen_attacks(mv.to(), occupancy),
        Piece::King => attacks.king[from],
    };

    (attacked & king_zone) != 0
}

// Detects pressure by at least two distinct enemy piece types on the side-to-move
// king's zone. Pinned pieces deliberately count: this is a conservative pruning
// valve, so over-searching is preferable to pruning an attack.
// Pawns and kings are excluded; the specified valve covers N/B/R/Q.
#[inline(always)]
fn king_ring_under_multi_type_attack(board: &Board, attacks: &AttackTables) -> bool {
    let king_sq = board.king_sq(board.side);
    if king_sq >= 64 {
        return false;
    }

    let ring = attacks.king[king_sq as usize] | (1u64 << king_sq);
    let enemy = board.side.flip().index();
    let occ = board.occ[2];
    let mut attacking_types = 0u8;

    let mut pieces = board.pieces[enemy][Piece::Knight.index()];
    while pieces != 0 {
        let sq = pieces.trailing_zeros() as u8;
        pieces &= pieces - 1;
        if (attacks.knight[sq as usize] & ring) != 0 {
            attacking_types += 1;
            break;
        }
    }

    if attacking_types >= 2 {
        return true;
    }

    let mut pieces = board.pieces[enemy][Piece::Bishop.index()];
    while pieces != 0 {
        let sq = pieces.trailing_zeros() as u8;
        pieces &= pieces - 1;
        if (attacks.bishop_attacks(sq, occ) & ring) != 0 {
            attacking_types += 1;
            break;
        }
    }

    if attacking_types >= 2 {
        return true;
    }

    let mut pieces = board.pieces[enemy][Piece::Rook.index()];
    while pieces != 0 {
        let sq = pieces.trailing_zeros() as u8;
        pieces &= pieces - 1;
        if (attacks.rook_attacks(sq, occ) & ring) != 0 {
            attacking_types += 1;
            break;
        }
    }

    if attacking_types >= 2 {
        return true;
    }

    let mut pieces = board.pieces[enemy][Piece::Queen.index()];
    while pieces != 0 {
        let sq = pieces.trailing_zeros() as u8;
        pieces &= pieces - 1;
        if (attacks.queen_attacks(sq, occ) & ring) != 0 {
            attacking_types += 1;
            break;
        }
    }

    attacking_types >= 2
}

#[cfg(feature = "trace-search")]
#[derive(Default, Clone)]
struct TraceCounters {
    nodes: u64,
    rfp: u64,
    futility: u64,
    lmp: u64,
    nmp_cutoffs: u64,
    probcut: u64,
    lmr: u64,
    lmr_research: u64,
    qs_ignored_quiet_checks: u64,
    qs_non_pv_quiet_checks_available: u64,
    qs_non_pv_quiet_checks_searched: u64,
    qs_non_pv_quiet_checks_see_rejected: u64,
    tt_shallow_cutoffs: u64,
    tt_shallow_candidates: u64,
    tt_overwrite_deeper: u64,
}

#[cfg(feature = "trace-search")]
#[derive(Copy, Clone)]
enum TraceEvent {
    Rfp,
    Futility,
    Lmp,
    NmpCutoff,
    ProbCut,
    Lmr,
    LmrResearch,
    TtShallowCandidate,
    TtOverwriteDeeper,
}

#[cfg(feature = "trace-search")]
impl TraceCounters {
    fn bump(&mut self, event: TraceEvent) {
        match event {
            TraceEvent::Rfp => self.rfp += 1,
            TraceEvent::Futility => self.futility += 1,
            TraceEvent::Lmp => self.lmp += 1,
            TraceEvent::NmpCutoff => self.nmp_cutoffs += 1,
            TraceEvent::ProbCut => self.probcut += 1,
            TraceEvent::Lmr => self.lmr += 1,
            TraceEvent::LmrResearch => self.lmr_research += 1,
            TraceEvent::TtShallowCandidate => self.tt_shallow_candidates += 1,
            TraceEvent::TtOverwriteDeeper => self.tt_overwrite_deeper += 1,
        }
    }
}

#[cfg(feature = "trace-search")]
struct RootMoveTrace {
    mv: Move,
    counters: TraceCounters,
    pv_this_iteration: bool,
    searched_as_pv: bool,
    nodes_at_iteration_start: u64,
    last_iteration_nodes: u64,
    final_score: i32,
    final_depth: i32,
}

#[cfg(feature = "trace-search")]
impl RootMoveTrace {
    fn new(mv: Move) -> Self {
        Self {
            mv,
            counters: TraceCounters::default(),
            pv_this_iteration: false,
            searched_as_pv: false,
            nodes_at_iteration_start: 0,
            last_iteration_nodes: 0,
            final_score: 0,
            final_depth: 0,
        }
    }
}

#[cfg(feature = "trace-search")]
#[derive(Default)]
struct SearchTrace {
    roots: Vec<RootMoveTrace>,
    active_root: Option<usize>,
}

pub struct SearchContext {
    pub zobrist: Arc<Zobrist>,
    pub attacks: Arc<AttackTables>,
    pub pst: Arc<PstTables>,
    pub tt: Arc<TranspositionTable>,
    pub stop_flag: Arc<AtomicBool>,
    pub global_nodes: Arc<AtomicU64>,
    pub nnue: Option<Arc<PipeNnue>>,
}

#[derive(Copy, Clone, Default)]
struct PrevMoveInfo {
    valid: bool,
    piece: usize,
    to: usize,
}

/// Scratch state that must not leak out of a recursive search at the same ply.
/// Singular and null-move verification searches share their caller's stack row.
#[derive(Copy, Clone)]
struct SamePlyState {
    pv_len: usize,
    pv_line: [Move; MAX_PLY],
    eval: i32,
    previous_move: PrevMoveInfo,
    next_check_extensions: u8,
    excluded_move: Move,
}

pub struct SearchWorker {
    pub nodes: u64,
    pub seldepth: usize,
    pub stopped: bool,
    pub is_main: bool,
    pub pawn_cache: PawnCache,
    pub corr_hist: CorrectionHistory,
    // Por-ply accumulator stack: child positions update from their parent
    // by applying only the piece-square feature differences.
    nnue_accumulators: Box<[NnueAccumulator]>,
    // Null-move descendants are synthetic positions and must not adjudicate
    // repetition or the 50-move counter as if a legal move had been played.
    null_depth: usize,
    // Check extensions are deliberately bounded per root-to-leaf path.
    // Unbounded extension on every checked node can inflate search depth and
    // drive qsearch repeatedly into the hard ply ceiling.
    check_extensions: [u8; MAX_PLY + 4],

    killers: [[Move; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    countermoves: [[Move; 64]; 64],
    // Continuation History (1-ply): [prev_piece][prev_to][cur_piece][cur_to].
    cont_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    // Follow-up History (2-ply): same indexing, conditioned by the move two plies ago.
    cont2_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    // Capture History: [attacker][to][victim] (~4.6 KB)
    cap_hist: Box<[[[i16; 6]; 64]; 6]>,

    eval_stack: [i32; MAX_PLY + 4],
    move_stack: [PrevMoveInfo; MAX_PLY + 4],
    excluded_moves: [Move; MAX_PLY + 4],
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    lmr_table: [[i32; 64]; 64],
    limits: TimeLimits,
    // Node distribution for the best root move in the latest root pass.
    root_best_move_nodes: u64,
    root_total_move_nodes: u64,
    // Optional UCI root restriction. These moves are considered only at ply 0.
    root_moves: Option<Vec<Move>>,
    // Last fully completed iterative-deepening depth (not the interrupted depth).
    pub completed_depth: i32,
    #[cfg(feature = "trace-search")]
    trace: SearchTrace,
}

impl SearchWorker {
    pub fn new(is_main: bool) -> Self {
        let mut lmr_table = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = 0.77 + ((d as f64).ln() * (m as f64).ln()) / 2.36;
                lmr_table[d][m] = r.floor() as i32;
            }
        }
        Self {
            nodes: 0,
            seldepth: 0,
            stopped: false,
            is_main,
            pawn_cache: PawnCache::new(),
            corr_hist: CorrectionHistory::new(),
            nnue_accumulators: vec![NnueAccumulator::default(); MAX_PLY + 4].into_boxed_slice(),
            null_depth: 0,
            check_extensions: [0; MAX_PLY + 4],
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: [[[0i32; 64]; 64]; 2],
            countermoves: [[Move::NULL; 64]; 64],
            cont_hist: vec![[[[0i16; 64]; 6]; 64]; 6]
                .into_boxed_slice()
                .try_into()
                .expect("cont_hist alloc"),
            cont2_hist: vec![[[[0i16; 64]; 6]; 64]; 6]
                .into_boxed_slice()
                .try_into()
                .expect("cont2_hist alloc"),
            cap_hist: Box::new([[[0i16; 6]; 64]; 6]),
            eval_stack: [0; MAX_PLY + 4],
            move_stack: [PrevMoveInfo::default(); MAX_PLY + 4],
            excluded_moves: [Move::NULL; MAX_PLY + 4],
            pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            lmr_table,
            limits: TimeLimits::infinite(),
            root_best_move_nodes: 0,
            root_total_move_nodes: 0,
            root_moves: None,
            completed_depth: 0,
            #[cfg(feature = "trace-search")]
            trace: SearchTrace::default(),
        }
    }

    /// Restrict root search to this legal move set. `None` preserves normal UCI search.
    pub fn set_root_moves(&mut self, root_moves: Option<Vec<Move>>) {
        self.root_moves = root_moves;
    }

    /// Second move in the main PV, suitable for the optional UCI `ponder` token.
    pub fn ponder_move(&self) -> Option<Move> {
        (self.pv_len[0] > 1 && !self.pv_table[0][1].is_null()).then_some(self.pv_table[0][1])
    }

    #[inline(always)]
    fn root_best_move_node_share_permille(&self) -> u16 {
        if self.root_total_move_nodes == 0 {
            return 0;
        }
        ((self.root_best_move_nodes.saturating_mul(1000) / self.root_total_move_nodes).min(1000))
            as u16
    }

    #[cfg(feature = "trace-search")]
    #[inline(always)]
    fn trace_event(&mut self, event: TraceEvent) {
        if let Some(index) = self.trace.active_root {
            self.trace.roots[index].counters.bump(event);
        }
    }

    #[cfg(feature = "trace-search")]
    #[inline(always)]
    fn trace_node(&mut self, ply: usize, is_pv: bool) {
        if let Some(index) = self.trace.active_root {
            self.trace.roots[index].counters.nodes += 1;
            if ply == 1 && is_pv {
                self.trace.roots[index].pv_this_iteration = true;
            }
        }
    }

    #[cfg(feature = "trace-search")]
    fn trace_begin_root_move(&mut self, mv: Move) {
        let index = match self.trace.roots.iter().position(|entry| entry.mv == mv) {
            Some(index) => index,
            None => {
                self.trace.roots.push(RootMoveTrace::new(mv));
                self.trace.roots.len() - 1
            }
        };
        let root = &mut self.trace.roots[index];
        root.pv_this_iteration = false;
        root.nodes_at_iteration_start = root.counters.nodes;
        self.trace.active_root = Some(index);
    }

    #[cfg(feature = "trace-search")]
    fn trace_finish_root_move(&mut self, score: i32, depth: i32) {
        if let Some(index) = self.trace.active_root.take() {
            let root = &mut self.trace.roots[index];
            root.final_score = score;
            root.final_depth = depth;
            root.last_iteration_nodes = root
                .counters
                .nodes
                .saturating_sub(root.nodes_at_iteration_start);
            root.searched_as_pv |= root.pv_this_iteration;
        }
    }

    #[cfg(feature = "trace-search")]
    fn trace_abandon_root_move(&mut self) {
        self.trace.active_root = None;
    }

    #[cfg(feature = "trace-search")]
    pub fn trace_report_lines(&self) -> Vec<String> {
        self.trace.roots.iter().map(|root| {
            let c = &root.counters;
            format!(
                "info string trace rootmove={} score={} depth={} subtree_nodes_total={} subtree_nodes_last_pass={} searched_as_pv={} searched_as_pv_last_pass={} rfp={} futility={} lmp={} nmp_cutoffs={} probcut={} lmr={} lmr_research={} qs_ignored_quiet_checks={} qs_non_pv_quiet_checks_available={} qs_non_pv_quiet_checks_searched={} qs_non_pv_quiet_checks_see_rejected={} tt_shallow_cutoffs={} tt_shallow_candidates={} tt_overwrite_deeper={}",
                root.mv.to_uci(), root.final_score, root.final_depth, c.nodes,
                root.last_iteration_nodes, root.searched_as_pv, root.pv_this_iteration,
                c.rfp, c.futility, c.lmp, c.nmp_cutoffs, c.probcut, c.lmr,
                c.lmr_research, c.qs_ignored_quiet_checks,
                c.qs_non_pv_quiet_checks_available,
                c.qs_non_pv_quiet_checks_searched,
                c.qs_non_pv_quiet_checks_see_rejected, c.tt_shallow_cutoffs,
                c.tt_shallow_candidates, c.tt_overwrite_deeper,
            )
        }).collect()
    }

    #[inline(always)]
    fn decay_history(&mut self) {
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] /= 2;
                }
            }
        }
    }

    #[inline(always)]
    fn update_main_history(&mut self, color: usize, mv: Move, bonus: i32) {
        let b = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let entry = &mut self.history[color][mv.from() as usize][mv.to() as usize];
        *entry += b - (*entry * b.abs()) / MAX_HISTORY;
    }

    #[inline(always)]
    fn update_cont_history(&mut self, ply: usize, cur_piece: usize, cur_to: usize, bonus: i32) {
        if ply == 0 {
            return;
        }
        let prev = self.move_stack[ply - 1];
        if !prev.valid {
            return;
        }
        let b = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let entry = &mut self.cont_hist[prev.piece][prev.to][cur_piece][cur_to];
        let cur = *entry as i32;
        *entry = (cur + b - (cur * b.abs()) / MAX_HISTORY).clamp(-16_000, 16_000) as i16;
    }

    #[inline(always)]
    fn get_cont_history(&self, ply: usize, cur_piece: usize, cur_to: usize) -> i32 {
        if ply == 0 {
            return 0;
        }
        let prev = self.move_stack[ply - 1];
        if !prev.valid {
            return 0;
        }
        self.cont_hist[prev.piece][prev.to][cur_piece][cur_to] as i32
    }

    #[inline(always)]
    fn update_followup_history(&mut self, ply: usize, cur_piece: usize, cur_to: usize, bonus: i32) {
        if ply < 2 {
            return;
        }
        let prev = self.move_stack[ply - 2];
        if !prev.valid {
            return;
        }
        let b = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let entry = &mut self.cont2_hist[prev.piece][prev.to][cur_piece][cur_to];
        let cur = *entry as i32;
        *entry = (cur + b - (cur * b.abs()) / MAX_HISTORY).clamp(-16_000, 16_000) as i16;
    }

    #[inline(always)]
    fn get_followup_history(&self, ply: usize, cur_piece: usize, cur_to: usize) -> i32 {
        if ply < 2 {
            return 0;
        }
        let prev = self.move_stack[ply - 2];
        if !prev.valid {
            return 0;
        }
        self.cont2_hist[prev.piece][prev.to][cur_piece][cur_to] as i32
    }

    /// Store a transposition entry only for positions reached by legal moves.
    /// Null-move descendants are synthetic; their bounds must never pollute the
    /// shared table used by the real search tree.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn store_tt(
        &mut self,
        ctx: &SearchContext,
        hash: u64,
        best_move: Move,
        score: i32,
        static_eval: i32,
        depth: i32,
        flag: u8,
        ply: usize,
    ) {
        if self.null_depth > 0 {
            return;
        }

        #[cfg(feature = "trace-search")]
        if ctx
            .tt
            .store(hash, best_move, score, static_eval, depth, flag, ply)
        {
            self.trace_event(TraceEvent::TtOverwriteDeeper);
        }

        #[cfg(not(feature = "trace-search"))]
        ctx.tt
            .store(hash, best_move, score, static_eval, depth, flag, ply);
    }

    #[inline]
    fn same_ply_state(&self, ply: usize) -> SamePlyState {
        SamePlyState {
            pv_len: self.pv_len[ply],
            pv_line: self.pv_table[ply],
            eval: self.eval_stack[ply],
            previous_move: self.move_stack[ply],
            next_check_extensions: self.check_extensions[ply + 1],
            excluded_move: self.excluded_moves[ply],
        }
    }

    #[inline]
    fn restore_same_ply_state(&mut self, ply: usize, saved: SamePlyState) {
        self.pv_len[ply] = saved.pv_len;
        self.pv_table[ply] = saved.pv_line;
        self.eval_stack[ply] = saved.eval;
        self.move_stack[ply] = saved.previous_move;
        self.check_extensions[ply + 1] = saved.next_check_extensions;
        self.excluded_moves[ply] = saved.excluded_move;
    }

    /// Run a verification search at the caller's ply without leaking its
    /// scratch-stack mutations into the parent search.
    #[allow(clippy::too_many_arguments)]
    fn negamax_same_ply_preserving_state(
        &mut self,
        board: &mut Board,
        depth: i32,
        ply: usize,
        alpha: i32,
        beta: i32,
        allow_null: bool,
        prev_move: Move,
        excluded_move: Option<Move>,
        ctx: &SearchContext,
    ) -> i32 {
        let saved = self.same_ply_state(ply);
        if let Some(mv) = excluded_move {
            self.excluded_moves[ply] = mv;
        }
        let score = self.negamax(board, depth, ply, alpha, beta, allow_null, prev_move, ctx);
        self.restore_same_ply_state(ply, saved);
        score
    }

    #[inline(always)]
    fn update_cap_history(&mut self, att: usize, to: usize, vic: usize, bonus: i32) {
        let b = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let entry = &mut self.cap_hist[att][to][vic];
        let cur = *entry as i32;
        *entry = (cur + b - (cur * b.abs()) / MAX_HISTORY).clamp(-16_000, 16_000) as i16;
    }

    #[inline(always)]
    fn is_advanced_pawn_push(board: &Board, mv: Move) -> bool {
        if let Some((color, Piece::Pawn)) = board.mailbox[mv.from() as usize] {
            let to_rank = mv.to() >> 3;
            return (color == Color::White && to_rank >= 5)
                || (color == Color::Black && to_rank <= 2);
        }
        false
    }

    #[inline(always)]
    fn record_seldepth(&mut self, ply: usize, is_pv: bool) {
        if is_pv && ply > self.seldepth {
            self.seldepth = ply;
        }
    }

    #[inline(always)]
    fn reset_iteration_state(&mut self) {
        self.seldepth = 0;
        self.pv_len[0] = 0;
        self.check_extensions[0] = 0;
    }

    #[inline(always)]
    fn check_extension_for_node(&self, ply: usize, in_check: bool) -> bool {
        in_check
            && ply < self.check_extensions.len()
            && self.check_extensions[ply] < MAX_CHECK_EXTENSIONS_PER_LINE
    }

    #[inline(always)]
    fn prepare_child_check_extensions(
        &mut self,
        ply: usize,
        current_in_check: bool,
        extended_current_check: bool,
    ) {
        let current = self
            .check_extensions
            .get(ply)
            .copied()
            .unwrap_or(MAX_CHECK_EXTENSIONS_PER_LINE);
        if let Some(next) = self.check_extensions.get_mut(ply + 1) {
            // Bound a continuous checking sequence, not every check across an
            // entire game-tree path. A quiet position resets the extension
            // allowance so a later, unrelated tactical sequence still gets it.
            *next = if current_in_check {
                current
                    .saturating_add(u8::from(extended_current_check))
                    .min(MAX_CHECK_EXTENSIONS_PER_LINE)
            } else {
                0
            };
        }
    }

    #[inline(always)]
    fn qsearch_see_threshold(is_pv: bool) -> i32 {
        if is_pv {
            PV_QSEARCH_SEE_THRESHOLD
        } else {
            NON_PV_QSEARCH_SEE_THRESHOLD
        }
    }

    #[inline(always)]
    fn qsearch_quiet_check_budget(is_pv: bool) -> u8 {
        if is_pv {
            PV_QSEARCH_QUIET_CHECK_PLIES
        } else {
            // Non-PV gets exactly one qsearch ply in which a quiet check may
            // be considered. Its child receives a zero budget.
            1
        }
    }

    #[inline(always)]
    fn qsearch_should_consider_quiet_check(
        is_pv: bool,
        quiet_check_plies_remaining: u8,
        non_pv_quiet_check_attempted: bool,
    ) -> bool {
        quiet_check_plies_remaining > 0 && (is_pv || !non_pv_quiet_check_attempted)
    }

    #[inline(always)]
    fn is_search_draw_candidate(&self, board: &Board) -> bool {
        self.null_depth == 0 && (board.halfmove >= 100 || board.is_repetition())
    }

    #[inline(always)]
    fn check_stop(&mut self, ctx: &SearchContext) {
        if ctx.stop_flag.load(Ordering::Relaxed) {
            self.stopped = true;
            return;
        }
        if self.is_main
            && self
                .limits
                .should_stop_hard(ctx.global_nodes.load(Ordering::Relaxed))
        {
            self.stopped = true;
            ctx.stop_flag.store(true, Ordering::Relaxed);
        }
    }

    /// Register one node in the shared counter. With `go nodes`, a CAS reservation
    /// prevents workers from independently consuming the same local allowance.
    #[inline(always)]
    fn enter_node(&mut self, ctx: &SearchContext) -> bool {
        if ctx.stop_flag.load(Ordering::Relaxed) {
            self.stopped = true;
            return false;
        }

        if let Some(limit) = self.limits.max_nodes {
            loop {
                let current = ctx.global_nodes.load(Ordering::Relaxed);
                if current >= limit {
                    ctx.stop_flag.store(true, Ordering::Relaxed);
                    self.stopped = true;
                    return false;
                }
                if ctx
                    .global_nodes
                    .compare_exchange_weak(
                        current,
                        current + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    break;
                }
            }
        } else {
            ctx.global_nodes.fetch_add(1, Ordering::Relaxed);
        }

        self.nodes += 1;
        // Poll clock limits every 64 local nodes. Node limits themselves are
        // reserved atomically above, so this interval only bounds time overshoot.
        if (self.nodes & 63) == 0 {
            self.check_stop(ctx);
        }
        !self.stopped
    }

    #[inline]
    fn prepare_nnue_accumulator(&mut self, board: &Board, ply: usize, ctx: &SearchContext) {
        let Some(net) = ctx.nnue.as_deref() else {
            return;
        };
        if ply >= self.nnue_accumulators.len() {
            return;
        }
        let stack = &mut self.nnue_accumulators[..];
        if ply == 0 {
            net.refresh_accumulator(board, &mut stack[0], None);
        } else {
            let (before, current_and_after) = stack.split_at_mut(ply);
            net.refresh_accumulator(board, &mut current_and_after[0], Some(&before[ply - 1]));
        }
    }

    #[inline]
    fn evaluate_position(&mut self, board: &Board, ply: usize, ctx: &SearchContext) -> i32 {
        if let Some(net) = ctx.nnue.as_deref() {
            if let Some(accumulator) = self.nnue_accumulators.get(ply) {
                return net.evaluate_with_accumulator(board, accumulator);
            }
            return net.evaluate(board);
        }
        evaluate(board, &ctx.attacks, &mut self.pawn_cache, None)
    }

    pub fn iterative_deepening(
        &mut self,
        board: &mut Board,
        limits: TimeLimits,
        ctx: &SearchContext,
        thread_id: usize,
    ) -> Move {
        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.completed_depth = 0;
        #[cfg(feature = "trace-search")]
        {
            self.trace = SearchTrace::default();
        }
        self.limits = limits.clone();
        self.decay_history();

        let mut best_move = Move::NULL;
        // Preserve the last fully completed root PV. An interrupted iteration
        // may have partially overwritten pv_table while exploring its first move.
        let mut completed_root_pv = [Move::NULL; MAX_PLY];
        let mut completed_root_pv_len = 0usize;
        let mut prev_best = Move::NULL;
        let mut last_score = 0i32;
        let mut has_last_score = false;
        let mut stability = 0u32;
        let max_depth = limits.max_depth.clamp(1, (MAX_PLY - 4) as i32);

        let start_depth = if thread_id == 0 {
            1
        } else {
            1 + (thread_id as i32 % 2)
        };

        let mut depth = start_depth;
        loop {
            // Poll before starting another iteration so an exhausted clock does
            // not receive an extra full-depth search merely because the previous
            // iteration ended between periodic node checks.
            self.check_stop(ctx);
            if self.stopped || ctx.stop_flag.load(Ordering::Relaxed) {
                break;
            }
            if depth > max_depth {
                if self.limits.infinite {
                    // UCI `go infinite` must keep the search alive until `stop`.
                    // MAX_PLY is an internal safety ceiling, not a protocol stop.
                    // Re-searching the ceiling preserves a live search without
                    // indexing beyond the worker's ply arrays.
                    depth = max_depth;
                } else {
                    break;
                }
            }
            // seldepth is an iteration-local statistic, not a lifetime maximum.
            self.reset_iteration_state();

            let mut alpha = -INF;
            let mut beta = INF;
            let mut delta = INITIAL_ASPIRATION_DELTA_CP;
            let mut aspiration_failures = 0u8;

            if depth >= 4 && last_score.abs() < MATE_BOUND {
                alpha = (last_score - delta).max(-INF);
                beta = (last_score + delta).min(INF);
            }

            let mut score;
            loop {
                score = self.negamax(board, depth, 0, alpha, beta, true, Move::NULL, ctx);
                if self.stopped {
                    break;
                }
                if score <= alpha && alpha > -INF {
                    beta = (alpha + beta) / 2;
                    alpha = (alpha - delta).max(-INF);
                    delta = (delta + delta / 2).min(INF);
                    aspiration_failures = aspiration_failures.saturating_add(1);
                    if aspiration_failures >= MAX_ASPIRATION_FAILURES {
                        alpha = -INF;
                        beta = INF;
                    }
                    continue;
                }
                if score >= beta && beta < INF {
                    beta = (beta + delta).min(INF);
                    delta = (delta + delta / 2).min(INF);
                    aspiration_failures = aspiration_failures.saturating_add(1);
                    if aspiration_failures >= MAX_ASPIRATION_FAILURES {
                        alpha = -INF;
                        beta = INF;
                    }
                    continue;
                }
                break;
            }

            // A depth-1 search is not special: never publish a partial
            // result or its PV when any node in the iteration was interrupted.
            if self.stopped {
                break;
            }
            self.completed_depth = depth;
            completed_root_pv_len = self.pv_len[0].min(MAX_PLY);
            completed_root_pv.fill(Move::NULL);
            completed_root_pv[..completed_root_pv_len]
                .copy_from_slice(&self.pv_table[0][..completed_root_pv_len]);

            // Compare with the immediately preceding completed depth. Only a
            // deterioration extends the soft budget; a tactical improvement is
            // not evidence that the position needs more time.
            let score_drop = if has_last_score {
                root_score_drop(last_score, score)
            } else {
                0
            };
            if self.pv_len[0] > 0 {
                best_move = self.pv_table[0][0];
            }
            if best_move == prev_best && !best_move.is_null() {
                stability += 1;
            } else {
                prev_best = best_move;
                stability = 0;
            }
            last_score = score;
            has_last_score = true;

            if self.is_main {
                let total_nodes = ctx.global_nodes.load(Ordering::Relaxed);
                let elapsed = self.limits.elapsed_ms();
                let nps = if elapsed > 0 {
                    (total_nodes as u128 * 1000) / elapsed
                } else {
                    total_nodes as u128 * 1000
                };

                let score_str = if score > MATE_BOUND {
                    let plies = MATE_SCORE - score;
                    format!("mate {}", (plies + 1) / 2)
                } else if score < -MATE_BOUND {
                    let plies = MATE_SCORE + score;
                    format!("mate -{}", (plies + 1) / 2)
                } else {
                    format!("cp {score}")
                };

                let mut pv_str = String::new();
                for i in 0..self.pv_len[0] {
                    if i > 0 {
                        pv_str.push(' ');
                    }
                    pv_str.push_str(&self.pv_table[0][i].to_uci());
                }

                println!(
                    "info depth {depth} seldepth {} score {score_str} nodes {total_nodes} nps {nps} hashfull {} time {elapsed} pv {pv_str}",
                    self.seldepth,
                    ctx.tt.hashfull()
                );
                let _ = io::stdout().flush();

                let best_move_node_share = self.root_best_move_node_share_permille();
                if self.limits.should_stop_soft(
                    ctx.global_nodes.load(Ordering::Relaxed),
                    stability,
                    score_drop,
                    best_move_node_share,
                ) {
                    ctx.stop_flag.store(true, Ordering::Relaxed);
                    break;
                }
                if should_stop_after_mate_found(
                    score,
                    depth,
                    self.limits.infinite || self.limits.is_pondering(),
                    self.limits.exact_search_limit,
                ) {
                    ctx.stop_flag.store(true, Ordering::Relaxed);
                    break;
                }
            }
            if self.stopped || ctx.stop_flag.load(Ordering::Relaxed) {
                break;
            }
            depth += 1;
        }

        // Restore the last complete PV after an aborted iteration. It is also
        // the source for the UCI ponder move and must not leak partial branches.
        self.pv_table[0].fill(Move::NULL);
        self.pv_table[0][..completed_root_pv_len]
            .copy_from_slice(&completed_root_pv[..completed_root_pv_len]);
        self.pv_len[0] = completed_root_pv_len;

        // If no iteration completed, use a legal TT root move before generating
        // a deterministic legal fallback. The root restriction also applies to
        // this TT candidate.
        if best_move.is_null() {
            if let Some(entry) = ctx.tt.probe(board.hash) {
                if is_legal_root_move(
                    board,
                    entry.best_move,
                    self.root_moves.as_deref(),
                    ctx,
                ) {
                    best_move = entry.best_move;
                }
            }
        }

        // Release-build safety net: do not return a stale, illegal, or disallowed
        // move even if a future search change violates an internal invariant.
        if !is_legal_root_move(board, best_move, self.root_moves.as_deref(), ctx) {
            best_move = Move::NULL;
        }
        if best_move.is_null() {
            let mut list = MoveList::new();
            generate_pseudo_legal(board, &ctx.attacks, &mut list);
            for &mv in list.as_slice() {
                if self
                    .root_moves
                    .as_ref()
                    .map_or(false, |allowed| !allowed.contains(&mv))
                {
                    continue;
                }
                if let Some(undo) = board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
                    board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                    best_move = mv;
                    break;
                }
            }
        }

        // Empty root restrictions and terminal positions legitimately return
        // NULL; every non-null move is revalidated immediately before return.
        if !best_move.is_null()
            && !is_legal_root_move(board, best_move, self.root_moves.as_deref(), ctx)
        {
            Move::NULL
        } else {
            best_move
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn score_moves(
        &self,
        board: &Board,
        list: &MoveList,
        scores: &mut [i32; MAX_MOVES],
        tt_move: Move,
        ply: usize,
        prev_move: Move,
        attacks: &AttackTables,
    ) {
        let side = board.side.index();
        let counter = if !prev_move.is_null() {
            self.countermoves[prev_move.from() as usize][prev_move.to() as usize]
        } else {
            Move::NULL
        };

        for i in 0..list.len {
            let mv = list.moves[i];
            if mv == tt_move {
                scores[i] = 10_000_000;
            } else if mv.is_capture() {
                let attacker = board.mailbox[mv.from() as usize]
                    .map(|x| x.1.index())
                    .unwrap_or(0);
                let victim = if mv.is_ep() {
                    Piece::Pawn.index()
                } else {
                    board.mailbox[mv.to() as usize]
                        .map(|x| x.1.index())
                        .unwrap_or(0)
                };
                let ch = self.cap_hist[attacker][mv.to() as usize][victim] as i32;
                let mvv = MVV_LVA[victim][attacker] * 100 + ch;
                if see_ge(board, mv, 0, attacks) {
                    scores[i] = 1_500_000 + mvv + if mv.is_promo() { 80_000 } else { 0 };
                } else if move_lands_in_enemy_king_zone(board, mv, attacks) {
                    // Do not bury a material-losing capture that enters the enemy
                    // king ring: its compensation may be a mating net several plies
                    // later and SEE only models exchanges on the destination square.
                    scores[i] = KING_ZONE_CAPTURE_ORDER_BASE + mvv;
                } else {
                    scores[i] = -100_000 + mvv;
                }
            } else if mv.is_promo() {
                scores[i] = match mv.promo_piece() {
                    Some(Piece::Queen) => 1_200_000,
                    Some(Piece::Rook) => 980_000,
                    Some(Piece::Bishop) => 940_000,
                    Some(Piece::Knight) => 920_000,
                    _ => 0,
                };
            } else if ply < MAX_PLY && mv == self.killers[ply][0] {
                scores[i] = 900_000;
            } else if ply < MAX_PLY && mv == self.killers[ply][1] {
                scores[i] = 800_000;
            } else if mv == counter {
                scores[i] = 700_000;
            } else {
                let piece_idx = board.mailbox[mv.from() as usize]
                    .map(|x| x.1.index())
                    .unwrap_or(0);
                let mh = self.history[side][mv.from() as usize][mv.to() as usize];
                let ch = self.get_cont_history(ply, piece_idx, mv.to() as usize);
                let fh = self.get_followup_history(ply, piece_idx, mv.to() as usize);
                scores[i] = mh + ch + fh / 2;
            }
        }
    }

    #[inline(always)]
    fn pick_next_move(list: &mut MoveList, scores: &mut [i32; MAX_MOVES], idx: usize) -> Move {
        let mut best_i = idx;
        let mut best_s = scores[idx];
        for j in (idx + 1)..list.len {
            if scores[j] > best_s {
                best_s = scores[j];
                best_i = j;
            }
        }
        if best_i != idx {
            list.moves.swap(idx, best_i);
            scores.swap(idx, best_i);
        }
        list.moves[idx]
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        board: &mut Board,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        allow_null: bool,
        prev_move: Move,
        ctx: &SearchContext,
    ) -> i32 {
        let is_root = ply == 0;
        if is_root {
            self.root_best_move_nodes = 0;
            self.root_total_move_nodes = 0;
        }
        #[cfg(feature = "trace-search")]
        let root_iteration_depth = depth;
        let is_pv = beta - alpha > 1;
        if ply < MAX_PLY {
            self.pv_len[ply] = 0;
        }
        self.record_seldepth(ply, is_pv);

        if !self.enter_node(ctx) {
            return 0;
        }
        #[cfg(feature = "trace-search")]
        self.trace_node(ply, is_pv);
        self.prepare_nnue_accumulator(board, ply, ctx);

        let excluded = self.excluded_moves[ply];
        let in_singular = !excluded.is_null();

        let in_check = board.in_check(board.side, &ctx.attacks);
        if !is_root && !in_singular {
            if self.is_search_draw_candidate(board) {
                // Checkmate ends the game immediately; it takes precedence over
                // a claimable 50-move/repetition draw at the resulting position.
                if in_check && !has_legal_move(board, ctx) {
                    return -MATE_SCORE + ply as i32;
                }
                return DRAW_SCORE;
            }
            if board.is_insufficient_material() {
                return DRAW_SCORE;
            }
        }

        // Extend only a bounded number of checked nodes on one line. The old
        // unconditional extension at every check could consume the entire
        // ply stack in forcing sequences. Quiescence still searches all legal
        // evasions when the nominal depth reaches zero.
        let extend_current_check = !in_singular && self.check_extension_for_node(ply, in_check);
        if extend_current_check {
            depth += 1;
        }

        if depth <= 0 || ply >= MAX_PLY - 1 {
            return self.qsearch(
                board,
                alpha,
                beta,
                ply,
                Self::qsearch_quiet_check_budget(is_pv),
                ctx,
            );
        }

        if !is_root {
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            let beta_m = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta_m {
                return alpha;
            }
        }

        let orig_alpha = alpha;

        // Probe TT (ignora quando está excluindo lance em Singular Extension)
        let mut tt_move = Move::NULL;
        let mut tt_static_eval = INF;
        let mut tt_score_val = -INF;
        let mut tt_flag = 0u8;
        let mut tt_depth = 0i32;

        if !in_singular {
            if let Some(entry) = ctx.tt.probe(board.hash) {
                tt_move = entry.best_move;
                tt_static_eval = entry.static_eval;
                tt_score_val = TranspositionTable::score_from_tt(entry.score, ply);
                tt_flag = entry.flag;
                tt_depth = entry.depth;
                #[cfg(feature = "trace-search")]
                if !is_root && !is_pv && tt_depth < depth {
                    let would_cutoff = match entry.flag {
                        FLAG_EXACT => true,
                        FLAG_LOWER => tt_score_val >= beta,
                        FLAG_UPPER => tt_score_val <= alpha,
                        _ => false,
                    };
                    if would_cutoff {
                        self.trace_event(TraceEvent::TtShallowCandidate);
                    }
                }
                if !is_root && !is_pv && tt_depth >= depth {
                    match entry.flag {
                        FLAG_EXACT => return tt_score_val,
                        FLAG_LOWER if tt_score_val >= beta => return tt_score_val,
                        FLAG_UPPER if tt_score_val <= alpha => return tt_score_val,
                        _ => {}
                    }
                }
            }
        }

        // Avaliação estática + **Pawn Correction History**
        let raw_eval = if in_check {
            -INF
        } else if tt_static_eval != INF {
            tt_static_eval
        } else {
            self.evaluate_position(board, ply, ctx)
        };

        // Keep static evaluation distinct from a searched TT score. A TT bound
        // is a result of a previous tree search, not a static estimate; feeding
        // it back into RFP/razoring/null-move pruning can make evaluations
        // oscillate or prune a move using a score that included deeper tactics.
        let static_eval = if in_check {
            -INF
        } else {
            self.corr_hist
                .correct(board.side, board.pawn_hash, raw_eval)
        };

        self.eval_stack[ply] = if in_check { -INF } else { static_eval };
        let improving = is_improving_position(
            self.eval_stack[ply],
            if ply >= 2 {
                self.eval_stack[ply - 2]
            } else {
                -INF
            },
            ply,
            in_check,
        );

        // In a multi-type attack on our king ring, do not apply the quiet
        // pruning rules below. The detector is intentionally cheap and counts
        // pinned enemy N/B/R/Q pieces as attackers.
        let king_ring_attack_veto =
            !in_check && king_ring_under_multi_type_attack(board, &ctx.attacks);

        // The TT depth describes the work requested at this node. Preserve it
        // before IIR lowers only the internal search depth. A check extension,
        // if present, has already been applied and remains part of this depth.
        let tt_store_depth = depth;

        // Internal Iterative Reductions (IIR)
        if depth >= 4 && tt_move.is_null() && !in_check && !in_singular {
            depth -= 1;
        }

        // Reverse Futility Pruning (RFP)
        if !is_pv
            && !in_check
            && !king_ring_attack_veto
            && !in_singular
            && depth <= 8
            && beta.abs() < MATE_BOUND
        {
            let margin = 78 * depth - if improving { 55 } else { 0 };
            if static_eval - margin >= beta {
                #[cfg(feature = "trace-search")]
                self.trace_event(TraceEvent::Rfp);
                return (static_eval + beta) / 2;
            }
        }

        // Razoring
        if !is_pv && !in_check && !in_singular && depth <= 2 && alpha.abs() < MATE_BOUND {
            if static_eval + 290 * depth < alpha {
                let q = self.qsearch(board, alpha, beta, ply, 0, ctx);
                if q < alpha {
                    return q;
                }
            }
        }

        // Null Move Pruning (NMP) com verificação a partir de depth 10 (evita perder vantagem em finais!)
        if allow_null
            && !is_pv
            && !in_check
            && !in_singular
            && depth >= 3
            && static_eval >= beta
            && has_null_move_material(board)
        {
            let eval_excess = ((static_eval - beta).max(0) / 215).min(7);
            let r = (5 + depth / 3 + eval_excess).min(depth - 1);
            self.move_stack[ply] = PrevMoveInfo::default();
            self.prepare_child_check_extensions(ply, in_check, extend_current_check);
            let undo = board.make_null_move(&ctx.zobrist);
            self.null_depth += 1;
            let mut score = -self.negamax(
                board,
                depth - 1 - r,
                ply + 1,
                -beta,
                -beta + 1,
                false,
                Move::NULL,
                ctx,
            );
            self.null_depth -= 1;
            board.unmake_null_move(undo);

            if self.stopped {
                return 0;
            }
            if score >= beta && score < MATE_BOUND {
                if depth >= 10 {
                    score = self.negamax_same_ply_preserving_state(
                        board,
                        depth - r,
                        ply,
                        beta - 1,
                        beta,
                        false,
                        Move::NULL,
                        None,
                        ctx,
                    );
                    if score >= beta {
                        #[cfg(feature = "trace-search")]
                        self.trace_event(TraceEvent::NmpCutoff);
                        return beta;
                    }
                } else {
                    #[cfg(feature = "trace-search")]
                    self.trace_event(TraceEvent::NmpCutoff);
                    return beta;
                }
            }
        }

        // ProbCut mais seguro (depth >= 6, margem 220)
        if !is_pv && !in_check && !in_singular && depth >= 6 && beta.abs() < MATE_BOUND {
            let pc_margin = if improving { 140 } else { 175 };
            let pc_beta = beta + pc_margin;
            let mut noisy = MoveList::new();
            generate_noisy(board, &ctx.attacks, &mut noisy);
            let mut n_scores = [0i32; MAX_MOVES];
            for i in 0..noisy.len {
                let mv = noisy.moves[i];
                let att = board.mailbox[mv.from() as usize]
                    .map(|x| x.1.index())
                    .unwrap_or(0);
                let vic = if mv.is_ep() {
                    Piece::Pawn.index()
                } else {
                    board.mailbox[mv.to() as usize]
                        .map(|x| x.1.index())
                        .unwrap_or(0)
                };
                n_scores[i] = MVV_LVA[vic][att];
            }
            for i in 0..noisy.len {
                let mv = Self::pick_next_move(&mut noisy, &mut n_scores, i);
                if !see_ge(board, mv, pc_beta - static_eval, &ctx.attacks) {
                    continue;
                }
                let moving_p = board.mailbox[mv.from() as usize]
                    .map(|x| x.1.index())
                    .unwrap_or(0);
                self.move_stack[ply] = PrevMoveInfo {
                    valid: true,
                    piece: moving_p,
                    to: mv.to() as usize,
                };
                let undo = match board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
                    Some(u) => u,
                    None => continue,
                };
                self.prepare_child_check_extensions(ply, in_check, extend_current_check);
                let mut s = -self.qsearch(board, -pc_beta, -pc_beta + 1, ply + 1, 0, ctx);
                if s >= pc_beta {
                    s = -self.negamax(
                        board,
                        depth - 4,
                        ply + 1,
                        -pc_beta,
                        -pc_beta + 1,
                        true,
                        mv,
                        ctx,
                    );
                }
                board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                if self.stopped {
                    return 0;
                }
                if s >= pc_beta {
                    #[cfg(feature = "trace-search")]
                    self.trace_event(TraceEvent::ProbCut);
                    return s;
                }
            }
        }

        let mut list = MoveList::new();
        generate_pseudo_legal(board, &ctx.attacks, &mut list);
        // UCI `searchmoves` applies only at the root. Child positions retain their
        // complete legal move lists, so the engine can calculate real replies.
        if is_root {
            if let Some(allowed) = self.root_moves.as_ref() {
                let mut restricted = MoveList::new();
                for &candidate in list.as_slice() {
                    if allowed.contains(&candidate) {
                        restricted.push(candidate);
                    }
                }
                list = restricted;
            }
        }
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(
            board,
            &list,
            &mut scores,
            tt_move,
            ply,
            prev_move,
            &ctx.attacks,
        );

        let us_side = board.side;
        let us_idx = us_side.index();
        let mut legal_moves = 0usize;
        let mut quiets_tried = [(Move::NULL, 0usize); 32];
        let mut quiets_count = 0usize;
        let mut caps_tried = [(0usize, 0usize, 0usize); 16]; // (att, to, vic)
        let mut caps_count = 0usize;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;

        for i in 0..list.len {
            let mv = Self::pick_next_move(&mut list, &mut scores, i);
            if mv == excluded {
                continue;
            }
            let adv_pawn = Self::is_advanced_pawn_push(board, mv);
            let moving_p = board.mailbox[mv.from() as usize]
                .map(|x| x.1.index())
                .unwrap_or(0);
            let cap_vic = if mv.is_ep() {
                Piece::Pawn.index()
            } else {
                board.mailbox[mv.to() as usize]
                    .map(|x| x.1.index())
                    .unwrap_or(0)
            };
            // The king ring is defined from the position before this move.
            // Keep quiet destinations in that zone from receiving a full LMR.
            let quiet_destination_in_enemy_king_zone =
                !mv.is_noisy() && move_lands_in_enemy_king_zone(board, mv, &ctx.attacks);

            let undo = match board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
                Some(u) => u,
                None => continue,
            };
            legal_moves += 1;

            let gives_check = board.in_check(board.side, &ctx.attacks);
            let is_quiet = !mv.is_noisy() && !gives_check && !adv_pawn;
            let quiet_move_is_lmr_candidate = depth >= 3 && legal_moves >= 3 && !in_check;
            let quiet_move_is_forward_pruning_candidate =
                !is_root && legal_moves > 1 && best_score > -MATE_BOUND && !in_check && depth <= 4;
            let quiet_move_attacks_enemy_king_zone = is_quiet
                && (quiet_move_is_lmr_candidate || quiet_move_is_forward_pruning_candidate)
                && quiet_move_attacks_enemy_king_zone_after_move(board, mv, moving_p, &ctx.attacks);

            // A quiet move that directly attacks a square in the enemy king
            // ring is tactical pressure, not an ordinary quiet for forward pruning.
            // Podas seguras: NUNCA poda avanço de peão para 6ª/7ª fileira!
            if !is_root && legal_moves > 1 && best_score > -MATE_BOUND {
                if !is_pv
                    && !in_check
                    && !king_ring_attack_veto
                    && is_quiet
                    && !quiet_move_attacks_enemy_king_zone
                    && depth <= 4
                {
                    let lmp_limit = (3 + depth * depth) / if improving { 1 } else { 2 };
                    if legal_moves as i32 > lmp_limit {
                        #[cfg(feature = "trace-search")]
                        self.trace_event(TraceEvent::Lmp);
                        board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                        continue;
                    }
                }

                if !is_pv
                    && !in_check
                    && !king_ring_attack_veto
                    && is_quiet
                    && !quiet_move_attacks_enemy_king_zone
                    && depth <= 4
                    && alpha.abs() < MATE_BOUND
                    && static_eval
                        + (95 + 110 * depth - if improving { 55 } else { 0 })
                        <= alpha
                {
                    #[cfg(feature = "trace-search")]
                    self.trace_event(TraceEvent::Futility);
                    board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                    continue;
                }

                // Do not blanket-prune SEE-negative captures here. This used to
                // discard sacrificial captures at shallow depth, including PV
                // candidates. SEE remains a move-ordering signal; quiescence
                // applies a separate, PV-aware threshold.
            }

            // Singular +1 extension and Multi-Cut. Negative and double
            // singular extensions are intentionally disabled (Grok P1-02).
            let mut ext = 0i32;
            if !is_root
                && !in_singular
                && depth >= 7
                && mv == tt_move
                && tt_depth >= depth - 3
                && tt_flag != FLAG_UPPER
                && tt_score_val.abs() < MATE_BOUND
                && ply < MAX_PLY - 4
            {
                board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                let singular_beta = (tt_score_val - 2 * depth).max(-MATE_BOUND);
                let s_depth = (depth - 1) / 2;
                let s_score = self.negamax_same_ply_preserving_state(
                    board,
                    s_depth,
                    ply,
                    singular_beta - 1,
                    singular_beta,
                    false,
                    prev_move,
                    Some(mv),
                    ctx,
                );

                if self.stopped {
                    return 0;
                }

                match singular_probe_outcome(s_score, singular_beta, beta) {
                    SingularProbeOutcome::ExtendOne => ext = 1,
                    SingularProbeOutcome::MultiCut => {
                        // Multi-Cut: outro lance também passa beta!
                        return singular_beta;
                    }
                    SingularProbeOutcome::NoExtension => {}
                }

                // Re-executa o lance TT para continuar a busca normal
                match board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
                    Some(_) => {}
                    None => continue,
                }
            }

            self.move_stack[ply] = PrevMoveInfo {
                valid: true,
                piece: moving_p,
                to: mv.to() as usize,
            };

            let new_depth = (depth - 1 + ext).max(0);
            self.prepare_child_check_extensions(ply, in_check, extend_current_check);
            #[cfg(feature = "trace-search")]
            if is_root {
                self.trace_begin_root_move(mv);
            }
            let nodes_before_child = self.nodes;
            let score;
            if legal_moves == 1 {
                score = -self.negamax(board, new_depth, ply + 1, -beta, -alpha, true, mv, ctx);
            } else {
                let mut reduction = 0;
                if depth >= 3 && legal_moves >= 3 && !in_check && !gives_check && !adv_pawn {
                    let d_idx = (depth as usize).min(63);
                    let m_idx = legal_moves.min(63);
                    reduction = self.lmr_table[d_idx][m_idx];
                    if is_pv {
                        reduction -= 1;
                    }
                    if improving {
                        reduction -= 1;
                    }
                    if !is_quiet {
                        reduction -= 1;
                    } else {
                        let hist = self.history[us_idx][mv.from() as usize][mv.to() as usize]
                            + self.get_cont_history(ply, moving_p, mv.to() as usize)
                            + self.get_followup_history(ply, moving_p, mv.to() as usize) / 2;
                        reduction -= hist / 6000;
                    }
                    reduction = reduction.clamp(0, (new_depth - 1).max(0));
                    reduction = constrain_lmr_reduction(
                        reduction,
                        is_quiet,
                        is_pv,
                        mv.is_promo(),
                    );
                    reduction = limit_king_ring_quiet_lmr_reduction(
                        reduction,
                        is_quiet,
                        quiet_destination_in_enemy_king_zone,
                        quiet_move_attacks_enemy_king_zone,
                    );
                    #[cfg(feature = "trace-search")]
                    if reduction > 0 {
                        self.trace_event(TraceEvent::Lmr);
                    }
                }

                let mut s = -self.negamax(
                    board,
                    new_depth - reduction,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    true,
                    mv,
                    ctx,
                );

                if should_research_lmr(s, alpha, reduction) {
                    #[cfg(feature = "trace-search")]
                    self.trace_event(TraceEvent::LmrResearch);
                    // First verify the move at full depth with the same null
                    // window. Only a score that improves alpha proceeds to
                    // the full-window PV re-search below.
                    s = -self.negamax(board, new_depth, ply + 1, -alpha - 1, -alpha, true, mv, ctx);
                }

                if s > alpha && s < beta {
                    s = -self.negamax(board, new_depth, ply + 1, -beta, -alpha, true, mv, ctx);
                }
                score = s;
            }

            let child_nodes = self.nodes.saturating_sub(nodes_before_child);
            board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);

            if self.stopped {
                #[cfg(feature = "trace-search")]
                if is_root {
                    self.trace_abandon_root_move();
                }
                return 0;
            }
            #[cfg(feature = "trace-search")]
            if is_root {
                self.trace_finish_root_move(score, root_iteration_depth);
            }
            if is_root {
                self.root_total_move_nodes = self.root_total_move_nodes.saturating_add(child_nodes);
            }

            if mv.is_capture() {
                if caps_count < 16 {
                    caps_tried[caps_count] = (moving_p, mv.to() as usize, cap_vic);
                    caps_count += 1;
                }
            } else if is_quiet && quiets_count < 32 {
                quiets_tried[quiets_count] = (mv, moving_p);
                quiets_count += 1;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if is_root {
                    self.root_best_move_nodes = child_nodes;
                }

                if score > alpha {
                    alpha = score;

                    if is_pv && ply < MAX_PLY - 1 {
                        self.pv_table[ply][0] = mv;
                        let child_len = self.pv_len[ply + 1].min(MAX_PLY - ply - 2);
                        for j in 0..child_len {
                            self.pv_table[ply][j + 1] = self.pv_table[ply + 1][j];
                        }
                        self.pv_len[ply] = child_len + 1;
                    }

                    if alpha >= beta {
                        let bonus = (150 * depth - 85).clamp(1, 1337);
                        if mv.is_capture() {
                            self.update_cap_history(moving_p, mv.to() as usize, cap_vic, bonus);
                            for k in 0..caps_count.saturating_sub(1) {
                                let (ca, ct, cv) = caps_tried[k];
                                self.update_cap_history(ca, ct, cv, -bonus / 2);
                            }
                        } else if ply < MAX_PLY {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            self.update_main_history(us_idx, mv, bonus);
                            self.update_cont_history(ply, moving_p, mv.to() as usize, bonus);
                            self.update_followup_history(
                                ply,
                                moving_p,
                                mv.to() as usize,
                                bonus / 2,
                            );
                            for k in 0..quiets_count.saturating_sub(1) {
                                let (qm, qp) = quiets_tried[k];
                                if qm != mv {
                                    self.update_main_history(us_idx, qm, -bonus / 2);
                                    self.update_cont_history(ply, qp, qm.to() as usize, -bonus / 2);
                                    self.update_followup_history(
                                        ply,
                                        qp,
                                        qm.to() as usize,
                                        -bonus / 4,
                                    );
                                }
                            }
                            if !prev_move.is_null() {
                                self.countermoves[prev_move.from() as usize]
                                    [prev_move.to() as usize] = mv;
                            }
                        }
                        break;
                    }
                }
            }
        }

        if legal_moves == 0 {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                DRAW_SCORE
            };
        }

        if !in_singular {
            let flag = if best_score <= orig_alpha {
                FLAG_UPPER
            } else if best_score >= beta {
                FLAG_LOWER
            } else {
                FLAG_EXACT
            };
            self.store_tt(
                ctx,
                board.hash,
                best_move,
                best_score,
                raw_eval,
                tt_store_depth,
                flag,
                ply,
            );

            // Atualiza **Pawn Correction History** quando o resultado é confiável
            if !in_check
                && best_score.abs() < MATE_BOUND
                && (best_move.is_null() || !best_move.is_noisy())
                && !(flag == FLAG_LOWER && best_score <= static_eval)
                && !(flag == FLAG_UPPER && best_score >= static_eval)
            {
                // Learn only the residual left after the current correction.
                // Subtracting raw_eval here would feed the already-applied
                // correction back into its own update and can cause drift.
                let diff = correction_residual(best_score, static_eval);
                self.corr_hist.update(us_side, board.pawn_hash, depth, diff);
            }
        }

        best_score
    }

    fn qsearch(
        &mut self,
        board: &mut Board,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        quiet_check_plies_remaining: u8,
        ctx: &SearchContext,
    ) -> i32 {
        let is_pv = beta - alpha > 1;
        if ply < MAX_PLY {
            // Never let a child PV from a previous sibling/search leak into the
            // current line, including non-PV qsearch nodes.
            self.pv_len[ply] = 0;
            self.record_seldepth(ply, is_pv);
        }
        if !self.enter_node(ctx) {
            return 0;
        }
        #[cfg(feature = "trace-search")]
        self.trace_node(ply, is_pv);
        self.prepare_nnue_accumulator(board, ply, ctx);

        // Draw adjudication must also run below the main-search horizon. A
        // checking sequence can cross the 50-move boundary inside qsearch.
        let in_check = board.in_check(board.side, &ctx.attacks);
        #[cfg(feature = "trace-search")]
        if !in_check && (!is_pv || quiet_check_plies_remaining == 0) {
            let available = count_legal_quiet_checks(board, ctx);
            let allowance = if !is_pv && quiet_check_plies_remaining > 0 {
                1
            } else {
                0
            };
            let ignored = available.saturating_sub(allowance);
            if let Some(index) = self.trace.active_root {
                self.trace.roots[index].counters.qs_ignored_quiet_checks += ignored;
                if !is_pv && quiet_check_plies_remaining > 0 {
                    self.trace.roots[index]
                        .counters
                        .qs_non_pv_quiet_checks_available += available;
                }
            }
        }
        if ply > 0 {
            if self.is_search_draw_candidate(board) {
                // Checkmate takes precedence over a claimable draw, including
                // at the hard search boundary.
                if in_check && !has_legal_move(board, ctx) {
                    return -MATE_SCORE + ply as i32;
                }
                return DRAW_SCORE;
            }
            if board.is_insufficient_material() {
                return DRAW_SCORE;
            }
        }

        // Never statically evaluate a checked position at the stack ceiling.
        // There may be a forced evasion or checkmate beyond the nominal horizon.
        if ply >= MAX_PLY - 1 {
            if in_check {
                return if has_legal_move(board, ctx) {
                    DRAW_SCORE
                } else {
                    -MATE_SCORE + ply as i32
                };
            }
            return self.evaluate_position(board, ply, ctx);
        }

        // Only qsearch entries are valid here. A deeper main-search bound
        // cannot be used as a stand-pat result, especially while in check.
        let mut tt_move = Move::NULL;
        if let Some(entry) = ctx.tt.probe(board.hash) {
            tt_move = entry.best_move;
            let tt_score = TranspositionTable::score_from_tt(entry.score, ply);
            if !is_pv
                && entry.depth <= 0
                && !in_check
                && (entry.flag == FLAG_EXACT
                    || (entry.flag == FLAG_LOWER && tt_score >= beta)
                    || (entry.flag == FLAG_UPPER && tt_score <= alpha))
            {
                return tt_score;
            }
        }

        let orig_alpha = alpha;
        let raw_eval = if in_check {
            -INF
        } else {
            self.evaluate_position(board, ply, ctx)
        };
        let stand_pat = if in_check {
            -INF
        } else {
            let corrected = self
                .corr_hist
                .correct(board.side, board.pawn_hash, raw_eval);
            if corrected >= beta {
                // Stand-pat is not legal in stalemate. This exceptional test is
                // only paid on a beta cutoff, avoiding full legal generation at
                // every quiet qsearch node.
                if !has_legal_move(board, ctx) {
                    return DRAW_SCORE;
                }
                return corrected;
            }
            if corrected > alpha {
                alpha = corrected;
            }
            corrected
        };

        let search_quiet_checks = !in_check && quiet_check_plies_remaining > 0;
        let mut list = MoveList::new();
        if in_check || search_quiet_checks {
            generate_pseudo_legal(board, &ctx.attacks, &mut list);
        } else {
            generate_noisy(board, &ctx.attacks, &mut list);
        }

        let mut scores = [0i32; MAX_MOVES];
        for i in 0..list.len {
            let mv = list.moves[i];
            if mv == tt_move {
                scores[i] = 10_000_000;
            } else if mv.is_capture() {
                let att = board.mailbox[mv.from() as usize]
                    .map(|x| x.1.index())
                    .unwrap_or(0);
                let vic = if mv.is_ep() {
                    Piece::Pawn.index()
                } else {
                    board.mailbox[mv.to() as usize]
                        .map(|x| x.1.index())
                        .unwrap_or(0)
                };
                scores[i] = MVV_LVA[vic][att] * 100
                    + self.cap_hist[att][mv.to() as usize][vic] as i32
                    + if mv.is_promo() { 50_000 } else { 0 };
            } else if mv.is_promo() {
                scores[i] = 40_000;
            } else if !mv.is_noisy() {
                // Quiet checks are lower priority than captures/promotions.
                scores[i] = 10_000;
            } else {
                scores[i] = 0;
            }
        }

        let mut legal_moves = 0usize;
        let mut best_score = if in_check { -INF } else { stand_pat };
        let mut best_move = Move::NULL;
        let next_quiet_check_budget = quiet_check_plies_remaining.saturating_sub(1);
        let mut non_pv_quiet_check_attempted = false;

        for i in 0..list.len {
            let mv = Self::pick_next_move(&mut list, &mut scores, i);
            let noisy = mv.is_noisy();
            // Once the first non-PV quiet check has been considered, no later
            // quiet move can be searched from this qsearch node.
            if !in_check
                && !is_pv
                && quiet_check_plies_remaining > 0
                && non_pv_quiet_check_attempted
                && !noisy
            {
                continue;
            }
            let see_passes = in_check
                || !noisy
                || see_ge(board, mv, Self::qsearch_see_threshold(is_pv), &ctx.attacks);

            // Delta pruning is restricted to non-PV captures. Whether a move
            // gives check is only known after making it, so the optimistic
            // bound is held until then rather than discarding forcing checks.
            let delta_prunable = !in_check && !is_pv && mv.is_capture() && !mv.is_promo() && {
                let gain = if mv.is_ep() {
                    PIECE_VALUE_QS[0]
                } else {
                    board.mailbox[mv.to() as usize]
                        .map(|x| PIECE_VALUE_QS[x.1.index()])
                        .unwrap_or(0)
                };
                stand_pat + gain + 200 < alpha
            };

            let undo = match board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
                Some(u) => u,
                None => continue,
            };
            let gives_check = board.in_check(board.side, &ctx.attacks);

            // In a quiet position qsearch normally searches captures and
            // promotions. PV keeps its existing three-ply quiet-check budget.
            // Non-PV may inspect only its first quiet check, for one qsearch
            // ply, and only when SEE is no worse than the existing PV threshold.
            if !in_check && !noisy && !gives_check {
                board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                continue;
            }

            let non_pv_quiet_check = !in_check && !is_pv && !noisy && gives_check;
            let undo = if non_pv_quiet_check {
                if !Self::qsearch_should_consider_quiet_check(
                    is_pv,
                    quiet_check_plies_remaining,
                    non_pv_quiet_check_attempted,
                ) {
                    board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                    continue;
                }
                non_pv_quiet_check_attempted = true;

                // SEE expects the position before the candidate move. Restore
                // it for the test, then make the same legal move again only if
                // the candidate passes the PV SEE threshold (-400 cp).
                board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                if !see_ge(board, mv, PV_QSEARCH_SEE_THRESHOLD, &ctx.attacks) {
                    #[cfg(feature = "trace-search")]
                    if let Some(index) = self.trace.active_root {
                        self.trace.roots[index]
                            .counters
                            .qs_non_pv_quiet_checks_see_rejected += 1;
                        self.trace.roots[index].counters.qs_ignored_quiet_checks += 1;
                    }
                    continue;
                }
                let Some(remade_undo) = board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst)
                else {
                    continue;
                };
                #[cfg(feature = "trace-search")]
                if let Some(index) = self.trace.active_root {
                    self.trace.roots[index]
                        .counters
                        .qs_non_pv_quiet_checks_searched += 1;
                }
                remade_undo
            } else {
                undo
            };

            if qsearch_prunes_move(in_check, gives_check, see_passes, delta_prunable) {
                board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
                continue;
            }

            legal_moves += 1;
            // Count qsearch plies, not just checks: PV has three quiet-check
            // plies; non-PV has at most one and receives zero in its child.
            let child_quiet_check_budget = next_quiet_check_budget;
            let score = -self.qsearch(board, -beta, -alpha, ply + 1, child_quiet_check_budget, ctx);
            board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);

            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
            }
            if score > alpha {
                if is_pv {
                    self.pv_table[ply][0] = mv;
                    if ply + 1 < MAX_PLY {
                        let child_len = self.pv_len[ply + 1].min(MAX_PLY - ply - 2);
                        for j in 0..child_len {
                            self.pv_table[ply][j + 1] = self.pv_table[ply + 1][j];
                        }
                        self.pv_len[ply] = child_len + 1;
                    } else {
                        self.pv_len[ply] = 1;
                    }
                }
                alpha = score;
            }
            if score >= beta {
                self.store_tt(ctx, board.hash, mv, score, raw_eval, 0, FLAG_LOWER, ply);
                return beta;
            }
        }

        if in_check && legal_moves == 0 {
            return -MATE_SCORE + ply as i32;
        }

        // Quiet legal moves are not searched in qsearch, but a position with
        // no legal move at all is stalemate and must score as a draw.
        if !in_check && legal_moves == 0 && !has_legal_move(board, ctx) {
            return DRAW_SCORE;
        }

        let flag = if best_score <= orig_alpha {
            FLAG_UPPER
        } else {
            FLAG_EXACT
        };
        self.store_tt(
            ctx, board.hash, best_move, best_score, raw_eval, 0, flag, ply,
        );

        best_score
    }
}

#[cfg(feature = "trace-search")]
fn count_legal_quiet_checks(board: &mut Board, ctx: &SearchContext) -> u64 {
    let mut moves = MoveList::new();
    generate_pseudo_legal(board, &ctx.attacks, &mut moves);
    let mut count = 0u64;
    for &mv in moves.as_slice() {
        if mv.is_noisy() {
            continue;
        }
        if let Some(undo) = board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
            if board.in_check(board.side, &ctx.attacks) {
                count += 1;
            }
            board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
        }
    }
    count
}

#[inline]
fn has_legal_move(board: &mut Board, ctx: &SearchContext) -> bool {
    let mut moves = MoveList::new();
    generate_pseudo_legal(board, &ctx.attacks, &mut moves);
    for &mv in moves.as_slice() {
        if let Some(undo) = board.make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst) {
            board.unmake_move(mv, undo, &ctx.zobrist, &ctx.pst);
            return true;
        }
    }
    false
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    use crate::board::{Board, STARTPOS_FEN};
    use crate::pst::PstTables;
    use crate::zobrist::Zobrist;

    fn context() -> SearchContext {
        SearchContext {
            zobrist: Arc::new(Zobrist::new()),
            attacks: Arc::new(AttackTables::new()),
            pst: Arc::new(PstTables::new()),
            tt: Arc::new(TranspositionTable::new(1)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            global_nodes: Arc::new(AtomicU64::new(0)),
            nnue: None,
        }
    }

    fn play_uci(board: &mut Board, ctx: &SearchContext, text: &str) {
        let bytes = text.as_bytes();
        assert_eq!(bytes.len(), 4);
        let from = crate::types::parse_square(&text[0..2]).unwrap();
        let to = crate::types::parse_square(&text[2..4]).unwrap();
        let mut moves = MoveList::new();
        generate_pseudo_legal(board, &ctx.attacks, &mut moves);
        for &mv in moves.as_slice() {
            if mv.from() == from && mv.to() == to {
                if board
                    .make_move(mv, &ctx.zobrist, &ctx.attacks, &ctx.pst)
                    .is_some()
                {
                    return;
                }
            }
        }
        panic!("legal test move not found: {text}");
    }

    #[test]
    fn improving_is_false_when_two_plies_ago_was_check_sentinel() {
        assert!(!is_improving_position(120, -INF, 6, false));
    }

    #[test]
    fn improving_requires_a_valid_previous_eval_and_a_strict_gain() {
        assert!(is_improving_position(120, 80, 6, false));
        assert!(!is_improving_position(80, 120, 6, false));
        assert!(!is_improving_position(120, 80, 1, false));
        assert!(!is_improving_position(120, 80, 6, true));
    }

    #[test]
    fn singular_fail_low_keeps_only_a_single_positive_extension() {
        let singular_beta = 100;
        assert!(matches!(
            singular_probe_outcome(99, singular_beta, 200),
            SingularProbeOutcome::ExtendOne
        ));
        // A deep fail-low previously triggered the double (+2) extension.
        assert!(matches!(
            singular_probe_outcome(50, singular_beta, 200),
            SingularProbeOutcome::ExtendOne
        ));
    }

    #[test]
    fn singular_fail_high_disables_negative_extension_but_preserves_multicut() {
        assert!(matches!(
            singular_probe_outcome(100, 100, 200),
            SingularProbeOutcome::NoExtension
        ));
        assert!(matches!(
            singular_probe_outcome(125, 100, 100),
            SingularProbeOutcome::MultiCut
        ));
    }

    #[test]
    fn root_searchmoves_never_returns_a_move_outside_the_allowed_set() {
        let ctx = context();
        let mut board = Board::startpos(&ctx.zobrist, &ctx.pst);
        let mut generated = MoveList::new();
        generate_pseudo_legal(&board, &ctx.attacks, &mut generated);
        let forced = generated
            .as_slice()
            .iter()
            .copied()
            .find(|mv| mv.to_uci() == "a2a3")
            .expect("a2a3 must be pseudo-legal in startpos");
        let undo = board
            .make_move(forced, &ctx.zobrist, &ctx.attacks, &ctx.pst)
            .expect("a2a3 must be legal");
        board.unmake_move(forced, undo, &ctx.zobrist, &ctx.pst);

        let limits = TimeLimits::from_uci(None, 0, None, None, Some(4), None, false, 50);
        let mut worker = SearchWorker::new(true);
        worker.set_root_moves(Some(vec![forced]));
        let best = worker.iterative_deepening(&mut board, limits, &ctx, 0);

        assert_eq!(best, forced, "root search must obey the requested move set");
        assert_eq!(
            worker.pv_table[0][0], forced,
            "the principal variation must begin with an allowed root move"
        );
        assert_eq!(
            worker.completed_depth, 4,
            "the forced search should finish all requested iterations"
        );
        assert!(
            worker.nodes > 1,
            "the test must exercise the actual search tree"
        );
    }

    #[test]
    fn search_path_repetition_is_ignored_inside_null_move_subtree() {
        let ctx = context();
        let mut board = Board::from_fen(STARTPOS_FEN, &ctx.zobrist, &ctx.pst).unwrap();
        for mv in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            play_uci(&mut board, &ctx, mv);
        }
        assert!(
            board.is_repetition(),
            "the twofold cycle should be visible to search"
        );

        let mut worker = SearchWorker::new(true);
        assert!(worker.is_search_draw_candidate(&board));
        worker.null_depth = 1;
        assert!(
            !worker.is_search_draw_candidate(&board),
            "synthetic null descendants must not adjudicate repetition/50-move draws"
        );
    }

    #[test]
    fn lmr_researches_reduced_fail_lows_within_the_named_margin() {
        let alpha = 100;
        assert!(should_research_lmr(51, alpha, 1));
        assert!(should_research_lmr(99, alpha, 2));
        assert!(!should_research_lmr(50, alpha, 1), "the margin is strict");
        assert!(!should_research_lmr(49, alpha, 1));
        assert!(
            !should_research_lmr(150, alpha, 0),
            "unreduced searches need no re-search"
        );
    }

    #[test]
    fn root_best_move_node_share_is_bounded_and_handles_empty_roots() {
        let mut worker = SearchWorker::new(true);
        assert_eq!(worker.root_best_move_node_share_permille(), 0);
        worker.root_total_move_nodes = 1_000;
        worker.root_best_move_nodes = 850;
        assert_eq!(worker.root_best_move_node_share_permille(), 850);
        worker.root_best_move_nodes = 1_500;
        assert_eq!(worker.root_best_move_node_share_permille(), 1_000);
    }

    #[test]
    fn root_score_drop_is_one_sided_and_never_treats_improvement_as_volatility() {
        assert_eq!(root_score_drop(0, 60), 0);
        assert_eq!(root_score_drop(0, -60), 60);
        assert_eq!(root_score_drop(120, 100), 20);
    }

    #[test]
    fn gradual_root_score_decline_remains_visible_to_time_management() {
        assert_eq!(root_score_drop(79, 64), 15);
        assert_eq!(root_score_drop(487, 64), 423);
    }

    #[test]
    fn a_forced_loss_does_not_end_iterative_deepening_prematurely() {
        assert!(should_stop_after_mate_found(
            MATE_BOUND + 1,
            4,
            false,
            false
        ));
        assert!(!should_stop_after_mate_found(
            -MATE_BOUND - 1,
            4,
            false,
            false
        ));
        assert!(!should_stop_after_mate_found(
            MATE_BOUND + 1,
            3,
            false,
            false
        ));
        assert!(!should_stop_after_mate_found(
            MATE_BOUND + 1,
            20,
            true,
            false
        ));
        assert!(!should_stop_after_mate_found(
            MATE_BOUND + 1,
            20,
            false,
            true
        ));
    }

    #[test]
    fn null_move_is_disabled_with_only_one_minor_piece() {
        let ctx = context();
        let one_bishop =
            Board::from_fen("7k/8/8/8/8/8/8/1BK5 w - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let one_knight =
            Board::from_fen("7k/8/8/8/8/8/8/1NK5 w - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let rook =
            Board::from_fen("7k/8/8/8/8/8/8/1RK5 w - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let two_minors =
            Board::from_fen("7k/8/8/8/8/8/8/BNK5 w - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();

        assert!(!has_null_move_material(&one_bishop));
        assert!(!has_null_move_material(&one_knight));
        assert!(has_null_move_material(&rook));
        assert!(has_null_move_material(&two_minors));
    }

    #[test]
    fn correction_history_update_uses_residual_after_correction() {
        let mut history = CorrectionHistory::new();
        let hash = 0x1234_5678;
        let raw_eval = 100;
        history.update(Color::White, hash, 16, 80);
        let corrected = history.correct(Color::White, hash, raw_eval);
        assert_ne!(corrected, raw_eval);

        // Exercise the same helper called by the search update.
        let best_score = corrected + 20;
        let residual = correction_residual(best_score, corrected);
        assert_eq!(residual, 20);
        assert_ne!(residual, correction_residual(best_score, raw_eval));
    }

    #[test]
    fn followup_history_is_conditioned_on_the_move_two_plies_earlier() {
        let mut worker = SearchWorker::new(true);
        let prior_to = crate::types::parse_square("f3").unwrap() as usize;
        let target_to = crate::types::parse_square("c4").unwrap() as usize;
        worker.move_stack[0] = PrevMoveInfo {
            valid: true,
            piece: Piece::Knight.index(),
            to: prior_to,
        };
        worker.update_followup_history(2, Piece::Bishop.index(), target_to, 640);
        let learned = worker.get_followup_history(2, Piece::Bishop.index(), target_to);
        assert!(learned > 0);

        worker.move_stack[0].to = crate::types::parse_square("g1").unwrap() as usize;
        assert_eq!(
            worker.get_followup_history(2, Piece::Bishop.index(), target_to),
            0,
            "a different two-ply context must not reuse the learned continuation"
        );
    }

    #[test]
    fn tt_writes_are_suppressed_inside_null_move_subtrees() {
        let ctx = context();
        let hash = 0xDEAD_BEEF_1234_5678;
        let mut worker = SearchWorker::new(true);
        worker.null_depth = 1;

        worker.store_tt(&ctx, hash, Move(0x1234), 75, 40, 8, FLAG_EXACT, 0);

        assert!(ctx.tt.probe(hash).is_none());
    }

    #[test]
    fn qsearch_does_not_write_to_tt_inside_a_null_move_subtree() {
        let ctx = context();
        let mut board = Board::from_fen(STARTPOS_FEN, &ctx.zobrist, &ctx.pst).unwrap();
        let mut worker = SearchWorker::new(true);
        worker.null_depth = 1;

        let _ = worker.qsearch(&mut board, -INF, INF, 0, 0, &ctx);

        assert!(ctx.tt.probe(board.hash).is_none());
    }

    #[test]
    fn main_search_does_not_write_to_tt_inside_a_null_move_subtree() {
        let ctx = context();
        let mut board = Board::startpos(&ctx.zobrist, &ctx.pst);
        let mut worker = SearchWorker::new(true);
        worker.null_depth = 1;

        let _ = worker.negamax(&mut board, 2, 0, -INF, INF, true, Move::NULL, &ctx);

        assert!(ctx.tt.probe(board.hash).is_none());
    }

    #[test]
    fn iir_stores_the_requested_depth_not_the_reduced_internal_depth() {
        let ctx = context();
        let mut board = Board::startpos(&ctx.zobrist, &ctx.pst);
        // Search a genuine non-root node with no TT move. At depth four this
        // node triggers IIR and searches internally at depth three.
        play_uci(&mut board, &ctx, "e2e4");
        let searched_hash = board.hash;
        let mut worker = SearchWorker::new(true);

        let _ = worker.negamax(&mut board, 4, 1, -INF, INF, true, Move::NULL, &ctx);

        let entry = ctx
            .tt
            .probe(searched_hash)
            .expect("the completed non-root search must store its TT entry");
        assert_eq!(
            entry.depth, 4,
            "IIR must not understate the requested node depth"
        );
    }

    #[test]
    fn singular_null_window_probe_preserves_existing_parent_pv_and_ply_state() {
        let ctx = context();
        let mut board = Board::startpos(&ctx.zobrist, &ctx.pst);
        let mut generated = MoveList::new();
        generate_pseudo_legal(&board, &ctx.attacks, &mut generated);
        let e2 = crate::types::parse_square("e2").unwrap();
        let e4 = crate::types::parse_square("e4").unwrap();
        let a2 = crate::types::parse_square("a2").unwrap();
        let a3 = crate::types::parse_square("a3").unwrap();
        let pv_move = generated
            .as_slice()
            .iter()
            .copied()
            .find(|mv| mv.from() == e2 && mv.to() == e4)
            .expect("e2e4 must be generated in startpos");
        let excluded = generated
            .as_slice()
            .iter()
            .copied()
            .find(|mv| mv.from() == a2 && mv.to() == a3)
            .expect("a2a3 must be generated in startpos");

        let mut worker = SearchWorker::new(true);
        worker.pv_len[1] = 2;
        worker.pv_table[1][0] = pv_move;
        worker.pv_table[1][1] = excluded;
        worker.eval_stack[1] = 321;
        worker.move_stack[1] = PrevMoveInfo {
            valid: true,
            piece: Piece::Knight.index(),
            to: crate::types::parse_square("c3").unwrap() as usize,
        };
        worker.check_extensions[2] = 1;
        let saved_pv = worker.pv_table[1];
        let saved_move = worker.move_stack[1];

        // This is the same-ply, null-window shape used by singular verification.
        let _ = worker.negamax_same_ply_preserving_state(
            &mut board,
            2,
            1,
            -20,
            -19,
            false,
            Move::NULL,
            Some(excluded),
            &ctx,
        );

        assert_eq!(worker.pv_len[1], 2, "parent PV length must be restored");
        assert_eq!(
            worker.pv_table[1], saved_pv,
            "parent PV line must be restored"
        );
        assert_eq!(
            worker.eval_stack[1], 321,
            "parent evaluation stack must be restored"
        );
        assert_eq!(
            worker.move_stack[1].valid, saved_move.valid,
            "parent move validity must be restored"
        );
        assert_eq!(
            worker.move_stack[1].piece, saved_move.piece,
            "parent move piece must be restored"
        );
        assert_eq!(
            worker.move_stack[1].to, saved_move.to,
            "parent move destination must be restored"
        );
        assert_eq!(
            worker.check_extensions[2], 1,
            "child check-extension budget must be restored"
        );
        assert!(
            worker.excluded_moves[1].is_null(),
            "singular exclusion must not leak"
        );
    }

    #[test]
    fn qsearch_tt_stores_unadjusted_static_evaluation() {
        let ctx = context();
        let mut board = Board::from_fen(STARTPOS_FEN, &ctx.zobrist, &ctx.pst).unwrap();
        let mut expected_cache = PawnCache::new();
        let raw_eval = evaluate(&board, &ctx.attacks, &mut expected_cache, None);

        let mut worker = SearchWorker::new(true);
        worker
            .corr_hist
            .update(board.side, board.pawn_hash, 16, 10_000);
        let corrected = worker
            .corr_hist
            .correct(board.side, board.pawn_hash, raw_eval);
        assert_ne!(
            corrected, raw_eval,
            "the test must exercise a non-zero correction"
        );

        let score = worker.qsearch(&mut board, -INF, INF, 0, 0, &ctx);
        let entry = ctx
            .tt
            .probe(board.hash)
            .expect("qsearch should store an entry");
        assert_eq!(entry.static_eval, raw_eval);
        assert_eq!(score, corrected);
    }

    #[test]
    fn node_limit_is_reserved_globally_across_workers() {
        let ctx = context();
        let limits = TimeLimits::from_uci(None, 0, None, None, None, Some(3), false, 0);
        let mut main = SearchWorker::new(true);
        let mut helper = SearchWorker::new(false);
        main.limits = limits.clone();
        helper.limits = limits;

        assert!(main.enter_node(&ctx));
        assert!(helper.enter_node(&ctx));
        assert!(main.enter_node(&ctx));
        assert!(!helper.enter_node(&ctx));
        assert_eq!(ctx.global_nodes.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn infinite_search_keeps_running_until_stop_signal() {
        let ctx = context();
        let stop_flag = ctx.stop_flag.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            stop_flag.store(true, Ordering::Relaxed);
        });
        let mut board = Board::from_fen(STARTPOS_FEN, &ctx.zobrist, &ctx.pst).unwrap();
        let limits = TimeLimits::infinite();
        let mut worker = SearchWorker::new(true);
        let started = std::time::Instant::now();
        let best = worker.iterative_deepening(&mut board, limits, &ctx, 0);
        let elapsed = started.elapsed();
        stopper.join().unwrap();
        assert!(
            elapsed >= std::time::Duration::from_millis(50),
            "infinite search returned before stop: {elapsed:?}"
        );
        assert!(
            !best.is_null(),
            "infinite search should retain a legal fallback/best move"
        );
    }

    #[test]
    fn qsearch_stalemate_is_draw_even_when_stand_pat_would_cut_beta() {
        let ctx = context();
        let mut board =
            Board::from_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let mut worker = SearchWorker::new(true);
        assert_eq!(
            worker.qsearch(&mut board, -INF, -INF + 1, 0, 0, &ctx),
            DRAW_SCORE
        );
    }

    #[test]
    fn checkmate_takes_precedence_over_fifty_move_draw() {
        let ctx = context();
        let mut board =
            Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 100 1", &ctx.zobrist, &ctx.pst).unwrap();
        assert!(board.in_check(board.side, &ctx.attacks));
        let mut worker = SearchWorker::new(true);
        assert_eq!(
            worker.qsearch(&mut board, -INF, INF, 1, 0, &ctx),
            -MATE_SCORE + 1
        );
    }

    #[test]
    fn qsearch_recognizes_stalemate_as_draw() {
        let ctx = context();
        let mut board =
            Board::from_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        assert!(!board.in_check(board.side, &ctx.attacks));
        let mut worker = SearchWorker::new(true);
        assert_eq!(
            worker.qsearch(&mut board, -INF, INF, 0, 0, &ctx),
            DRAW_SCORE
        );
    }

    #[test]
    fn seldepth_tracks_pv_nodes_and_resets_per_iteration() {
        let mut worker = SearchWorker::new(true);
        worker.record_seldepth(127, false);
        assert_eq!(worker.seldepth, 0, "non-PV nodes must not set seldepth");
        worker.record_seldepth(18, true);
        worker.record_seldepth(11, true);
        assert_eq!(worker.seldepth, 18);
        worker.reset_iteration_state();
        assert_eq!(
            worker.seldepth, 0,
            "seldepth must reset for each root iteration"
        );
        worker.record_seldepth(9, true);
        assert_eq!(worker.seldepth, 9);
    }

    #[test]
    fn two_enemy_piece_types_attacking_king_ring_trigger_quiet_pruning_veto() {
        let ctx = context();
        // Black rook attacks e2 and bishop attacks d2. The white pawns block
        // both rays before they reach the white king on e1, so the king is
        // not in check while two distinct piece types attack its ring.
        let board = Board::from_fen(
            "k3r3/8/8/8/1b6/8/3PP3/4K3 w - - 0 1",
            &ctx.zobrist,
            &ctx.pst,
        )
        .unwrap();

        assert!(!board.in_check(board.side, &ctx.attacks));
        assert!(king_ring_under_multi_type_attack(&board, &ctx.attacks));
    }

    #[test]
    fn two_rooks_attacking_king_ring_count_as_one_piece_type() {
        let ctx = context();
        // Both rooks attack occupied ring squares d2/e2, but the valve counts
        // distinct piece types rather than the number of attacking pieces.
        let board =
            Board::from_fen("k2rr3/8/8/8/8/8/3PP3/4K3 w - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();

        assert!(!board.in_check(board.side, &ctx.attacks));
        assert!(!king_ring_under_multi_type_attack(&board, &ctx.attacks));
    }

    #[test]
    fn quiet_destination_in_enemy_king_ring_caps_lmr_at_one_ply() {
        let ctx = context();
        // Rook c3-g3 lands adjacent to the black king on f4 without giving check.
        let mut board =
            Board::from_fen("8/8/8/8/5k2/2R5/8/4K3 w - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let from = crate::types::parse_square("c3").unwrap();
        let to = crate::types::parse_square("g3").unwrap();
        let mut moves = MoveList::new();
        generate_pseudo_legal(&board, &ctx.attacks, &mut moves);
        let quiet_move = moves
            .as_slice()
            .iter()
            .copied()
            .find(|mv| mv.from() == from && mv.to() == to)
            .expect("Rc3-g3 must be generated");
        assert!(!quiet_move.is_noisy());
        assert!(move_lands_in_enemy_king_zone(
            &board,
            quiet_move,
            &ctx.attacks
        ));

        let undo = board
            .make_move(quiet_move, &ctx.zobrist, &ctx.attacks, &ctx.pst)
            .expect("Rc3-g3 must be legal");
        let gives_check = board.in_check(board.side, &ctx.attacks);
        board.unmake_move(quiet_move, undo, &ctx.zobrist, &ctx.pst);
        assert!(!gives_check, "the example move must remain quiet");

        assert_eq!(limit_king_ring_quiet_lmr_reduction(4, true, true, false), 1);
        assert_eq!(limit_king_ring_quiet_lmr_reduction(1, true, true, false), 1);
        assert_eq!(limit_king_ring_quiet_lmr_reduction(0, true, true, false), 0);
        assert_eq!(limit_king_ring_quiet_lmr_reduction(4, false, true, true), 4);
        assert_eq!(
            limit_king_ring_quiet_lmr_reduction(4, true, false, false),
            4
        );
        assert_eq!(limit_king_ring_quiet_lmr_reduction(4, true, false, true), 1);
    }

    #[test]
    fn rook_lift_attacking_a_pawn_in_enemy_king_ring_is_detected_in_the_real_line() {
        const FEN: &str = "rn1qr1k1/1p2bppp/p3p3/3pP3/P2P1B2/2RB1Q1P/1P3PP1/R5K1 w - - 0 1";
        let ctx = context();
        let mut board = Board::from_fen(FEN, &ctx.zobrist, &ctx.pst).unwrap();
        for text in ["d3h7", "g8h7", "f3h5", "h7g8"] {
            play_uci(&mut board, &ctx, text);
        }

        // Kg8's ring includes g7. Rc3-g3 does not land in that ring, but the
        // rook attacks the pawn on g7 and must therefore be treated as tactical.
        let from = crate::types::parse_square("c3").unwrap();
        let to = crate::types::parse_square("g3").unwrap();
        let mut moves = MoveList::new();
        generate_pseudo_legal(&board, &ctx.attacks, &mut moves);
        let rook_lift = moves
            .as_slice()
            .iter()
            .copied()
            .find(|mv| mv.from() == from && mv.to() == to)
            .expect("Rc3-g3 must be pseudo-legal");
        assert!(!rook_lift.is_noisy());
        assert!(!move_lands_in_enemy_king_zone(
            &board,
            rook_lift,
            &ctx.attacks,
        ));

        let undo = board
            .make_move(rook_lift, &ctx.zobrist, &ctx.attacks, &ctx.pst)
            .expect("Rc3-g3 must be legal in this position");
        assert!(!board.in_check(board.side, &ctx.attacks));
        assert!(quiet_move_attacks_enemy_king_zone_after_move(
            &board,
            rook_lift,
            Piece::Rook.index(),
            &ctx.attacks,
        ));
        board.unmake_move(rook_lift, undo, &ctx.zobrist, &ctx.pst);
    }

    #[test]
    fn king_ring_sacrifice_capture_is_not_buried_with_ordinary_losing_captures() {
        let ctx = context();
        let mut board = Board::from_fen(
            "2rr3k/2qnbppp/p1n1p3/1p1pP3/3P1N2/1Q1BBP2/PP3P1P/1KR3R1 w - - 0 1",
            &ctx.zobrist,
            &ctx.pst,
        )
        .unwrap();
        let from = crate::types::parse_square("d3").unwrap();
        let to = crate::types::parse_square("h7").unwrap();
        let mut moves = MoveList::new();
        generate_pseudo_legal(&board, &ctx.attacks, &mut moves);
        let sacrifice = moves
            .as_slice()
            .iter()
            .copied()
            .find(|mv| mv.from() == from && mv.to() == to)
            .expect("Bxh7 must be generated");
        assert!(sacrifice.is_capture());
        assert!(move_lands_in_enemy_king_zone(
            &board,
            sacrifice,
            &ctx.attacks
        ));

        let mut scores = [0i32; MAX_MOVES];
        let worker = SearchWorker::new(true);
        worker.score_moves(
            &board,
            &moves,
            &mut scores,
            Move::NULL,
            0,
            Move::NULL,
            &ctx.attacks,
        );
        let index = moves
            .as_slice()
            .iter()
            .position(|mv| *mv == sacrifice)
            .unwrap();
        assert!(
            scores[index] >= KING_ZONE_CAPTURE_ORDER_BASE,
            "Bxh7 should receive the king-ring ordering priority"
        );
    }

    #[test]
    fn pv_quiescence_keeps_material_losing_sacrificial_captures_eligible() {
        assert_eq!(SearchWorker::qsearch_see_threshold(true), -400);
        assert_eq!(SearchWorker::qsearch_see_threshold(false), -80);
        assert!(
            SearchWorker::qsearch_see_threshold(true) < SearchWorker::qsearch_see_threshold(false)
        );
    }

    #[test]
    fn quiet_check_expansion_uses_three_pv_plies_and_one_non_pv_ply() {
        assert_eq!(SearchWorker::qsearch_quiet_check_budget(true), 3);
        assert_eq!(SearchWorker::qsearch_quiet_check_budget(false), 1);
    }

    #[test]
    fn non_pv_qsearch_considers_only_its_first_quiet_check() {
        assert!(SearchWorker::qsearch_should_consider_quiet_check(
            false, 1, false
        ));
        assert!(!SearchWorker::qsearch_should_consider_quiet_check(
            false, 1, true
        ));
        assert!(!SearchWorker::qsearch_should_consider_quiet_check(
            false, 0, false
        ));
        assert!(SearchWorker::qsearch_should_consider_quiet_check(
            true, 3, true
        ));
        assert_eq!(PV_QSEARCH_SEE_THRESHOLD, -400);
    }

    #[test]
    fn qsearch_does_not_prune_see_losing_or_delta_pruned_checks() {
        assert!(!qsearch_prunes_move(false, true, false, true));
        assert!(!qsearch_prunes_move(false, true, true, true));
        assert!(!qsearch_prunes_move(true, false, false, true));
        assert!(qsearch_prunes_move(false, false, false, false));
        assert!(qsearch_prunes_move(false, false, true, true));
    }

    #[test]
    fn checked_node_extension_budget_is_not_inherited_from_other_siblings() {
        let mut worker = SearchWorker::new(true);
        worker.prepare_child_check_extensions(0, true, true);
        assert_eq!(worker.check_extensions[1], 1);
        // A different root child starts with the root's budget again.
        worker.prepare_child_check_extensions(0, false, false);
        assert_eq!(worker.check_extensions[1], 0);
    }

    #[test]
    fn check_extensions_are_bounded_per_search_line() {
        let mut worker = SearchWorker::new(true);
        assert!(worker.check_extension_for_node(0, true));
        worker.prepare_child_check_extensions(0, true, true);
        assert!(worker.check_extension_for_node(1, true));
        worker.prepare_child_check_extensions(1, true, true);
        assert!(!worker.check_extension_for_node(2, true));
        assert!(!worker.check_extension_for_node(2, false));
        // A non-check node ends the sequence and restores the next allowance.
        worker.prepare_child_check_extensions(2, false, false);
        assert!(worker.check_extension_for_node(3, true));
    }

    #[test]
    fn qsearch_at_ply_ceiling_recognizes_checkmate() {
        let ctx = context();
        let mut board =
            Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let ply = MAX_PLY - 1;
        let mut worker = SearchWorker::new(true);
        assert!(board.in_check(board.side, &ctx.attacks));
        assert_eq!(
            worker.qsearch(&mut board, -INF, INF, ply, 0, &ctx),
            -MATE_SCORE + ply as i32
        );
    }

    #[test]
    fn qsearch_at_ply_ceiling_does_not_static_eval_a_checked_position() {
        let ctx = context();
        let mut board =
            Board::from_fen("k7/8/8/8/8/8/8/R5K1 b - - 0 1", &ctx.zobrist, &ctx.pst).unwrap();
        let ply = MAX_PLY - 1;
        let mut worker = SearchWorker::new(true);
        assert!(board.in_check(board.side, &ctx.attacks));
        assert!(has_legal_move(&mut board, &ctx));
        assert_eq!(
            worker.qsearch(&mut board, -INF, INF, ply, 0, &ctx),
            DRAW_SCORE
        );
    }
}
