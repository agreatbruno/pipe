use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::eval::{evaluate, evaluate_classical_detailed, PawnCache};
use crate::movegen::generate_pseudo_legal;
use crate::nnue::{PipeNnue, DEFAULT_NNUE_PATH};
use crate::perft::run_perft_divide;
use crate::pst::PstTables;
use crate::search::{SearchContext, SearchWorker};
use crate::timeman::{PonderControl, TimeLimits};
use crate::tt::TranspositionTable;
use crate::types::{parse_square, Color, Move, MoveList, Piece};
use crate::zobrist::Zobrist;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

#[derive(Default)]
struct GoParams {
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: u64,
    binc: u64,
    movestogo: Option<u64>,
    movetime: Option<u64>,
    depth: Option<i32>,
    nodes: Option<u64>,
    infinite: bool,
    ponder: bool,
    searchmoves: Option<Vec<String>>,
}

fn is_go_keyword(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "searchmoves"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "movetime"
            | "depth"
            | "nodes"
            | "infinite"
            | "ponder"
            | "mate"
            | "perft"
    )
}

impl GoParams {
    /// Parse the UCI `go` arguments. `searchmoves` is a variable-length list;
    /// recognized go parameters terminate it, so both common token orders work.
    fn parse(args: &[&str]) -> Self {
        let mut params = Self::default();
        let mut i = 0usize;
        while i < args.len() {
            let token = args[i].to_ascii_lowercase();
            match token.as_str() {
                "searchmoves" => {
                    let moves = params.searchmoves.get_or_insert_with(Vec::new);
                    i += 1;
                    while i < args.len() && !is_go_keyword(args[i]) {
                        moves.push(args[i].to_ascii_lowercase());
                        i += 1;
                    }
                    continue;
                }
                "wtime" if i + 1 < args.len() => {
                    params.wtime = args[i + 1].parse().ok();
                    i += 1;
                }
                "btime" if i + 1 < args.len() => {
                    params.btime = args[i + 1].parse().ok();
                    i += 1;
                }
                "winc" if i + 1 < args.len() => {
                    params.winc = args[i + 1].parse().unwrap_or(0);
                    i += 1;
                }
                "binc" if i + 1 < args.len() => {
                    params.binc = args[i + 1].parse().unwrap_or(0);
                    i += 1;
                }
                "movestogo" if i + 1 < args.len() => {
                    params.movestogo = args[i + 1].parse().ok();
                    i += 1;
                }
                "movetime" if i + 1 < args.len() => {
                    params.movetime = args[i + 1].parse().ok();
                    i += 1;
                }
                "depth" if i + 1 < args.len() => {
                    params.depth = args[i + 1].parse().ok();
                    i += 1;
                }
                "nodes" if i + 1 < args.len() => {
                    params.nodes = args[i + 1].parse().ok();
                    i += 1;
                }
                "infinite" => params.infinite = true,
                "ponder" => params.ponder = true,
                _ => {}
            }
            i += 1;
        }
        params
    }

    /// Searches with no clock or explicit finite limit run until `stop`.
    /// A clocked ponder search keeps its normal time budget frozen until hit;
    /// a ponder search without any finite limit remains unbounded.
    fn should_run_until_stop(&self) -> bool {
        self.infinite
            || (self.wtime.is_none()
                && self.btime.is_none()
                && self.movetime.is_none()
                && self.depth.is_none()
                && self.nodes.is_none())
    }
}

pub struct Engine {
    zobrist: Arc<Zobrist>,
    attacks: Arc<AttackTables>,
    pst: Arc<PstTables>,
    tt: Arc<TranspositionTable>,
    board: Board,
    stop_flag: Arc<AtomicBool>,
    search_handle: Option<thread::JoinHandle<()>>,
    ponder_control: Option<Arc<PonderControl>>,
    ponder_enabled: bool,
    hash_mb: usize,
    threads: usize,
    move_overhead_ms: u64,
    use_nn: bool,
    nn_path: String,
    nnue: Option<Arc<PipeNnue>>,
}

impl Engine {
    pub fn new() -> Self {
        let zobrist = Arc::new(Zobrist::new());
        let attacks = Arc::new(AttackTables::new());
        let pst = Arc::new(PstTables::new());
        let hash_mb = 64;
        let tt = Arc::new(TranspositionTable::new(hash_mb));
        let board = Board::startpos(&zobrist, &pst);
        Self {
            zobrist,
            attacks,
            pst,
            tt,
            board,
            stop_flag: Arc::new(AtomicBool::new(false)),
            search_handle: None,
            ponder_control: None,
            ponder_enabled: false,
            hash_mb,
            threads: 1,
            move_overhead_ms: 50,
            use_nn: false,
            nn_path: DEFAULT_NNUE_PATH.to_string(),
            nnue: None,
        }
    }

    fn stop_search(&mut self) {
        if let Some(control) = self.ponder_control.take() {
            control.stop();
        }
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.search_handle.take() {
            let _ = h.join();
        }
    }

    fn handle_ponderhit(&mut self) {
        match self.ponder_control.as_ref() {
            Some(control) if control.hit() => {
                println!("info string ponderhit accepted; continuing the existing search and starting the move clock");
            }
            Some(_) => {
                println!("info string ponderhit ignored: ponder already hit or stopped");
            }
            None => {
                println!("info string ponderhit ignored: no active ponder search");
            }
        }
        let _ = io::stdout().flush();
    }

    pub fn run_uci(&mut self) {
        let stdin = io::stdin();
        let mut stdout = io::stdout();

        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            match tokens[0] {
                "uci" => {
                    println!("id name Pipe 1");
                    println!("id author Pipe 1");
                    println!(
                        "option name Hash type spin default {} min 1 max 4096",
                        self.hash_mb
                    );
                    println!(
                        "option name Threads type spin default {} min 1 max 64",
                        self.threads
                    );
                    println!(
                        "option name MoveOverhead type spin default {} min 0 max 2000",
                        self.move_overhead_ms
                    );
                    println!("option name UseNN type check default false");
                    println!("option name NNPath type string default {DEFAULT_NNUE_PATH}");
                    println!("option name Ponder type check default false");
                    println!("uciok");
                    let _ = stdout.flush();
                }
                "isready" => {
                    println!("readyok");
                    let _ = stdout.flush();
                }
                "ucinewgame" => {
                    self.stop_search();
                    self.board = Board::startpos(&self.zobrist, &self.pst);
                    self.tt.clear();
                }
                "setoption" => {
                    self.stop_search();
                    self.handle_setoption(&tokens[1..]);
                }
                "position" => {
                    self.stop_search();
                    self.handle_position(&tokens[1..]);
                }
                "go" => {
                    self.stop_search();
                    self.handle_go(&tokens[1..]);
                }
                "stop" => {
                    self.stop_search();
                }
                "ponderhit" => {
                    self.handle_ponderhit();
                }
                "quit" => {
                    self.stop_search();
                    break;
                }
                "d" => {
                    print!("{}", self.board.display());
                    let _ = stdout.flush();
                }
                "eval" => {
                    let mut pc = PawnCache::new();
                    if tokens.get(1).copied() == Some("detail") && !self.use_nn {
                        let detail =
                            evaluate_classical_detailed(&self.board, &self.attacks, &mut pc);
                        println!(
                            "eval detail mode=classical score={}cp side={:?} base_mg={} base_eg={} pawn_mg={} pawn_eg={} minor_context_mg={} minor_context_eg={} positional_mg={} positional_eg={} threats_mg={} threats_eg={} king_safety_mg={} king_safety_eg={} mg_total={} eg_total={} phase={} tapered_white={} mop_up_white={} rule50_scale={}/50 tempo={}",
                            detail.score,
                            detail.side_to_move,
                            detail.base_mg,
                            detail.base_eg,
                            detail.pawn_mg,
                            detail.pawn_eg,
                            detail.minor_context_mg,
                            detail.minor_context_eg,
                            detail.positional_mg,
                            detail.positional_eg,
                            detail.threats_mg,
                            detail.threats_eg,
                            detail.king_safety_mg,
                            detail.king_safety_eg,
                            detail.mg_total,
                            detail.eg_total,
                            detail.phase,
                            detail.tapered_white,
                            detail.mop_up_white,
                            detail.rule50_numerator,
                            detail.tempo,
                        );
                    } else {
                        let net = if self.use_nn {
                            self.nnue.as_deref()
                        } else {
                            None
                        };
                        let sc = evaluate(&self.board, &self.attacks, &mut pc, net);
                        let mode = if net.is_some() { "nnue" } else { "classical" };
                        println!("eval {mode}={sc} cp");
                    }
                    let _ = stdout.flush();
                }
                "perft" => {
                    self.stop_search();
                    let depth = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
                    run_perft_divide(
                        &mut self.board,
                        depth,
                        &self.zobrist,
                        &self.attacks,
                        &self.pst,
                    );
                    let _ = stdout.flush();
                }
                "bench" => {
                    self.stop_search();
                    self.run_bench();
                    let _ = stdout.flush();
                }
                _ => {}
            }
        }
    }

    fn handle_setoption(&mut self, args: &[&str]) {
        let mut name_parts = Vec::new();
        let mut value_parts = Vec::new();
        let mut in_name = false;
        let mut in_value = false;

        for &tok in args {
            if tok.eq_ignore_ascii_case("name") {
                in_name = true;
                in_value = false;
            } else if tok.eq_ignore_ascii_case("value") {
                in_name = false;
                in_value = true;
            } else if in_name {
                name_parts.push(tok);
            } else if in_value {
                value_parts.push(tok);
            }
        }

        let name = name_parts.join(" ").to_lowercase();
        let value = value_parts.join(" ");

        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.hash_mb = mb.clamp(1, 4096);
                    self.tt = Arc::new(TranspositionTable::new(self.hash_mb));
                }
            }
            "threads" => {
                if let Ok(t) = value.parse::<usize>() {
                    self.threads = t.clamp(1, 64);
                }
            }
            "moveoverhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.move_overhead_ms = ms.min(2000);
                }
            }
            "ponder" => {
                self.ponder_enabled = value.eq_ignore_ascii_case("true");
            }
            "usenn" => {
                let enable = value.eq_ignore_ascii_case("true");
                self.use_nn = enable;
                if enable && self.nnue.is_none() {
                    self.try_load_nnue();
                }
            }
            "nnpath" => {
                if !value.is_empty() {
                    self.nn_path = value;
                    if self.use_nn {
                        self.try_load_nnue();
                    }
                }
            }
            _ => {}
        }
    }

    fn try_load_nnue(&mut self) {
        match PipeNnue::load(&self.nn_path) {
            Ok(net) => {
                self.nnue = Some(Arc::new(net));
                println!("info string NNUE carregada: {}", self.nn_path);
            }
            Err(e) => {
                self.nnue = None;
                self.use_nn = false;
                println!("info string Aviso NNUE: {e} (usando avaliacao classica)");
            }
        }
    }

    fn handle_position(&mut self, args: &[&str]) {
        if args.is_empty() {
            println!("info string position: argumento ausente");
            return;
        }

        let mut candidate = if args[0] == "startpos" {
            Board::startpos(&self.zobrist, &self.pst)
        } else if args[0] == "fen" {
            let mut idx = 1usize;
            let mut fen_parts = Vec::new();
            while idx < args.len() && args[idx] != "moves" {
                fen_parts.push(args[idx]);
                idx += 1;
            }
            match Board::from_fen(&fen_parts.join(" "), &self.zobrist, &self.pst) {
                Ok(board) => board,
                Err(err) => {
                    println!("info string position: {err}");
                    let _ = io::stdout().flush();
                    return;
                }
            }
        } else {
            println!("info string position: esperado startpos ou fen");
            let _ = io::stdout().flush();
            return;
        };

        let mut idx = if args[0] == "startpos" {
            1usize
        } else {
            args.iter()
                .position(|&token| token == "moves")
                .unwrap_or(args.len())
        };
        if idx < args.len() && args[idx] == "moves" {
            idx += 1;
            for &move_text in &args[idx..] {
                let Some(mv) = self.parse_uci_move(&mut candidate, move_text) else {
                    println!("info string position: lance inválido '{move_text}'");
                    let _ = io::stdout().flush();
                    return;
                };
                if candidate
                    .make_move(mv, &self.zobrist, &self.attacks, &self.pst)
                    .is_none()
                {
                    println!("info string position: lance ilegal '{move_text}'");
                    let _ = io::stdout().flush();
                    return;
                }
            }
        }
        self.board = candidate;
    }

    fn parse_uci_move(&self, board: &mut Board, s: &str) -> Option<Move> {
        let bytes = s.as_bytes();
        if !s.is_ascii() || (bytes.len() != 4 && bytes.len() != 5) {
            return None;
        }
        let from = parse_square(&s[0..2])?;
        let to = parse_square(&s[2..4])?;
        let promo = if bytes.len() == 5 {
            match bytes[4] {
                b'n' | b'N' => Some(Piece::Knight),
                b'b' | b'B' => Some(Piece::Bishop),
                b'r' | b'R' => Some(Piece::Rook),
                b'q' | b'Q' => Some(Piece::Queen),
                _ => return None,
            }
        } else {
            None
        };

        let mut list = MoveList::new();
        generate_pseudo_legal(board, &self.attacks, &mut list);
        for &mv in list.as_slice() {
            if mv.from() == from && mv.to() == to && mv.promo_piece() == promo {
                if let Some(undo) = board.make_move(mv, &self.zobrist, &self.attacks, &self.pst) {
                    board.unmake_move(mv, undo, &self.zobrist, &self.pst);
                    return Some(mv);
                }
            }
        }
        None
    }

    fn handle_go(&mut self, args: &[&str]) {
        self.stop_flag.store(false, Ordering::Relaxed);
        let params = GoParams::parse(args);

        // Validate every requested root move against the current position. Illegal
        // tokens are ignored if at least one legal move remains; an empty legal set
        // returns 0000 rather than silently falling back to an unrestricted search.
        let root_moves = if let Some(requested) = params.searchmoves.as_ref() {
            let mut allowed = Vec::new();
            let mut invalid = Vec::new();
            for text in requested {
                let mut probe = self.board.clone();
                match self.parse_uci_move(&mut probe, text) {
                    Some(mv) if !allowed.contains(&mv) => allowed.push(mv),
                    Some(_) => {} // duplicate UCI token; keep the set unique
                    None => invalid.push(text.clone()),
                }
            }
            if !invalid.is_empty() {
                let sample = invalid
                    .iter()
                    .take(8)
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "info string searchmoves ignored_invalid={} sample={}",
                    invalid.len(),
                    sample
                );
            }
            if allowed.is_empty() {
                println!(
                    "info string searchmoves rejected: no legal root moves (requested={})",
                    requested.len()
                );
                println!("bestmove 0000");
                let _ = io::stdout().flush();
                return;
            }
            let rendered = allowed
                .iter()
                .map(|mv| mv.to_uci())
                .collect::<Vec<_>>()
                .join(" ");
            println!(
                "info string searchmoves accepted={} requested={} moves={}",
                allowed.len(),
                requested.len(),
                rendered
            );
            Some(allowed)
        } else {
            None
        };

        let (my_time, my_inc) = if self.board.side == Color::White {
            (params.wtime, params.winc)
        } else {
            (params.btime, params.binc)
        };

        let root_ply = u32::from(self.board.fullmove.saturating_sub(1)) * 2
            + if self.board.side == Color::Black {
                1
            } else {
                0
            };
        let mut limits = TimeLimits::from_uci_at_ply(
            my_time,
            my_inc,
            params.movestogo,
            params.movetime,
            params.depth,
            params.nodes,
            params.should_run_until_stop(),
            root_ply,
            self.move_overhead_ms,
        );
        let pondering = params.ponder && self.ponder_enabled;
        if params.ponder && !self.ponder_enabled {
            println!("info string go ponder ignored: enable option Ponder first");
        }
        let ponder_control = if pondering {
            let control = Arc::new(PonderControl::new());
            limits = limits.with_ponder(control.clone());
            Some(control)
        } else {
            None
        };
        self.ponder_control = ponder_control.clone();
        let board_clone = self.board.clone();
        let threads = self.threads;
        let global_nodes = Arc::new(AtomicU64::new(0));
        let nodes_for_summary = global_nodes.clone();
        let root_moves_for_search = root_moves.clone();
        let root_moves_for_summary = root_moves.clone();
        self.tt.new_search();

        let nnue_opt = if self.use_nn { self.nnue.clone() } else { None };

        let zobrist = self.zobrist.clone();
        let attacks = self.attacks.clone();
        let pst = self.pst.clone();
        let tt = self.tt.clone();
        let stop_flag = self.stop_flag.clone();

        let handle = thread::spawn(move || {
            let mut helpers = Vec::new();
            for tid in 1..threads {
                let mut hb = board_clone.clone();
                let h_ctx = SearchContext {
                    zobrist: zobrist.clone(),
                    attacks: attacks.clone(),
                    pst: pst.clone(),
                    tt: tt.clone(),
                    stop_flag: stop_flag.clone(),
                    global_nodes: global_nodes.clone(),
                    nnue: nnue_opt.clone(),
                };
                let helper_root_moves = root_moves_for_search.clone();
                let helper_limits = limits.clone();
                helpers.push(thread::spawn(move || {
                    let mut w = SearchWorker::new(false);
                    w.set_root_moves(helper_root_moves);
                    let _ = w.iterative_deepening(&mut hb, helper_limits, &h_ctx, tid);
                }));
            }

            let mut mb = board_clone;
            let main_ctx = SearchContext {
                zobrist,
                attacks,
                pst,
                tt,
                stop_flag: stop_flag.clone(),
                global_nodes,
                nnue: nnue_opt,
            };
            let mut main_worker = SearchWorker::new(true);
            main_worker.set_root_moves(root_moves_for_search);
            let best = main_worker.iterative_deepening(&mut mb, limits, &main_ctx, 0);

            // Finish helper workers but retain the main result while pondering.
            // The TT remains populated and the same search context is not restarted.
            stop_flag.store(true, Ordering::Relaxed);
            for h in helpers {
                let _ = h.join();
            }

            if let Some(control) = ponder_control.as_ref() {
                control.wait_for_hit_or_stop();
            }

            if let Some(allowed) = root_moves_for_summary.as_ref() {
                println!(
                    "info string searchmoves verification bestmove_in_allowed={}",
                    allowed.contains(&best)
                );
            }
            println!(
                "info string search summary nodes={} completed_depth={}",
                nodes_for_summary.load(Ordering::Relaxed),
                main_worker.completed_depth
            );
            #[cfg(feature = "trace-search")]
            for line in main_worker.trace_report_lines() {
                println!("{line}");
            }
            if let Some(ponder_move) = main_worker.ponder_move() {
                println!("bestmove {} ponder {}", best.to_uci(), ponder_move.to_uci());
            } else {
                println!("bestmove {}", best.to_uci());
            }
            let _ = io::stdout().flush();
        });

        self.search_handle = Some(handle);
    }

    fn run_bench(&mut self) {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];
        let start = std::time::Instant::now();
        let global_nodes = Arc::new(AtomicU64::new(0));
        self.stop_flag.store(false, Ordering::Relaxed);
        let ctx = SearchContext {
            zobrist: self.zobrist.clone(),
            attacks: self.attacks.clone(),
            pst: self.pst.clone(),
            tt: self.tt.clone(),
            stop_flag: self.stop_flag.clone(),
            global_nodes: global_nodes.clone(),
            nnue: if self.use_nn { self.nnue.clone() } else { None },
        };
        let mode = if ctx.nnue.is_some() {
            "nnue"
        } else {
            "classical"
        };
        let mut worker = SearchWorker::new(true);
        let mut total = 0u64;
        for fen in fens {
            let mut b = Board::from_fen(fen, &self.zobrist, &self.pst).expect("fen valida");
            self.tt.new_search();
            let limits = TimeLimits::from_uci(None, 0, None, None, Some(10), None, false, 50);
            let _ = worker.iterative_deepening(&mut b, limits, &ctx, 0);
            total += worker.nodes;
        }
        let secs = start.elapsed().as_secs_f64().max(1e-6);
        println!("info string bench mode={mode}");
        println!("{total} nodes {:.0} nps", total as f64 / secs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_parser_accepts_searchmoves_before_depth() {
        let parsed = GoParams::parse(&["searchmoves", "d3h7", "depth", "20"]);
        assert_eq!(parsed.depth, Some(20));
        assert_eq!(parsed.searchmoves, Some(vec!["d3h7".to_string()]));
    }

    #[test]
    fn go_parser_accepts_searchmoves_after_depth() {
        let parsed = GoParams::parse(&["depth", "20", "searchmoves", "f4e3"]);
        assert_eq!(parsed.depth, Some(20));
        assert_eq!(parsed.searchmoves, Some(vec!["f4e3".to_string()]));
    }

    #[test]
    fn go_parser_collects_multiple_searchmoves_groups_and_stops_at_go_options() {
        let parsed = GoParams::parse(&[
            "searchmoves",
            "d3h7",
            "depth",
            "18",
            "searchmoves",
            "f4e3",
            "nodes",
            "5000",
        ]);
        assert_eq!(parsed.depth, Some(18));
        assert_eq!(parsed.nodes, Some(5000));
        assert_eq!(
            parsed.searchmoves,
            Some(vec!["d3h7".to_string(), "f4e3".to_string()])
        );
    }

    #[test]
    fn bare_go_waits_until_stop_instead_of_using_the_internal_depth_ceiling_as_a_limit() {
        let parsed = GoParams::parse(&[]);
        assert!(parsed.should_run_until_stop());
    }

    #[test]
    fn clocked_ponder_uses_the_clock_budget_after_ponderhit() {
        let parsed = GoParams::parse(&["ponder", "wtime", "30000", "btime", "30000"]);
        assert!(parsed.ponder);
        assert!(!parsed.should_run_until_stop());
    }

    #[test]
    fn unclocked_ponder_without_a_finite_limit_remains_unbounded() {
        let parsed = GoParams::parse(&["ponder"]);
        assert!(parsed.ponder);
        assert!(parsed.should_run_until_stop());
    }

    #[test]
    fn explicit_finite_go_limits_do_not_become_unbounded() {
        let by_depth = GoParams::parse(&["depth", "18"]);
        let by_nodes = GoParams::parse(&["nodes", "100000"]);
        let by_movetime = GoParams::parse(&["movetime", "1000"]);
        assert!(!by_depth.should_run_until_stop());
        assert!(!by_nodes.should_run_until_stop());
        assert!(!by_movetime.should_run_until_stop());
    }

    #[test]
    fn searchmove_only_go_still_waits_until_stop() {
        let parsed = GoParams::parse(&["searchmoves", "e2e4"]);
        assert!(parsed.should_run_until_stop());
    }

    #[test]
    fn searchmove_parser_accepts_only_legal_moves_without_mutating_the_position() {
        let engine = Engine::new();
        let original_hash = engine.board.hash;
        let mut probe = engine.board.clone();
        assert!(engine.parse_uci_move(&mut probe, "e2e4").is_some());
        assert!(engine.parse_uci_move(&mut probe, "e2e5").is_none());
        assert_eq!(
            probe.hash, original_hash,
            "move validation must restore the probe board"
        );
    }
}
