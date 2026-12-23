use crate::bitboard::AttackTables;
use crate::board::Board;
use crate::movegen::generate_pseudo_legal;
use crate::pst::PstTables;
use crate::types::MoveList;
use crate::zobrist::Zobrist;
use std::time::Instant;

pub fn perft(
    board: &mut Board,
    depth: u32,
    zobrist: &Zobrist,
    attacks: &AttackTables,
    pst: &PstTables,
) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_pseudo_legal(board, attacks, &mut list);
    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        if let Some(undo) = board.make_move(mv, zobrist, attacks, pst) {
            nodes += perft(board, depth - 1, zobrist, attacks, pst);
            board.unmake_move(mv, undo, zobrist, pst);
        }
    }
    nodes
}

pub fn run_perft_divide(
    board: &mut Board,
    depth: u32,
    zobrist: &Zobrist,
    attacks: &AttackTables,
    pst: &PstTables,
) {
    let start = Instant::now();
    let mut list = MoveList::new();
    generate_pseudo_legal(board, attacks, &mut list);
    let mut total = 0u64;
    for &mv in list.as_slice() {
        if let Some(undo) = board.make_move(mv, zobrist, attacks, pst) {
            let n = if depth > 1 {
                perft(board, depth - 1, zobrist, attacks, pst)
            } else {
                1
            };
            board.unmake_move(mv, undo, zobrist, pst);
            println!("{}: {}", mv.to_uci(), n);
            total += n;
        }
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    println!();
    println!("Nodes searched: {total}");
    println!("Time: {:.3}s ({:.0} nps)", elapsed, total as f64 / elapsed);
}
