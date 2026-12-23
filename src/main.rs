mod bitboard;
mod board;
mod corrhist;
mod eval;
mod movegen;
mod nnue;
mod perft;
mod pst;
mod search;
mod see;
mod timeman;
mod tt;
mod types;
mod uci;
mod zobrist;

use uci::Engine;

fn main() {
    let mut engine = Engine::new();
    engine.run_uci();
}
