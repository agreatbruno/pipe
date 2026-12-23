use crate::bitboard::AttackTables;
use crate::pst::PstTables;
use crate::types::{
    parse_square, square_to_string, Color, Move, Piece, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ,
};
use crate::zobrist::Zobrist;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const CASTLE_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] = 15 & !CASTLE_WQ;
    m[4] = 15 & !(CASTLE_WK | CASTLE_WQ);
    m[7] = 15 & !CASTLE_WK;
    m[56] = 15 & !CASTLE_BQ;
    m[60] = 15 & !(CASTLE_BK | CASTLE_BQ);
    m[63] = 15 & !CASTLE_BK;
    m
};

#[derive(Copy, Clone)]
pub struct UndoState {
    pub captured: Option<Piece>,
    pub castling: u8,
    pub ep_sq: Option<u8>,
    pub halfmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub phase: i32,
    pub mg_score: [i32; 2],
    pub eg_score: [i32; 2],
}

#[derive(Clone)]
pub struct Board {
    pub pieces: [[u64; 6]; 2],
    pub occ: [u64; 3], // 0: White, 1: Black, 2: Both
    pub mailbox: [Option<(Color, Piece)>; 64],
    pub side: Color,
    pub castling: u8,
    pub ep_sq: Option<u8>,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub phase: i32,
    pub mg_score: [i32; 2],
    pub eg_score: [i32; 2],
    pub position_hashes: Vec<u64>,
}

impl Board {
    pub fn from_fen(fen: &str, zobrist: &Zobrist, pst: &PstTables) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() != 6 {
            return Err(format!(
                "FEN inválido: esperados 6 campos, recebidos {}",
                parts.len()
            ));
        }

        let mut b = Self {
            pieces: [[0u64; 6]; 2],
            occ: [0u64; 3],
            mailbox: [None; 64],
            side: Color::White,
            castling: 0,
            ep_sq: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            phase: 0,
            mg_score: [0, 0],
            eg_score: [0, 0],
            position_hashes: Vec::with_capacity(256),
        };

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN inválido: posicionamento deve conter 8 fileiras".to_string());
        }
        for (fen_rank, row) in ranks.iter().enumerate() {
            let rank = 7usize - fen_rank;
            let mut file = 0usize;
            for ch in row.chars() {
                if ch.is_ascii_digit() {
                    let empty_count = (ch as u8 - b'0') as usize;
                    if !(1..=8).contains(&empty_count) {
                        return Err("FEN inválido: dígito de casas vazias fora de 1..8".to_string());
                    }
                    file += empty_count;
                    if file > 8 {
                        return Err("FEN inválido: fileira excede 8 casas".to_string());
                    }
                    continue;
                }
                if file >= 8 {
                    return Err("FEN inválido: fileira excede 8 casas".to_string());
                }
                let (color, piece) = match ch {
                    'P' => (Color::White, Piece::Pawn),
                    'N' => (Color::White, Piece::Knight),
                    'B' => (Color::White, Piece::Bishop),
                    'R' => (Color::White, Piece::Rook),
                    'Q' => (Color::White, Piece::Queen),
                    'K' => (Color::White, Piece::King),
                    'p' => (Color::Black, Piece::Pawn),
                    'n' => (Color::Black, Piece::Knight),
                    'b' => (Color::Black, Piece::Bishop),
                    'r' => (Color::Black, Piece::Rook),
                    'q' => (Color::Black, Piece::Queen),
                    'k' => (Color::Black, Piece::King),
                    _ => return Err(format!("FEN inválido: peça '{ch}'")),
                };
                let sq = (rank * 8 + file) as u8;
                b.put_piece(color, piece, sq, zobrist, pst);
                file += 1;
            }
            if file != 8 {
                return Err(format!(
                    "FEN inválido: fileira {} contém {file} casas, não 8",
                    8 - fen_rank
                ));
            }
        }

        if b.pieces[Color::White.index()][Piece::King.index()].count_ones() != 1
            || b.pieces[Color::Black.index()][Piece::King.index()].count_ones() != 1
        {
            return Err("FEN inválido: deve existir exatamente um rei de cada cor".to_string());
        }
        const BACK_RANKS: u64 = 0xFF00_0000_0000_00FF;
        if ((b.pieces[0][Piece::Pawn.index()] | b.pieces[1][Piece::Pawn.index()]) & BACK_RANKS) != 0
        {
            return Err("FEN inválido: peão na primeira ou oitava fileira".to_string());
        }

        b.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("FEN inválido: lado a jogar deve ser w ou b".to_string()),
        };
        if b.side == Color::Black {
            b.hash ^= zobrist.side;
        }

        if parts[2] != "-" {
            let mut seen = 0u8;
            for ch in parts[2].chars() {
                let right = match ch {
                    'K' => CASTLE_WK,
                    'Q' => CASTLE_WQ,
                    'k' => CASTLE_BK,
                    'q' => CASTLE_BQ,
                    _ => {
                        return Err(format!(
                            "FEN inválido: direito de roque desconhecido '{ch}'"
                        ))
                    }
                };
                if (seen & right) != 0 {
                    return Err("FEN inválido: direito de roque duplicado".to_string());
                }
                seen |= right;
            }
            b.castling = seen;
        }
        if (b.castling & CASTLE_WK) != 0
            && !(b.mailbox[4] == Some((Color::White, Piece::King))
                && b.mailbox[7] == Some((Color::White, Piece::Rook)))
        {
            return Err(
                "FEN inválido: roque branco curto sem rei/torre na posição inicial".to_string(),
            );
        }
        if (b.castling & CASTLE_WQ) != 0
            && !(b.mailbox[4] == Some((Color::White, Piece::King))
                && b.mailbox[0] == Some((Color::White, Piece::Rook)))
        {
            return Err(
                "FEN inválido: roque branco longo sem rei/torre na posição inicial".to_string(),
            );
        }
        if (b.castling & CASTLE_BK) != 0
            && !(b.mailbox[60] == Some((Color::Black, Piece::King))
                && b.mailbox[63] == Some((Color::Black, Piece::Rook)))
        {
            return Err(
                "FEN inválido: roque preto curto sem rei/torre na posição inicial".to_string(),
            );
        }
        if (b.castling & CASTLE_BQ) != 0
            && !(b.mailbox[60] == Some((Color::Black, Piece::King))
                && b.mailbox[56] == Some((Color::Black, Piece::Rook)))
        {
            return Err(
                "FEN inválido: roque preto longo sem rei/torre na posição inicial".to_string(),
            );
        }
        b.hash ^= zobrist.castling[b.castling as usize];

        if parts[3] != "-" {
            let ep = parse_square(parts[3])
                .ok_or_else(|| "FEN inválido: casa en-passant".to_string())?;
            let expected_rank = if b.side == Color::White { 5 } else { 2 };
            if (ep >> 3) != expected_rank || b.mailbox[ep as usize].is_some() {
                return Err(
                    "FEN inválido: casa en-passant incompatível com o lado ou ocupada".to_string(),
                );
            }
            let pawn_sq = if b.side == Color::White {
                ep - 8
            } else {
                ep + 8
            };
            let pawn_color = b.side.flip();
            if b.mailbox[pawn_sq as usize] != Some((pawn_color, Piece::Pawn)) {
                return Err("FEN inválido: peão que avançou duas casas não encontrado".to_string());
            }
            let origin_sq = if b.side == Color::White {
                ep + 8
            } else {
                ep - 8
            };
            if b.mailbox[origin_sq as usize].is_some() {
                return Err(
                    "FEN inválido: casa de origem do avanço duplo não está vazia".to_string(),
                );
            }
            b.ep_sq = Some(ep);
            b.hash ^= zobrist.ep_file[(ep & 7) as usize];
        }

        b.halfmove = parts[4]
            .parse::<u16>()
            .map_err(|_| "FEN inválido: contador de meio-lances".to_string())?;
        b.fullmove = parts[5]
            .parse::<u16>()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| "FEN inválido: número do lance completo deve ser >= 1".to_string())?;

        Ok(b)
    }

    pub fn startpos(zobrist: &Zobrist, pst: &PstTables) -> Self {
        Self::from_fen(STARTPOS_FEN, zobrist, pst).expect("startpos válida")
    }

    #[inline(always)]
    fn put_piece(
        &mut self,
        color: Color,
        piece: Piece,
        sq: u8,
        zobrist: &Zobrist,
        pst: &PstTables,
    ) {
        let c = color.index();
        let p = piece.index();
        let s = sq as usize;
        let bb = 1u64 << sq;
        self.pieces[c][p] |= bb;
        self.occ[c] |= bb;
        self.occ[2] |= bb;
        self.mailbox[s] = Some((color, piece));
        let key = zobrist.pieces[c][p][s];
        self.hash ^= key;
        if piece == Piece::Pawn {
            self.pawn_hash ^= key;
        }
        self.phase += piece.phase_value();
        self.mg_score[c] += pst.mg[c][p][s];
        self.eg_score[c] += pst.eg[c][p][s];
    }

    #[inline(always)]
    fn remove_piece(
        &mut self,
        color: Color,
        piece: Piece,
        sq: u8,
        zobrist: &Zobrist,
        pst: &PstTables,
    ) {
        let c = color.index();
        let p = piece.index();
        let s = sq as usize;
        let bb = 1u64 << sq;
        self.pieces[c][p] ^= bb;
        self.occ[c] ^= bb;
        self.occ[2] ^= bb;
        self.mailbox[s] = None;
        let key = zobrist.pieces[c][p][s];
        self.hash ^= key;
        if piece == Piece::Pawn {
            self.pawn_hash ^= key;
        }
        self.phase -= piece.phase_value();
        self.mg_score[c] -= pst.mg[c][p][s];
        self.eg_score[c] -= pst.eg[c][p][s];
    }

    #[inline(always)]
    pub fn king_sq(&self, color: Color) -> u8 {
        self.pieces[color.index()][Piece::King.index()].trailing_zeros() as u8
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: u8, by: Color, attacks: &AttackTables) -> bool {
        let b = by.index();
        let occ = self.occ[2];
        if (attacks.pawn_attacks(by.flip(), sq) & self.pieces[b][Piece::Pawn.index()]) != 0 {
            return true;
        }
        if (attacks.knight[sq as usize] & self.pieces[b][Piece::Knight.index()]) != 0 {
            return true;
        }
        if (attacks.king[sq as usize] & self.pieces[b][Piece::King.index()]) != 0 {
            return true;
        }
        let bq = self.pieces[b][Piece::Bishop.index()] | self.pieces[b][Piece::Queen.index()];
        if (attacks.bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        let rq = self.pieces[b][Piece::Rook.index()] | self.pieces[b][Piece::Queen.index()];
        if (attacks.rook_attacks(sq, occ) & rq) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn in_check(&self, color: Color, attacks: &AttackTables) -> bool {
        let ksq = self.king_sq(color);
        ksq < 64 && self.is_square_attacked(ksq, color.flip(), attacks)
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = color.index();
        (self.pieces[c][Piece::Knight.index()]
            | self.pieces[c][Piece::Bishop.index()]
            | self.pieces[c][Piece::Rook.index()]
            | self.pieces[c][Piece::Queen.index()])
            != 0
    }

    #[inline(always)]
    pub fn is_insufficient_material(&self) -> bool {
        let wp = self.pieces[0][Piece::Pawn.index()];
        let bp = self.pieces[1][Piece::Pawn.index()];
        let wr = self.pieces[0][Piece::Rook.index()];
        let br = self.pieces[1][Piece::Rook.index()];
        let wq = self.pieces[0][Piece::Queen.index()];
        let bq = self.pieces[1][Piece::Queen.index()];
        if (wp | bp | wr | br | wq | bq) != 0 {
            return false;
        }
        let wn = self.pieces[0][Piece::Knight.index()].count_ones();
        let bn = self.pieces[1][Piece::Knight.index()].count_ones();
        let wb = self.pieces[0][Piece::Bishop.index()].count_ones();
        let bb = self.pieces[1][Piece::Bishop.index()].count_ones();
        let total = wn + bn + wb + bb;
        if total <= 1 {
            return true;
        }
        if total == 2 && wn == 0 && bn == 0 && wb == 1 && bb == 1 {
            const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
            let w_light = (self.pieces[0][Piece::Bishop.index()] & LIGHT) != 0;
            let b_light = (self.pieces[1][Piece::Bishop.index()] & LIGHT) != 0;
            return w_light == b_light;
        }
        false
    }

    #[inline(always)]
    pub fn is_repetition(&self) -> bool {
        let len = self.position_hashes.len();
        if len < 2 || self.halfmove < 2 {
            return false;
        }
        let limit = (self.halfmove as usize).min(len);
        let start = len - limit;
        let mut i = len;
        while i >= start + 2 {
            i -= 2;
            if self.position_hashes[i] == self.hash {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    pub fn make_move(
        &mut self,
        mv: Move,
        zobrist: &Zobrist,
        attacks: &AttackTables,
        pst: &PstTables,
    ) -> Option<UndoState> {
        let from = mv.from();
        let to = mv.to();
        let us = self.side;
        let them = us.flip();

        let (mc, moving_piece) = self.mailbox[from as usize]?;
        if mc != us {
            return None;
        }

        let mut undo = UndoState {
            captured: None,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            phase: self.phase,
            mg_score: self.mg_score,
            eg_score: self.eg_score,
        };

        self.position_hashes.push(self.hash);

        if let Some(ep) = self.ep_sq {
            self.hash ^= zobrist.ep_file[(ep & 7) as usize];
        }
        self.ep_sq = None;
        self.hash ^= zobrist.castling[self.castling as usize];

        self.halfmove += 1;
        if moving_piece == Piece::Pawn {
            self.halfmove = 0;
        }

        if mv.is_ep() {
            let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
            self.remove_piece(them, Piece::Pawn, cap_sq, zobrist, pst);
            undo.captured = Some(Piece::Pawn);
            self.halfmove = 0;
        } else if mv.is_capture() {
            if let Some((cc, cp)) = self.mailbox[to as usize] {
                if cc == them {
                    self.remove_piece(them, cp, to, zobrist, pst);
                    undo.captured = Some(cp);
                    self.halfmove = 0;
                } else {
                    self.abort_undo(undo);
                    return None;
                }
            } else {
                self.abort_undo(undo);
                return None;
            }
        }

        self.remove_piece(us, moving_piece, from, zobrist, pst);
        let placed_piece = mv.promo_piece().unwrap_or(moving_piece);
        self.put_piece(us, placed_piece, to, zobrist, pst);

        if mv.flags() == Move::FLAG_CASTLE_K {
            let (rf, rt) = if us == Color::White { (7, 5) } else { (63, 61) };
            self.remove_piece(us, Piece::Rook, rf, zobrist, pst);
            self.put_piece(us, Piece::Rook, rt, zobrist, pst);
        } else if mv.flags() == Move::FLAG_CASTLE_Q {
            let (rf, rt) = if us == Color::White { (0, 3) } else { (56, 59) };
            self.remove_piece(us, Piece::Rook, rf, zobrist, pst);
            self.put_piece(us, Piece::Rook, rt, zobrist, pst);
        }

        if mv.is_double_push() {
            let ep = if us == Color::White {
                from + 8
            } else {
                from - 8
            };
            self.ep_sq = Some(ep);
            self.hash ^= zobrist.ep_file[(ep & 7) as usize];
        }

        self.castling &= CASTLE_MASK[from as usize] & CASTLE_MASK[to as usize];
        self.hash ^= zobrist.castling[self.castling as usize];

        self.side = them;
        self.hash ^= zobrist.side;
        if us == Color::Black {
            self.fullmove += 1;
        }

        if self.in_check(us, attacks) {
            self.unmake_move(mv, undo, zobrist, pst);
            return None;
        }

        Some(undo)
    }

    #[inline(always)]
    fn abort_undo(&mut self, undo: UndoState) {
        self.position_hashes.pop();
        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.phase = undo.phase;
        self.mg_score = undo.mg_score;
        self.eg_score = undo.eg_score;
    }

    #[inline(always)]
    pub fn unmake_move(&mut self, mv: Move, undo: UndoState, zobrist: &Zobrist, pst: &PstTables) {
        let from = mv.from();
        let to = mv.to();
        let them = self.side;
        let us = them.flip();
        self.side = us;
        if us == Color::Black {
            self.fullmove -= 1;
        }

        if mv.flags() == Move::FLAG_CASTLE_K {
            let (rf, rt) = if us == Color::White { (7, 5) } else { (63, 61) };
            self.remove_piece(us, Piece::Rook, rt, zobrist, pst);
            self.put_piece(us, Piece::Rook, rf, zobrist, pst);
        } else if mv.flags() == Move::FLAG_CASTLE_Q {
            let (rf, rt) = if us == Color::White { (0, 3) } else { (56, 59) };
            self.remove_piece(us, Piece::Rook, rt, zobrist, pst);
            self.put_piece(us, Piece::Rook, rf, zobrist, pst);
        }

        let moved_piece = if mv.is_promo() {
            Piece::Pawn
        } else {
            self.mailbox[to as usize]
                .map(|x| x.1)
                .unwrap_or(Piece::Pawn)
        };
        let placed_piece = mv.promo_piece().unwrap_or(moved_piece);
        self.remove_piece(us, placed_piece, to, zobrist, pst);
        self.put_piece(us, moved_piece, from, zobrist, pst);

        if mv.is_ep() {
            let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
            self.put_piece(them, Piece::Pawn, cap_sq, zobrist, pst);
        } else if let Some(cap) = undo.captured {
            self.put_piece(them, cap, to, zobrist, pst);
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.phase = undo.phase;
        self.mg_score = undo.mg_score;
        self.eg_score = undo.eg_score;
        self.position_hashes.pop();
    }

    #[inline(always)]
    pub fn make_null_move(&mut self, zobrist: &Zobrist) -> UndoState {
        let undo = UndoState {
            captured: None,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            phase: self.phase,
            mg_score: self.mg_score,
            eg_score: self.eg_score,
        };
        self.position_hashes.push(self.hash);
        if let Some(ep) = self.ep_sq {
            self.hash ^= zobrist.ep_file[(ep & 7) as usize];
            self.ep_sq = None;
        }
        self.halfmove += 1;
        self.side = self.side.flip();
        self.hash ^= zobrist.side;
        undo
    }

    #[inline(always)]
    pub fn unmake_null_move(&mut self, undo: UndoState) {
        self.side = self.side.flip();
        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.phase = undo.phase;
        self.mg_score = undo.mg_score;
        self.eg_score = undo.eg_score;
        self.position_hashes.pop();
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let sq = r * 8 + f;
                if let Some((c, p)) = self.mailbox[sq] {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(p.to_char(c));
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == Color::White { 'w' } else { 'b' });
        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            if (self.castling & CASTLE_WK) != 0 {
                s.push('K');
            }
            if (self.castling & CASTLE_WQ) != 0 {
                s.push('Q');
            }
            if (self.castling & CASTLE_BK) != 0 {
                s.push('k');
            }
            if (self.castling & CASTLE_BQ) != 0 {
                s.push('q');
            }
        }
        s.push(' ');
        match self.ep_sq {
            Some(ep) => s.push_str(&square_to_string(ep)),
            None => s.push('-'),
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    pub fn display(&self) -> String {
        let mut out = String::new();
        for r in (0..8).rev() {
            out.push_str(&format!("{} | ", r + 1));
            for f in 0..8 {
                let sq = r * 8 + f;
                let ch = match self.mailbox[sq] {
                    Some((c, p)) => p.to_char(c),
                    None => '.',
                };
                out.push(ch);
                out.push(' ');
            }
            out.push('\n');
        }
        out.push_str("  +-----------------\n    a b c d e f g h\n");
        out.push_str(&format!("FEN: {}\n", self.to_fen()));
        out.push_str(&format!(
            "Hash: {:016x}  PawnHash: {:016x}  Phase: {}\n",
            self.hash, self.pawn_hash, self.phase
        ));
        out
    }
}

#[cfg(test)]
mod fen_tests {
    use super::*;

    fn parse(fen: &str) -> Result<Board, String> {
        Board::from_fen(fen, &Zobrist::new(), &PstTables::new())
    }

    #[test]
    fn accepts_standard_reference_positions() {
        assert!(parse(STARTPOS_FEN).is_ok());
        assert!(
            parse("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").is_ok()
        );
    }

    #[test]
    fn rejects_malformed_fen_fields_and_ranks() {
        assert!(parse("").is_err());
        assert!(parse("8/8/8/8/8/8/8/8 w - - 0").is_err());
        assert!(parse("8/8/8/8/8/8/8/7 w - - 0 1").is_err());
        assert!(parse("8/8/8/8/8/8/8/9 w - - 0 1").is_err());
        assert!(parse("8/8/8/8/8/8/8/7X w - - 0 1").is_err());
    }

    #[test]
    fn rejects_fen_that_would_create_phantom_castling_rooks() {
        assert!(parse("4k3/8/8/8/8/8/8/4K3 w K - 0 1").is_err());
        assert!(parse("4k3/8/8/8/8/8/8/4K2R w KK - 0 1").is_err());
    }

    #[test]
    fn rejects_inconsistent_en_passant_and_counters() {
        assert!(parse("4k3/8/8/8/8/8/8/4K3 w - e6 0 1").is_err());
        // e7 is occupied, so a black pawn could not have just advanced to e5.
        assert!(parse("4k3/4n3/8/4p3/8/8/8/4K3 w - e6 0 1").is_err());
        assert!(parse("4k3/8/8/8/8/8/8/4K3 w - - nope 1").is_err());
        assert!(parse("4k3/8/8/8/8/8/8/4K3 w - - 0 0").is_err());
    }
}
