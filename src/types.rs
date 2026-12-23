#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn from_index(i: usize) -> Piece {
        match i {
            0 => Piece::Pawn,
            1 => Piece::Knight,
            2 => Piece::Bishop,
            3 => Piece::Rook,
            4 => Piece::Queen,
            _ => Piece::King,
        }
    }

    #[inline(always)]
    pub const fn phase_value(self) -> i32 {
        match self {
            Piece::Pawn => 0,
            Piece::Knight => 1,
            Piece::Bishop => 1,
            Piece::Rook => 2,
            Piece::Queen => 4,
            Piece::King => 0,
        }
    }

    pub const fn to_char(self, color: Color) -> char {
        let c = match self {
            Piece::Pawn => 'P',
            Piece::Knight => 'N',
            Piece::Bishop => 'B',
            Piece::Rook => 'R',
            Piece::Queen => 'Q',
            Piece::King => 'K',
        };
        match color {
            Color::White => c,
            Color::Black => (c as u8 + 32) as char,
        }
    }

    pub const fn promo_char(self) -> char {
        match self {
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            _ => ' ',
        }
    }
}

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

pub const MAX_PLY: usize = 256;
pub const MAX_MOVES: usize = 256;

pub const INF: i32 = 30_000;
pub const MATE_SCORE: i32 = 29_000;
pub const MATE_BOUND: i32 = 28_000;
pub const DRAW_SCORE: i32 = 0;

/// Lance compactado em 16 bits:
/// - bits 0..6:  from (0..63)
/// - bits 6..12: to (0..63)
/// - bits 12..16: flags
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    pub const FLAG_QUIET: u16 = 0;
    pub const FLAG_DOUBLE_PUSH: u16 = 1;
    pub const FLAG_CASTLE_K: u16 = 2;
    pub const FLAG_CASTLE_Q: u16 = 3;
    pub const FLAG_CAPTURE: u16 = 4;
    pub const FLAG_EP: u16 = 5;
    pub const FLAG_PROMO_N: u16 = 8;
    pub const FLAG_PROMO_B: u16 = 9;
    pub const FLAG_PROMO_R: u16 = 10;
    pub const FLAG_PROMO_Q: u16 = 11;
    pub const FLAG_PROMO_CAP_N: u16 = 12;
    pub const FLAG_PROMO_CAP_B: u16 = 13;
    pub const FLAG_PROMO_CAP_R: u16 = 14;
    pub const FLAG_PROMO_CAP_Q: u16 = 15;

    #[inline(always)]
    pub const fn new(from: u8, to: u8, flags: u16) -> Move {
        Move((from as u16) | ((to as u16) << 6) | (flags << 12))
    }

    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn from(self) -> u8 {
        (self.0 & 0x3F) as u8
    }

    #[inline(always)]
    pub const fn to(self) -> u8 {
        ((self.0 >> 6) & 0x3F) as u8
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        (self.0 >> 12) & 0x0F
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }

    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        (self.flags() & 8) != 0
    }

    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flags() == Self::FLAG_EP
    }

    #[inline(always)]
    pub const fn is_double_push(self) -> bool {
        self.flags() == Self::FLAG_DOUBLE_PUSH
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == Self::FLAG_CASTLE_K || f == Self::FLAG_CASTLE_Q
    }

    #[inline(always)]
    pub const fn is_noisy(self) -> bool {
        self.is_capture() || self.is_promo()
    }

    #[inline(always)]
    pub const fn promo_piece(self) -> Option<Piece> {
        if !self.is_promo() {
            return None;
        }
        Some(match self.flags() & 3 {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            _ => Piece::Queen,
        })
    }

    pub fn to_uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = String::with_capacity(5);
        s.push((b'a' + (self.from() & 7)) as char);
        s.push((b'1' + (self.from() >> 3)) as char);
        s.push((b'a' + (self.to() & 7)) as char);
        s.push((b'1' + (self.to() >> 3)) as char);
        if let Some(p) = self.promo_piece() {
            s.push(p.promo_char());
        }
        s
    }
}

#[derive(Clone)]
pub struct MoveList {
    pub moves: [Move; MAX_MOVES],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            moves: [Move::NULL; MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        if self.len < MAX_MOVES {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

#[inline(always)]
pub fn parse_square(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let file = bytes[0].wrapping_sub(b'a');
    let rank = bytes[1].wrapping_sub(b'1');
    if file < 8 && rank < 8 {
        Some(rank * 8 + file)
    } else {
        None
    }
}

#[inline(always)]
pub fn square_to_string(sq: u8) -> String {
    let mut s = String::with_capacity(2);
    s.push((b'a' + (sq & 7)) as char);
    s.push((b'1' + (sq >> 3)) as char);
    s
}
