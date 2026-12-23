use crate::types::Color;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = 0x8080_8080_8080_8080;

#[derive(Copy, Clone, Default)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

/// Tabelas de ataque com **Plain Magic Bitboards**.
/// Os multiplicadores são pré-gerados offline; somente os índices de ataque
/// são preenchidos deterministicamente na inicialização.
pub struct AttackTables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn: [[u64; 64]; 2],
    pub file_mask: [u64; 8],
    pub adjacent_files: [u64; 8],
    pub passed_mask: [[u64; 64]; 2],
    pub forward_mask: [[u64; 64]; 2],
    rook_magics: [Magic; 64],
    bishop_magics: [Magic; 64],
    rook_table: Vec<u64>,
    bishop_table: Vec<u64>,
}

// Offline-generated magic multipliers. These values were generated with the
// deterministic xorshift seed formerly used at runtime, then exhaustively
// collision-checked for every occupancy subset. Keeping discovery out of
// process startup removes an unbounded randomized search from Engine::new().
const ROOK_MAGICS: [u64; 64] = [
    0x1080004008801020,
    0x0840092002C03000,
    0x1900200010400900,
    0x0880100008000480,
    0x4200100420080200,
    0x8100020100080400,
    0x0200040110886200,
    0x0200008040220411,
    0x0404800084400220,
    0x0000401000402000,
    0x0086001081220440,
    0x0408800800100280,
    0x000A001201040820,
    0x8848800200840080,
    0x4001000100040200,
    0x0442000102105084,
    0x9080010020804100,
    0x0040404000201009,
    0x0000808010002009,
    0x2200090021D00100,
    0x0008008008040080,
    0x0004004002010040,
    0x0011040008015042,
    0x00000A0001768104,
    0x0000800080204009,
    0x2010004140002001,
    0x9800200280100080,
    0x1000100080080080,
    0x0442000A00049020,
    0x2100040080020080,
    0x0800120400900148,
    0x0010040A00128541,
    0x2800804000800030,
    0x1010002000400041,
    0x4000200011004100,
    0x0610008410800800,
    0x0400802402800800,
    0xC100020080800400,
    0x0002000802000401,
    0x0182085882000401,
    0x0220204000808000,
    0x2860100040024022,
    0x0001002004110040,
    0x99101042000A0020,
    0x0004080004008080,
    0x0010040002008080,
    0x2012004881020004,
    0x8300842444820011,
    0x0088403882010200,
    0x0820400080210100,
    0x0110910040A00300,
    0x0801100280080480,
    0x0242009008200600,
    0x1002000489500200,
    0x0040800200010080,
    0x0091800041000080,
    0x0000209300488001,
    0x04C1002414824001,
    0x020020000B001041,
    0x7000100004200901,
    0x8002002004100802,
    0x30010002084C0007,
    0x0888221800813004,
    0x4000002840840112,
];
const BISHOP_MAGICS: [u64; 64] = [
    0x0005011802058200,
    0x0002A20805090090,
    0x2104440282000001,
    0x0004410260100822,
    0x0004504000880824,
    0x4001241040689014,
    0x0001480490080800,
    0x000A218A10112000,
    0x069088200800810C,
    0x0000021A04290608,
    0x000011080200C000,
    0x1400091401001040,
    0x0260040421000080,
    0x0208020A10040004,
    0x6804443101301000,
    0x1000608203103207,
    0x8040200604082201,
    0x90C2006008010100,
    0x083902700B420040,
    0x0140800802034001,
    0xC0120014061A0850,
    0x000A000100411480,
    0x01020101118A2080,
    0x000022010D091021,
    0x1842A02048600420,
    0x44044448C2480800,
    0x1024060A04080210,
    0x2044080208A20040,
    0x0501010010B04000,
    0x0030010020240300,
    0x0402454244040200,
    0x0000420506C90C04,
    0x0004822000400440,
    0x0082300224044800,
    0x05038AC100100400,
    0x0000020280980080,
    0x2004448020420200,
    0x405040820001A200,
    0x01300440C8450100,
    0x040400460202C104,
    0x0008054411822010,
    0x2250C10410002083,
    0x01304C0048000400,
    0x8200482011102800,
    0x108204100C000180,
    0x80400080A0806901,
    0x0802020404001108,
    0x0B04018091004210,
    0x400205016010300A,
    0x0302020206028020,
    0x0888830080D00083,
    0x000005020A020C10,
    0x0000002060824486,
    0xE21005A890010482,
    0x810820014C010108,
    0x0004014802088010,
    0x4101852110022014,
    0x2041485C04040200,
    0x41280009040B0482,
    0x0000208400420204,
    0x00800C0040050101,
    0x08E4A020A4014202,
    0x0020121010108381,
    0x0A10010204040428,
];

fn rook_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut m = 0u64;
    for rr in (r + 1)..7 {
        m |= 1u64 << (rr * 8 + f);
    }
    for rr in 1..r {
        m |= 1u64 << (rr * 8 + f);
    }
    for ff in (f + 1)..7 {
        m |= 1u64 << (r * 8 + ff);
    }
    for ff in 1..f {
        m |= 1u64 << (r * 8 + ff);
    }
    m
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut m = 0u64;
    let dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    for &(dr, df) in &dirs {
        let mut nr = r + dr;
        let mut nf = f + df;
        while nr > 0 && nr < 7 && nf > 0 && nf < 7 {
            m |= 1u64 << (nr * 8 + nf);
            nr += dr;
            nf += df;
        }
    }
    m
}

fn sliding_attacks_slow(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut attacks = 0u64;
    for &(dr, df) in dirs {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            attacks |= bit;
            if (occ & bit) != 0 {
                break;
            }
            nr += dr;
            nf += df;
        }
    }
    attacks
}

fn fill_magic_and_fill(
    sq: usize,
    mask: u64,
    dirs: &[(i32, i32)],
    magic: u64,
    table: &mut Vec<u64>,
) -> Magic {
    let bits = mask.count_ones();
    let size = 1usize << bits;
    let shift = 64 - bits;
    // Sliding attacks are never zero (every square has at least one ray).
    // Use zero as the unused-slot sentinel, avoiding the previous four
    // temporary vectors (occupancies, attacks, epoch and values).
    let mut used = vec![0u64; size];
    let mut subset = 0u64;

    for _ in 0..size {
        let index = (subset.wrapping_mul(magic) >> shift) as usize;
        let attack = sliding_attacks_slow(sq, subset, dirs);
        if used[index] == 0 {
            used[index] = attack;
        } else {
            assert_eq!(
                used[index], attack,
                "invalid precomputed magic for square {sq}"
            );
        }
        subset = subset.wrapping_sub(mask) & mask;
    }

    let offset = table.len();
    table.extend_from_slice(&used);
    Magic {
        mask,
        magic,
        shift,
        offset,
    }
}

impl AttackTables {
    pub fn new() -> Self {
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        let mut pawn = [[0u64; 64]; 2];
        let mut file_mask = [0u64; 8];
        let mut adjacent_files = [0u64; 8];
        let mut passed_mask = [[0u64; 64]; 2];
        let mut forward_mask = [[0u64; 64]; 2];

        for f in 0..8 {
            file_mask[f] = FILE_A << f;
        }
        for f in 0..8 {
            let mut m = 0u64;
            if f > 0 {
                m |= file_mask[f - 1];
            }
            if f < 7 {
                m |= file_mask[f + 1];
            }
            adjacent_files[f] = m;
        }

        for sq in 0..64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;

            for &(dr, df) in &[
                (2, 1),
                (2, -1),
                (-2, 1),
                (-2, -1),
                (1, 2),
                (1, -2),
                (-1, 2),
                (-1, -2),
            ] {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    knight[sq] |= 1u64 << (nr * 8 + nf);
                }
            }

            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 {
                        continue;
                    }
                    let nr = r + dr;
                    let nf = f + df;
                    if (0..8).contains(&nr) && (0..8).contains(&nf) {
                        king[sq] |= 1u64 << (nr * 8 + nf);
                    }
                }
            }

            if r < 7 {
                if f > 0 {
                    pawn[0][sq] |= 1u64 << ((r + 1) * 8 + (f - 1));
                }
                if f < 7 {
                    pawn[0][sq] |= 1u64 << ((r + 1) * 8 + (f + 1));
                }
            }
            if r > 0 {
                if f > 0 {
                    pawn[1][sq] |= 1u64 << ((r - 1) * 8 + (f - 1));
                }
                if f < 7 {
                    pawn[1][sq] |= 1u64 << ((r - 1) * 8 + (f + 1));
                }
            }

            let fu = f as usize;
            let triple = file_mask[fu] | adjacent_files[fu];
            let mut w_ahead = 0u64;
            for rr in (r + 1)..8 {
                w_ahead |= 0xFFu64 << (rr * 8);
            }
            passed_mask[0][sq] = triple & w_ahead;
            forward_mask[0][sq] = file_mask[fu] & w_ahead;

            let mut b_ahead = 0u64;
            for rr in 0..r {
                b_ahead |= 0xFFu64 << (rr * 8);
            }
            passed_mask[1][sq] = triple & b_ahead;
            forward_mask[1][sq] = file_mask[fu] & b_ahead;
        }

        let rook_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        let bishop_dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        let mut rook_magics = [Magic::default(); 64];
        let mut bishop_magics = [Magic::default(); 64];
        let mut rook_table = Vec::with_capacity(102_400);
        let mut bishop_table = Vec::with_capacity(5_248);

        for sq in 0..64 {
            rook_magics[sq] = fill_magic_and_fill(
                sq,
                rook_mask(sq),
                &rook_dirs,
                ROOK_MAGICS[sq],
                &mut rook_table,
            );
            bishop_magics[sq] = fill_magic_and_fill(
                sq,
                bishop_mask(sq),
                &bishop_dirs,
                BISHOP_MAGICS[sq],
                &mut bishop_table,
            );
        }

        Self {
            knight,
            king,
            pawn,
            file_mask,
            adjacent_files,
            passed_mask,
            forward_mask,
            rook_magics,
            bishop_magics,
            rook_table,
            bishop_table,
        }
    }

    #[inline(always)]
    pub fn rook_attacks(&self, sq: u8, occ: u64) -> u64 {
        let m = self.rook_magics[sq as usize];
        let idx = m.offset + (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
        self.rook_table[idx]
    }

    #[inline(always)]
    pub fn bishop_attacks(&self, sq: u8, occ: u64) -> u64 {
        let m = self.bishop_magics[sq as usize];
        let idx = m.offset + (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
        self.bishop_table[idx]
    }

    #[inline(always)]
    pub fn queen_attacks(&self, sq: u8, occ: u64) -> u64 {
        self.rook_attacks(sq, occ) | self.bishop_attacks(sq, occ)
    }

    #[inline(always)]
    pub fn pawn_attacks(&self, color: Color, sq: u8) -> u64 {
        self.pawn[color.index()][sq as usize]
    }
}

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> u8 {
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    sq
}

#[cfg(test)]
mod magic_tests {
    use super::*;

    #[test]
    fn precomputed_magic_tables_match_slow_attacks_for_every_relevant_occupancy() {
        let tables = AttackTables::new();
        let rook_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        let bishop_dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        for sq in 0..64 {
            let rook = rook_mask(sq);
            let bishop = bishop_mask(sq);
            let mut occ = 0u64;
            loop {
                assert_eq!(
                    tables.rook_attacks(sq as u8, occ),
                    sliding_attacks_slow(sq, occ, &rook_dirs)
                );
                if occ == rook {
                    break;
                }
                occ = occ.wrapping_sub(rook) & rook;
            }
            occ = 0;
            loop {
                assert_eq!(
                    tables.bishop_attacks(sq as u8, occ),
                    sliding_attacks_slow(sq, occ, &bishop_dirs)
                );
                if occ == bishop {
                    break;
                }
                occ = occ.wrapping_sub(bishop) & bishop;
            }
        }
    }
}
