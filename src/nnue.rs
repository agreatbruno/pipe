use crate::bitboard::pop_lsb;
use crate::board::Board;
use crate::types::Color;
use std::fs::File;
use std::io::Read;

#[inline]
fn cpu_has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub const DEFAULT_NNUE_PATH: &str = "pipe.nnue";
pub const NNUE_MAGIC_V2: &[u8; 8] = b"PNUE\x02\x00\x00\x00";
pub const NNUE_MAGIC_V3: &[u8; 8] = b"PNUE\x03\x00\x00\x00";
pub const NNUE_ARCHITECTURE_ID: u32 = 1; // piece-square, two perspectives, 768x256 SCReLU
pub const NNUE_INPUT: usize = 768;
pub const NNUE_HIDDEN: usize = 256;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
pub const NNUE_PAYLOAD_BYTES: usize =
    NNUE_INPUT * NNUE_HIDDEN * 2 + NNUE_HIDDEN * 2 + NNUE_HIDDEN * 2 * 2 + 2;
const NNUE_V2_HEADER_BYTES: usize = 16;
const NNUE_V3_HEADER_BYTES: usize = 40;

/// Estado incremental de uma posição. Perspectiva 0 é branca e perspectiva 1
/// é preta, com espelhamento vertical na codificação da perspectiva preta.
/// Os acumuladores v3 usam i32: isso torna adição/subtração reversível em make/unmake
/// e evita que uma saturação intermediária torne uma atualização incremental incorreta.
#[derive(Clone, Copy)]
pub struct NnueAccumulator {
    white: [i32; NNUE_HIDDEN],
    black: [i32; NNUE_HIDDEN],
    pieces: [[u64; 6]; 2],
    valid: bool,
}

impl Default for NnueAccumulator {
    fn default() -> Self {
        Self {
            white: [0; NNUE_HIDDEN],
            black: [0; NNUE_HIDDEN],
            pieces: [[0; 6]; 2],
            valid: false,
        }
    }
}

/// Arquitetura NNUE quantizada em inteiros (`i16`) — sem dependência de runtime externo.
/// v3 usa acumuladores i32 atualizáveis incrementalmente; v2 permanece em modo legado
/// com a semântica i16 saturante original. O cabeçalho v3 inclui architecture_id,
/// dimensões, quantização, comprimento do payload e CRC-32/ISO-HDLC.
pub struct PipeNnue {
    l1_w: Vec<i16>,
    l1_b: Vec<i16>,
    l2_w: Vec<i16>,
    l2_b: i16,
    incremental_v3: bool,
    use_avx2: bool,
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > bytes.len() {
        return Err("Arquivo .nnue truncado".to_string());
    }
    let v = u32::from_le_bytes([
        bytes[*off],
        bytes[*off + 1],
        bytes[*off + 2],
        bytes[*off + 3],
    ]);
    *off += 4;
    Ok(v)
}

fn read_i16_vec(bytes: &[u8], off: &mut usize, count: usize) -> Result<Vec<i16>, String> {
    let need = count * 2;
    if *off + need > bytes.len() {
        return Err(format!("Arquivo .nnue truncado (esperado {need} bytes)"));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(i16::from_le_bytes([bytes[*off], bytes[*off + 1]]));
        *off += 2;
    }
    Ok(out)
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

impl PipeNnue {
    pub fn load(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("Falha ao abrir '{path}': {e}"))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)
            .map_err(|e| format!("Falha ao ler '{path}': {e}"))?;
        if bytes.len() < 8 {
            return Err("Arquivo .nnue truncado antes do magic".to_string());
        }

        let mut off = 8;
        if &bytes[0..8] == NNUE_MAGIC_V3 {
            if bytes.len() < NNUE_V3_HEADER_BYTES {
                return Err("Cabeçalho Pipe NNUE v3 truncado".to_string());
            }
            let inp = read_u32(&bytes, &mut off)? as usize;
            let hid = read_u32(&bytes, &mut off)? as usize;
            let architecture_id = read_u32(&bytes, &mut off)?;
            let qa = read_u32(&bytes, &mut off)? as i32;
            let qb = read_u32(&bytes, &mut off)? as i32;
            let scale = read_u32(&bytes, &mut off)? as i32;
            let payload_len = read_u32(&bytes, &mut off)? as usize;
            let expected_crc = read_u32(&bytes, &mut off)?;
            if (inp, hid) != (NNUE_INPUT, NNUE_HIDDEN) {
                return Err(format!("Dimensões NNUE incompatíveis: {inp}x{hid}"));
            }
            if architecture_id != NNUE_ARCHITECTURE_ID {
                return Err(format!(
                    "Arquitetura NNUE incompatível: id={architecture_id}"
                ));
            }
            if (qa, qb, scale) != (QA, QB, SCALE) {
                return Err(format!(
                    "Quantização NNUE incompatível: QA={qa}, QB={qb}, SCALE={scale}"
                ));
            }
            if payload_len != NNUE_PAYLOAD_BYTES {
                return Err(format!(
                    "Payload NNUE v3 inválido: {payload_len} bytes, esperado {NNUE_PAYLOAD_BYTES}"
                ));
            }
            if bytes.len() != NNUE_V3_HEADER_BYTES + payload_len {
                return Err(format!("Tamanho .nnue incompatível: {} bytes", bytes.len()));
            }
            let actual_crc = crc32_ieee(&bytes[off..]);
            if actual_crc != expected_crc {
                return Err(format!(
                    "Checksum CRC-32 NNUE inválido: {actual_crc:08x} != {expected_crc:08x}"
                ));
            }
        } else if &bytes[0..8] == NNUE_MAGIC_V2 {
            if bytes.len() != NNUE_V2_HEADER_BYTES + NNUE_PAYLOAD_BYTES {
                return Err(format!(
                    "Tamanho de rede NNUE v2 inválido: {} bytes",
                    bytes.len()
                ));
            }
            let inp = read_u32(&bytes, &mut off)? as usize;
            let hid = read_u32(&bytes, &mut off)? as usize;
            if (inp, hid) != (NNUE_INPUT, NNUE_HIDDEN) {
                return Err(format!("Dimensões NNUE v2 incompatíveis: {inp}x{hid}"));
            }
        } else {
            return Err(
                "Magic .nnue desconhecido (esperado Pipe NNUE v3 ou v2 legado)".to_string(),
            );
        }

        let l1_w = read_i16_vec(&bytes, &mut off, NNUE_INPUT * NNUE_HIDDEN)?;
        let l1_b = read_i16_vec(&bytes, &mut off, NNUE_HIDDEN)?;
        let l2_w = read_i16_vec(&bytes, &mut off, NNUE_HIDDEN * 2)?;
        let l2_b = read_i16_vec(&bytes, &mut off, 1)?[0];
        if off != bytes.len() {
            return Err("Bytes excedentes após o payload NNUE".to_string());
        }
        let incremental_v3 = &bytes[0..8] == NNUE_MAGIC_V3;
        Ok(Self {
            l1_w,
            l1_b,
            l2_w,
            l2_b,
            incremental_v3,
            use_avx2: cpu_has_avx2(),
        })
    }

    #[inline(always)]
    fn evaluate_accumulators(
        &self,
        board: &Board,
        white: &[i32; NNUE_HIDDEN],
        black: &[i32; NNUE_HIDDEN],
    ) -> i32 {
        if self.use_avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                // The flag is set only after runtime AVX2 detection in `load`.
                return unsafe { self.evaluate_accumulators_avx2(board, white, black) };
            }
        }
        self.evaluate_accumulators_scalar(board, white, black)
    }

    #[inline(always)]
    fn evaluate_accumulators_scalar(
        &self,
        board: &Board,
        white: &[i32; NNUE_HIDDEN],
        black: &[i32; NNUE_HIDDEN],
    ) -> i32 {
        let (us, them) = if board.side == Color::White {
            (white, black)
        } else {
            (black, white)
        };
        let mut out: i64 = 0;
        for i in 0..NNUE_HIDDEN {
            let wu = us[i].clamp(0, QA) as i64;
            let wt = them[i].clamp(0, QA) as i64;
            out += wu * wu * self.l2_w[i] as i64;
            out += wt * wt * self.l2_w[NNUE_HIDDEN + i] as i64;
        }
        out /= QA as i64;
        out += self.l2_b as i64;
        out = (out * SCALE as i64) / (QA as i64 * QB as i64);
        out.clamp(-20_000, 20_000) as i32
    }

    /// AVX2 SCReLU/output layer. Products are formed in signed i32 (their
    /// mathematical range fits i32 for clamped activations and i16 weights),
    /// sign-extended to i64, then accumulated without changing truncation.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn evaluate_accumulators_avx2(
        &self,
        board: &Board,
        white: &[i32; NNUE_HIDDEN],
        black: &[i32; NNUE_HIDDEN],
    ) -> i32 {
        use std::arch::x86_64::*;

        let (us, them) = if board.side == Color::White {
            (white, black)
        } else {
            (black, white)
        };
        let mut out = unsafe {
            let zero = _mm256_setzero_si256();
            let max_activation = _mm256_set1_epi32(QA);
            let mut sum_lo = zero;
            let mut sum_hi = zero;

            for i in (0..NNUE_HIDDEN).step_by(8) {
                let us_raw = _mm256_loadu_si256(us.as_ptr().add(i) as *const __m256i);
                let them_raw = _mm256_loadu_si256(them.as_ptr().add(i) as *const __m256i);
                let us_clamped = _mm256_min_epi32(_mm256_max_epi32(us_raw, zero), max_activation);
                let them_clamped =
                    _mm256_min_epi32(_mm256_max_epi32(them_raw, zero), max_activation);
                let us_squared = _mm256_mullo_epi32(us_clamped, us_clamped);
                let them_squared = _mm256_mullo_epi32(them_clamped, them_clamped);

                let us_weights_128 = _mm_loadu_si128(self.l2_w.as_ptr().add(i) as *const __m128i);
                let them_weights_128 =
                    _mm_loadu_si128(self.l2_w.as_ptr().add(NNUE_HIDDEN + i) as *const __m128i);
                let us_weights = _mm256_cvtepi16_epi32(us_weights_128);
                let them_weights = _mm256_cvtepi16_epi32(them_weights_128);
                let us_products = _mm256_mullo_epi32(us_squared, us_weights);
                let them_products = _mm256_mullo_epi32(them_squared, them_weights);

                let us_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(us_products));
                let us_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(us_products, 1));
                let them_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(them_products));
                let them_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(them_products, 1));
                sum_lo = _mm256_add_epi64(sum_lo, _mm256_add_epi64(us_lo, them_lo));
                sum_hi = _mm256_add_epi64(sum_hi, _mm256_add_epi64(us_hi, them_hi));
            }

            let mut lo_lanes = [0i64; 4];
            let mut hi_lanes = [0i64; 4];
            _mm256_storeu_si256(lo_lanes.as_mut_ptr() as *mut __m256i, sum_lo);
            _mm256_storeu_si256(hi_lanes.as_mut_ptr() as *mut __m256i, sum_hi);
            lo_lanes.iter().sum::<i64>() + hi_lanes.iter().sum::<i64>()
        };
        out /= QA as i64;
        out += self.l2_b as i64;
        out = (out * SCALE as i64) / (QA as i64 * QB as i64);
        out.clamp(-20_000, 20_000) as i32
    }

    /// Atualiza acumuladores v3 a partir da posição-pai, aplicando apenas as
    /// diferenças entre bitboards de peças. Em v2, preserva o cálculo legado.
    #[inline]
    pub fn refresh_accumulator(
        &self,
        board: &Board,
        current: &mut NnueAccumulator,
        parent: Option<&NnueAccumulator>,
    ) {
        if !self.incremental_v3 {
            current.valid = false;
            return;
        }

        // Reuse the accumulator already stored at this ply when it is valid.
        // During sibling searches it represents the previously searched branch;
        // applying the delta from that position to the new board is exact and
        // avoids copying both 256-element i32 arrays from the parent at every node.
        let base_pieces = if current.valid {
            current.pieces
        } else if let Some(parent) = parent.filter(|parent| parent.valid) {
            current.white = parent.white;
            current.black = parent.black;
            current.pieces = parent.pieces;
            parent.pieces
        } else {
            // The payload bias is i16, while the v3 accumulators are i32.
            for index in 0..NNUE_HIDDEN {
                let bias = i32::from(self.l1_b[index]);
                current.white[index] = bias;
                current.black[index] = bias;
            }
            current.pieces = [[0; 6]; 2];
            current.pieces
        };

        for color in 0..2 {
            for piece in 0..6 {
                let old = base_pieces[color][piece];
                let now = board.pieces[color][piece];
                let mut removed = old & !now;
                while removed != 0 {
                    let square = pop_lsb(&mut removed) as usize;
                    self.apply_feature_delta(
                        &mut current.white,
                        color * 384 + piece * 64 + square,
                        -1,
                    );
                    self.apply_feature_delta(
                        &mut current.black,
                        (1 - color) * 384 + piece * 64 + (square ^ 56),
                        -1,
                    );
                }
                let mut added = now & !old;
                while added != 0 {
                    let square = pop_lsb(&mut added) as usize;
                    self.apply_feature_delta(
                        &mut current.white,
                        color * 384 + piece * 64 + square,
                        1,
                    );
                    self.apply_feature_delta(
                        &mut current.black,
                        (1 - color) * 384 + piece * 64 + (square ^ 56),
                        1,
                    );
                }
            }
        }
        current.pieces = board.pieces;
        current.valid = true;
    }

    #[inline(always)]
    fn apply_feature_delta(&self, accumulator: &mut [i32; NNUE_HIDDEN], feature: usize, sign: i32) {
        let row = &self.l1_w[feature * NNUE_HIDDEN..(feature + 1) * NNUE_HIDDEN];
        if self.use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                Self::apply_feature_delta_avx2(accumulator, row, sign);
                return;
            }
        }
        Self::apply_feature_delta_scalar(accumulator, row, sign);
    }

    #[inline(always)]
    fn apply_feature_delta_scalar(accumulator: &mut [i32; NNUE_HIDDEN], row: &[i16], sign: i32) {
        for index in 0..NNUE_HIDDEN {
            accumulator[index] += i32::from(row[index]) * sign;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_feature_delta_avx2(
        accumulator: &mut [i32; NNUE_HIDDEN],
        row: &[i16],
        sign: i32,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            for i in (0..NNUE_HIDDEN).step_by(8) {
                let weights_128 = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
                let weights = _mm256_cvtepi16_epi32(weights_128);
                let current = _mm256_loadu_si256(accumulator.as_ptr().add(i) as *const __m256i);
                let updated = if sign > 0 {
                    _mm256_add_epi32(current, weights)
                } else if sign < 0 {
                    _mm256_sub_epi32(current, weights)
                } else {
                    current
                };
                _mm256_storeu_si256(accumulator.as_mut_ptr().add(i) as *mut __m256i, updated);
            }
        }
    }

    #[inline(always)]
    pub fn evaluate_with_accumulator(&self, board: &Board, accumulator: &NnueAccumulator) -> i32 {
        if !self.incremental_v3 || !accumulator.valid {
            return self.evaluate(board);
        }
        self.evaluate_accumulators(board, &accumulator.white, &accumulator.black)
    }

    #[inline(always)]
    pub fn evaluate(&self, board: &Board) -> i32 {
        if self.incremental_v3 {
            let mut accumulator = NnueAccumulator::default();
            self.refresh_accumulator(board, &mut accumulator, None);
            return self.evaluate_with_accumulator(board, &accumulator);
        }

        // Compatibilidade exata com o runtime legado v2: acumuladores i16 saturantes.
        let mut acc_w = [0i16; NNUE_HIDDEN];
        let mut acc_b = [0i16; NNUE_HIDDEN];
        acc_w.copy_from_slice(&self.l1_b);
        acc_b.copy_from_slice(&self.l1_b);
        for color in 0..2 {
            for piece in 0..6 {
                let mut pieces = board.pieces[color][piece];
                while pieces != 0 {
                    let square = pop_lsb(&mut pieces) as usize;
                    let fw = color * 384 + piece * 64 + square;
                    let fb = (1 - color) * 384 + piece * 64 + (square ^ 56);
                    let rw = &self.l1_w[fw * NNUE_HIDDEN..(fw + 1) * NNUE_HIDDEN];
                    let rb = &self.l1_w[fb * NNUE_HIDDEN..(fb + 1) * NNUE_HIDDEN];
                    for i in 0..NNUE_HIDDEN {
                        acc_w[i] = acc_w[i].saturating_add(rw[i]);
                        acc_b[i] = acc_b[i].saturating_add(rb[i]);
                    }
                }
            }
        }
        let (us, them) = if board.side == Color::White {
            (&acc_w, &acc_b)
        } else {
            (&acc_b, &acc_w)
        };
        let mut out: i64 = 0;
        for i in 0..NNUE_HIDDEN {
            let wu = us[i].clamp(0, QA as i16) as i64;
            let wt = them[i].clamp(0, QA as i16) as i64;
            out += wu * wu * self.l2_w[i] as i64;
            out += wt * wt * self.l2_w[NNUE_HIDDEN + i] as i64;
        }
        out /= QA as i64;
        out += self.l2_b as i64;
        out = (out * SCALE as i64) / (QA as i64 * QB as i64);
        out.clamp(-20_000, 20_000) as i32
    }
}

#[cfg(test)]
mod format_tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(label: &str) -> std::path::PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "pipe-nnue-{label}-{}-{stamp}.nnue",
            std::process::id()
        ))
    }

    fn v3_bytes(payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(NNUE_V3_HEADER_BYTES + payload.len());
        bytes.extend_from_slice(NNUE_MAGIC_V3);
        bytes.extend_from_slice(&(NNUE_INPUT as u32).to_le_bytes());
        bytes.extend_from_slice(&(NNUE_HIDDEN as u32).to_le_bytes());
        bytes.extend_from_slice(&NNUE_ARCHITECTURE_ID.to_le_bytes());
        bytes.extend_from_slice(&(QA as u32).to_le_bytes());
        bytes.extend_from_slice(&(QB as u32).to_le_bytes());
        bytes.extend_from_slice(&(SCALE as u32).to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&crc32_ieee(payload).to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn crc32_matches_standard_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn v3_loader_accepts_valid_payload_and_rejects_corruption_or_trailing_bytes() {
        let path = unique_temp_path("valid");
        let payload = vec![0u8; NNUE_PAYLOAD_BYTES];
        fs::write(&path, v3_bytes(&payload)).unwrap();
        assert!(PipeNnue::load(path.to_str().unwrap()).is_ok());

        let mut corrupted = v3_bytes(&payload);
        *corrupted.last_mut().unwrap() = 1;
        fs::write(&path, corrupted).unwrap();
        let error = PipeNnue::load(path.to_str().unwrap()).err().unwrap();
        assert!(error.contains("Checksum"));

        let mut trailing = v3_bytes(&payload);
        trailing.push(0);
        fs::write(&path, trailing).unwrap();
        let error = PipeNnue::load(path.to_str().unwrap()).err().unwrap();
        assert!(error.contains("Tamanho"));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn v3_accumulator_promotes_signed_i16_biases_to_i32() {
        use crate::board::Board;
        use crate::pst::PstTables;
        use crate::zobrist::Zobrist;

        let biases: Vec<i16> = (0..NNUE_HIDDEN)
            .map(|index| match index % 4 {
                0 => i16::MIN,
                1 => -1234,
                2 => 0,
                _ => i16::MAX,
            })
            .collect();
        let net = PipeNnue {
            l1_w: vec![0; NNUE_INPUT * NNUE_HIDDEN],
            l1_b: biases.clone(),
            l2_w: vec![0; NNUE_HIDDEN * 2],
            l2_b: 0,
            incremental_v3: true,
            use_avx2: false,
        };
        let zobrist = Zobrist::new();
        let pst = PstTables::new();
        let board = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1", &zobrist, &pst).unwrap();

        let mut accumulator = NnueAccumulator::default();
        net.refresh_accumulator(&board, &mut accumulator, None);

        let expected: [i32; NNUE_HIDDEN] = std::array::from_fn(|i| i32::from(biases[i]));
        assert_eq!(accumulator.white, expected);
        assert_eq!(accumulator.black, expected);
        assert!(accumulator.valid);
    }

    #[test]
    fn valid_accumulator_can_be_retargeted_without_parent_copy() {
        use crate::board::Board;
        use crate::pst::PstTables;
        use crate::zobrist::Zobrist;

        let net = PipeNnue {
            l1_w: (0..NNUE_INPUT * NNUE_HIDDEN)
                .map(|i| ((i as i32 * 13 % 101) - 50) as i16)
                .collect(),
            l1_b: vec![11; NNUE_HIDDEN],
            l2_w: vec![1; NNUE_HIDDEN * 2],
            l2_b: 0,
            incremental_v3: true,
            use_avx2: false,
        };
        let zobrist = Zobrist::new();
        let pst = PstTables::new();
        let first = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", &zobrist, &pst).unwrap();
        let second = Board::from_fen("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1", &zobrist, &pst).unwrap();

        let mut accumulator = NnueAccumulator::default();
        net.refresh_accumulator(&first, &mut accumulator, None);
        net.refresh_accumulator(&second, &mut accumulator, None);
        assert_eq!(
            net.evaluate_with_accumulator(&second, &accumulator),
            net.evaluate(&second),
            "reusing the ply-local accumulator must match a full rebuild"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_feature_delta_matches_scalar_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<i16> = (0..NNUE_HIDDEN)
            .map(|i| match i % 5 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -12345,
                3 => 23456,
                _ => i as i16 - 128,
            })
            .collect();
        let initial: [i32; NNUE_HIDDEN] =
            std::array::from_fn(|i| (i as i32 * 7919 % 2_000_001) - 1_000_000);
        for sign in [-1, 1] {
            let mut scalar = initial;
            let mut vector = initial;
            PipeNnue::apply_feature_delta_scalar(&mut scalar, &row, sign);
            unsafe { PipeNnue::apply_feature_delta_avx2(&mut vector, &row, sign) };
            assert_eq!(
                vector, scalar,
                "AVX2 feature update differs for sign={sign}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_screlu_output_matches_scalar_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        use crate::board::Board;
        use crate::pst::PstTables;
        use crate::zobrist::Zobrist;

        let net = PipeNnue {
            l1_w: vec![0; NNUE_INPUT * NNUE_HIDDEN],
            l1_b: vec![0; NNUE_HIDDEN],
            l2_w: (0..NNUE_HIDDEN * 2)
                .map(|i| ((i as i32 * 7919 % 65_535) - 32_767) as i16)
                .collect(),
            l2_b: -317,
            incremental_v3: true,
            use_avx2: true,
        };
        let zobrist = Zobrist::new();
        let pst = PstTables::new();
        for fen in [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 b - - 0 1",
        ] {
            let board = Board::from_fen(fen, &zobrist, &pst).unwrap();
            let white: [i32; NNUE_HIDDEN] = std::array::from_fn(|i| {
                ((i as i32 * 104729 % 1801) - 900) * if i % 3 == 0 { -1 } else { 1 }
            });
            let black: [i32; NNUE_HIDDEN] = std::array::from_fn(|i| {
                ((i as i32 * 65537 % 1401) - 700) * if i % 4 == 0 { -1 } else { 1 }
            });
            let scalar = net.evaluate_accumulators_scalar(&board, &white, &black);
            let vector = unsafe { net.evaluate_accumulators_avx2(&board, &white, &black) };
            assert_eq!(
                vector, scalar,
                "AVX2 output differs for side {:?}",
                board.side
            );
        }
    }

    #[test]
    fn incremental_accumulator_matches_full_recalculation_across_legal_moves() {
        use crate::bitboard::AttackTables;
        use crate::board::{Board, STARTPOS_FEN};
        use crate::movegen::generate_pseudo_legal;
        use crate::pst::PstTables;
        use crate::types::MoveList;
        use crate::zobrist::Zobrist;

        let net = PipeNnue {
            l1_w: (0..NNUE_INPUT * NNUE_HIDDEN)
                .map(|i| ((i as i32 * 37 % 41) - 20) as i16)
                .collect(),
            l1_b: vec![32; NNUE_HIDDEN],
            l2_w: (0..NNUE_HIDDEN * 2)
                .map(|i| ((i as i32 * 19 % 31) - 15) as i16)
                .collect(),
            l2_b: 7,
            incremental_v3: true,
            use_avx2: false,
        };
        let zobrist = Zobrist::new();
        let pst = PstTables::new();
        let attacks = AttackTables::new();
        let mut board = Board::from_fen(STARTPOS_FEN, &zobrist, &pst).unwrap();
        let mut stack = vec![NnueAccumulator::default(); 128];
        net.refresh_accumulator(&board, &mut stack[0], None);
        assert_eq!(
            net.evaluate_with_accumulator(&board, &stack[0]),
            net.evaluate(&board)
        );

        let mut rng = 0xC0FFEE1234567890u64;
        let mut ply = 0usize;
        let mut checked = 0usize;
        for _ in 0..2000 {
            let mut list = MoveList::new();
            generate_pseudo_legal(&board, &attacks, &mut list);
            let mut legal = Vec::new();
            for &mv in list.as_slice() {
                if let Some(undo) = board.make_move(mv, &zobrist, &attacks, &pst) {
                    board.unmake_move(mv, undo, &zobrist, &pst);
                    legal.push(mv);
                }
            }
            if legal.is_empty() || ply >= 120 {
                board = Board::from_fen(STARTPOS_FEN, &zobrist, &pst).unwrap();
                ply = 0;
                net.refresh_accumulator(&board, &mut stack[0], None);
                continue;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mv = legal[(rng as usize) % legal.len()];
            let undo = board.make_move(mv, &zobrist, &attacks, &pst).unwrap();
            ply += 1;
            {
                let (before, current_and_after) = stack.split_at_mut(ply);
                net.refresh_accumulator(&board, &mut current_and_after[0], Some(&before[ply - 1]));
            }
            let incremental = net.evaluate_with_accumulator(&board, &stack[ply]);
            let rebuilt = net.evaluate(&board);
            assert_eq!(
                incremental, rebuilt,
                "incremental mismatch at sample {checked}, ply {ply}"
            );
            checked += 1;
            if checked % 7 == 0 {
                board.unmake_move(mv, undo, &zobrist, &pst);
                ply -= 1;
                if ply == 0 {
                    net.refresh_accumulator(&board, &mut stack[0], None);
                } else {
                    let (before, current_and_after) = stack.split_at_mut(ply);
                    net.refresh_accumulator(
                        &board,
                        &mut current_and_after[0],
                        Some(&before[ply - 1]),
                    );
                }
                assert_eq!(
                    net.evaluate_with_accumulator(&board, &stack[ply]),
                    net.evaluate(&board)
                );
            }
        }
        assert!(
            checked >= 1000,
            "test did not visit enough legal positions: {checked}"
        );
    }

    #[test]
    fn v2_loader_requires_exact_legacy_size() {
        let path = unique_temp_path("legacy");
        let mut bytes = Vec::with_capacity(NNUE_V2_HEADER_BYTES + NNUE_PAYLOAD_BYTES);
        bytes.extend_from_slice(NNUE_MAGIC_V2);
        bytes.extend_from_slice(&(NNUE_INPUT as u32).to_le_bytes());
        bytes.extend_from_slice(&(NNUE_HIDDEN as u32).to_le_bytes());
        bytes.resize(NNUE_V2_HEADER_BYTES + NNUE_PAYLOAD_BYTES, 0);
        fs::write(&path, bytes).unwrap();
        assert!(PipeNnue::load(path.to_str().unwrap()).is_ok());
        let _ = fs::remove_file(path);
    }
}
