use crate::types::{Move, MATE_BOUND};
use std::sync::atomic::{fence, AtomicU64, AtomicU8, Ordering};

pub const FLAG_NONE: u8 = 0;
pub const FLAG_EXACT: u8 = 1;
pub const FLAG_LOWER: u8 = 2; // Fail high (score >= beta)
pub const FLAG_UPPER: u8 = 3; // Fail low (score <= alpha)

#[derive(Copy, Clone, Default)]
pub struct TTEntry {
    pub best_move: Move,
    pub score: i32,
    pub static_eval: i32,
    pub depth: i32,
    pub flag: u8,
    pub age: u8,
}

#[repr(C)]
struct TTSlot {
    // Even values are stable; odd values mean a writer owns this slot.
    // The sequence protects the key/data pair from multi-writer interleavings.
    sequence: AtomicU64,
    key_xor: AtomicU64,
    data: AtomicU64,
}

/// Tabela de transposição para Lazy SMP, com slots protegidos por sequence lock.
/// Cada slot armazena `(key ^ data, data)`; o contador de sequência serializa
/// writers do mesmo índice e permite que readers rejeitem snapshots rasgados.
/// O caminho não usa mutex e mantém a sincronização local ao slot colidido.
///
/// Layout de `data` (64 bits):
/// - bits  0..16: best_move (u16)
/// - bits 16..32: score (i16)
/// - bits 32..48: static_eval (i16)
/// - bits 48..56: depth (i8)
/// - bits 56..58: flag (2 bits)
/// - bits 58..64: age (6 bits)
pub struct TranspositionTable {
    slots: Vec<TTSlot>,
    mask: usize,
    age: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mut tt = Self {
            slots: Vec::new(),
            mask: 0,
            age: AtomicU8::new(0),
        };
        tt.resize(mb);
        tt
    }

    pub fn resize(&mut self, mb: usize) {
        let bytes = mb.max(1).saturating_mul(1024 * 1024);
        let slot_size = std::mem::size_of::<TTSlot>();
        let requested = (bytes / slot_size).max(1024);
        // The index uses a bit mask, so choose the largest power of two that
        // fits in the requested Hash budget. The previous implementation used
        // `next_power_of_two() >> 1`, which halved even exact powers of two.
        // Rounding upward would exceed the UCI memory budget by as much as 2x.
        let highest_bit = usize::BITS - 1 - requested.leading_zeros();
        let count = (1usize << highest_bit).max(1024);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(TTSlot {
                sequence: AtomicU64::new(0),
                key_xor: AtomicU64::new(0),
                data: AtomicU64::new(0),
            });
        }
        self.slots = slots;
        self.mask = count - 1;
        self.age.store(0, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        // The caller joins all search workers before clearing. Keep the version
        // monotonic instead of resetting every slot to the same 1/2 pair; this
        // avoids an ABA-shaped sequence value if a future caller changes that
        // lifecycle assumption.
        for s in &self.slots {
            s.sequence.fetch_add(1, Ordering::SeqCst);
            s.key_xor.store(0, Ordering::Relaxed);
            s.data.store(0, Ordering::Relaxed);
            s.sequence.fetch_add(1, Ordering::SeqCst);
        }
        self.age.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        let cur = self.age.load(Ordering::Relaxed);
        self.age
            .store(cur.wrapping_add(1) & 0x3F, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn score_to_tt(score: i32, ply: usize) -> i16 {
        if score > MATE_BOUND {
            (score + ply as i32) as i16
        } else if score < -MATE_BOUND {
            (score - ply as i32) as i16
        } else {
            score as i16
        }
    }

    #[inline(always)]
    pub fn score_from_tt(score: i32, ply: usize) -> i32 {
        if score > MATE_BOUND {
            score - ply as i32
        } else if score < -MATE_BOUND {
            score + ply as i32
        } else {
            score
        }
    }

    #[inline(always)]
    fn pack(best_move: Move, score: i16, static_eval: i16, depth: i8, flag: u8, age: u8) -> u64 {
        (best_move.0 as u64)
            | ((score as u16 as u64) << 16)
            | ((static_eval as u16 as u64) << 32)
            | ((depth as u8 as u64) << 48)
            | (((flag & 0x03) as u64) << 56)
            | (((age & 0x3F) as u64) << 58)
    }

    #[inline(always)]
    fn unpack(data: u64) -> TTEntry {
        TTEntry {
            best_move: Move((data & 0xFFFF) as u16),
            score: ((data >> 16) as u16 as i16) as i32,
            static_eval: ((data >> 32) as u16 as i16) as i32,
            depth: ((data >> 48) as u8 as i8) as i32,
            flag: ((data >> 56) & 0x03) as u8,
            age: ((data >> 58) & 0x3F) as u8,
        }
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64) -> Option<TTEntry> {
        let idx = (hash as usize) & self.mask;
        let slot = &self.slots[idx];
        let before = slot.sequence.load(Ordering::SeqCst);
        if before & 1 != 0 {
            return None;
        }
        let data = slot.data.load(Ordering::Relaxed);
        let key_xor = slot.key_xor.load(Ordering::Relaxed);
        // Keep the key/data snapshot between the two sequence observations.
        // Sequentially consistent sequence accesses make any writer that
        // overlaps this read visible as an odd or changed version.
        fence(Ordering::SeqCst);
        let after = slot.sequence.load(Ordering::SeqCst);
        if before != after || after & 1 != 0 || data == 0 || (key_xor ^ data) != hash {
            return None;
        }
        let entry = Self::unpack(data);
        (entry.flag != FLAG_NONE).then_some(entry)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        hash: u64,
        best_move: Move,
        score: i32,
        static_eval: i32,
        depth: i32,
        flag: u8,
        ply: usize,
    ) -> bool {
        let idx = (hash as usize) & self.mask;
        let slot = &self.slots[idx];

        // Serialize only writers that collide on this exact slot. Readers do
        // not wait: they simply miss while a writer owns the slot.
        let mut version = slot.sequence.load(Ordering::Acquire);
        loop {
            if version & 1 != 0 {
                std::hint::spin_loop();
                version = slot.sequence.load(Ordering::Acquire);
                continue;
            }
            match slot.sequence.compare_exchange_weak(
                version,
                version.wrapping_add(1),
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => version = observed,
            }
        }

        // The successful SeqCst CAS publishes the odd sequence before paired
        // data operations; the final SeqCst store commits the complete pair.
        let result = (|| {
            let old_data = slot.data.load(Ordering::Relaxed);
            let old_key_xor = slot.key_xor.load(Ordering::Relaxed);
            let cur_age = self.age.load(Ordering::Relaxed);
            let old_entry = Self::unpack(old_data);
            let empty = old_data == 0 || old_entry.flag == FLAG_NONE;
            let same_key = !empty && (old_key_xor ^ old_data) == hash;
            let d = depth.clamp(-128, 127) as i8;

            // A quiescence result must never displace a positive-depth result,
            // even when the slot collision is for a different key. For the same
            // key, QS may still fill a missing move and refresh static evaluation
            // without changing the stored score, bound, depth or generation.
            if !empty && depth <= 0 && old_entry.depth > 0 {
                if same_key {
                    let keep_move = if old_entry.best_move.is_null() && !best_move.is_null() {
                        best_move
                    } else {
                        old_entry.best_move
                    };
                    let refreshed_eval = static_eval.clamp(-30_000, 30_000) as i16;
                    let refreshed_data = Self::pack(
                        keep_move,
                        old_entry.score as i16,
                        refreshed_eval,
                        old_entry.depth.clamp(-128, 127) as i8,
                        old_entry.flag,
                        old_entry.age,
                    );
                    if refreshed_data != old_data {
                        slot.key_xor.store(hash ^ refreshed_data, Ordering::Relaxed);
                        slot.data.store(refreshed_data, Ordering::Relaxed);
                    }
                }
                return false;
            }

            // Replacement policy:
            // - an empty slot is always usable;
            // - stale entries are reusable regardless of depth;
            // - for the same key, keep the deeper result, except an EXACT bound
            //   may upgrade a non-EXACT bound at equal depth;
            // - for a colliding different key, replace only when the generation
            //   changed or the new search is at least as deep as the stored one.
            let replace = if empty {
                true
            } else if same_key {
                old_entry.age != cur_age
                    || (d as i32) > old_entry.depth
                    || ((d as i32) == old_entry.depth
                        && flag == FLAG_EXACT
                        && old_entry.flag != FLAG_EXACT)
            } else {
                old_entry.age != cur_age || (d as i32) >= old_entry.depth
            };

            let overwrote_deeper = replace && !empty && old_entry.depth > d as i32;
            if replace {
                let keep_move = if same_key && best_move.is_null() {
                    old_entry.best_move
                } else {
                    best_move
                };
                let s = Self::score_to_tt(score, ply);
                let se = static_eval.clamp(-30_000, 30_000) as i16;
                let new_data = Self::pack(keep_move, s, se, d, flag, cur_age);
                slot.key_xor.store(hash ^ new_data, Ordering::Relaxed);
                slot.data.store(new_data, Ordering::Relaxed);
            }
            overwrote_deeper
        })();

        // Publish the complete pair only after both data words are stored.
        slot.sequence
            .store(version.wrapping_add(2), Ordering::SeqCst);
        result
    }

    /// Bytes occupied by the allocated slots (excluding Vec allocator metadata).
    pub fn allocated_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<TTSlot>()
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn hashfull(&self) -> u32 {
        let sample = self.slots.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let cur_age = self.age.load(Ordering::Relaxed);
        let mut used = 0u32;
        for s in &self.slots[..sample] {
            let d = s.data.load(Ordering::Relaxed);
            if d != 0 && ((d >> 58) & 0x3F) as u8 == cur_age && ((d >> 56) & 0x03) != 0 {
                used += 1;
            }
        }
        (used * 1000) / sample as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_table_respects_budget_and_uses_power_of_two_slots() {
        for mb in [1usize, 2, 3, 5, 16, 64, 128] {
            let tt = TranspositionTable::new(mb);
            assert!(tt.slot_count().is_power_of_two());
            assert!(
                tt.allocated_bytes() <= mb * 1024 * 1024,
                "Hash={mb} MiB allocated {} bytes",
                tt.allocated_bytes()
            );
        }
        for mb in [1usize, 2, 4, 8, 16, 32, 64, 128] {
            let tt = TranspositionTable::new(mb);
            assert!(tt.allocated_bytes() <= mb * 1024 * 1024);
            assert!(
                tt.allocated_bytes() > mb * 1024 * 1024 / 2,
                "Hash={mb} MiB should use most of the requested budget"
            );
        }
    }

    #[test]
    fn qsearch_exact_preserves_a_deeper_same_key_entry() {
        let tt = TranspositionTable::new(1);
        let hash = 0x1234_5678_9ABC_DEF0;
        let original_move = Move(0x1234);

        assert!(!tt.store(hash, original_move, 235, 180, 12, FLAG_EXACT, 0,));
        // The protection applies even when a new search has advanced the age.
        tt.new_search();

        let overwrote_deeper = tt.store(hash, Move::NULL, -700, 77, 0, FLAG_EXACT, 0);
        let entry = tt.probe(hash).expect("deep entry must survive qsearch");

        assert!(!overwrote_deeper);
        assert_eq!(entry.depth, 12);
        assert_eq!(entry.flag, FLAG_EXACT);
        assert_eq!(entry.score, 235);
        assert_eq!(entry.best_move, original_move);
        assert_eq!(entry.static_eval, 77, "qsearch may refresh static eval");
        assert_eq!(entry.age, 0);
    }

    #[test]
    fn qsearch_can_fill_a_missing_move_without_weakening_a_deep_entry() {
        let tt = TranspositionTable::new(1);
        let hash = 0x0FED_CBA9_8765_4321;
        let qsearch_move = Move(0x2345);

        tt.store(hash, Move::NULL, 410, 120, 12, FLAG_EXACT, 0);
        let overwrote_deeper = tt.store(hash, qsearch_move, -250, 95, 0, FLAG_EXACT, 0);
        let entry = tt.probe(hash).expect("deep entry must remain present");

        assert!(!overwrote_deeper);
        assert_eq!(entry.depth, 12);
        assert_eq!(entry.flag, FLAG_EXACT);
        assert_eq!(entry.score, 410);
        assert_eq!(entry.best_move, qsearch_move);
        assert_eq!(entry.static_eval, 95);
    }

    #[test]
    fn deeper_same_key_entry_replaces_shallower_entry() {
        let tt = TranspositionTable::new(1);
        let hash = 0xAABB_CCDD_EEFF_0011;

        tt.store(hash, Move(0x1111), 100, 50, 12, FLAG_EXACT, 0);
        let overwrote_deeper = tt.store(hash, Move(0x2222), 240, 70, 14, FLAG_LOWER, 0);
        let entry = tt.probe(hash).expect("updated entry must be present");

        assert!(
            !overwrote_deeper,
            "the new entry is deeper, not an overwrite of deeper data"
        );
        assert_eq!(entry.depth, 14);
        assert_eq!(entry.flag, FLAG_LOWER);
        assert_eq!(entry.score, 240);
        assert_eq!(entry.best_move, Move(0x2222));
    }

    #[test]
    fn different_key_requires_age_change_or_at_least_equal_depth() {
        let tt = TranspositionTable::new(1);
        let hash = 0x1020_3040;
        let colliding_hash = hash + tt.slot_count() as u64;

        tt.store(hash, Move(0x1111), 300, 100, 12, FLAG_EXACT, 0);

        // Same generation and a shallower collision must not evict the entry.
        let overwrote_deeper = tt.store(colliding_hash, Move(0x2222), 10, 5, 2, FLAG_LOWER, 0);
        assert!(!overwrote_deeper);
        assert!(tt.probe(hash).is_some());
        assert!(tt.probe(colliding_hash).is_none());

        // A new generation may reuse that slot even for a shallower new key.
        tt.new_search();
        let overwrote_deeper = tt.store(colliding_hash, Move(0x2222), 10, 5, 2, FLAG_LOWER, 0);
        assert!(overwrote_deeper);
        assert!(tt.probe(hash).is_none());
        let entry = tt
            .probe(colliding_hash)
            .expect("new-generation key must replace");
        assert_eq!(entry.depth, 2);
        assert_eq!(entry.best_move, Move(0x2222));
    }

    #[test]
    fn different_key_with_equal_depth_can_replace_in_the_same_generation() {
        let tt = TranspositionTable::new(1);
        let hash = 0x3344_5566;
        let colliding_hash = hash + tt.slot_count() as u64;

        tt.store(hash, Move(0x1111), 100, 50, 8, FLAG_EXACT, 0);
        let overwrote_deeper = tt.store(colliding_hash, Move(0x2222), 90, 45, 8, FLAG_LOWER, 0);

        assert!(
            !overwrote_deeper,
            "equal-depth replacement is not a deeper overwrite"
        );
        assert!(tt.probe(hash).is_none());
        let entry = tt
            .probe(colliding_hash)
            .expect("equal-depth collision may replace");
        assert_eq!(entry.depth, 8);
        assert_eq!(entry.flag, FLAG_LOWER);
    }

    #[test]
    fn different_key_collision_two_ply_shallower_is_rejected() {
        let tt = TranspositionTable::new(1);
        let hash = 0x4455_6677;
        let colliding_hash = hash + tt.slot_count() as u64;

        tt.store(hash, Move(0x1111), 100, 50, 12, FLAG_EXACT, 0);
        let overwrote_deeper = tt.store(colliding_hash, Move(0x2222), 90, 45, 10, FLAG_LOWER, 0);

        assert!(!overwrote_deeper);
        assert!(tt.probe(hash).is_some(), "the deeper entry must survive");
        assert!(tt.probe(colliding_hash).is_none());
    }

    #[test]
    fn different_key_collision_more_than_two_plies_shallower_is_rejected() {
        let tt = TranspositionTable::new(1);
        let hash = 0x7788_9900;
        let colliding_hash = hash + tt.slot_count() as u64;

        tt.store(hash, Move(0x1111), 100, 50, 12, FLAG_EXACT, 0);
        let overwrote_deeper = tt.store(colliding_hash, Move(0x2222), 90, 45, 9, FLAG_LOWER, 0);

        assert!(!overwrote_deeper);
        assert!(tt.probe(hash).is_some());
        assert!(tt.probe(colliding_hash).is_none());
    }

    #[test]
    fn qsearch_collision_cannot_evict_a_positive_depth_entry() {
        let tt = TranspositionTable::new(1);
        let hash = 0x1234_5678;
        let colliding_hash = hash + tt.slot_count() as u64;

        tt.store(hash, Move(0x1111), 100, 50, 2, FLAG_EXACT, 0);
        let overwrote_deeper = tt.store(colliding_hash, Move(0x2222), 90, 45, 0, FLAG_EXACT, 0);

        assert!(!overwrote_deeper);
        assert!(tt.probe(hash).is_some());
        assert!(tt.probe(colliding_hash).is_none());
    }

    #[test]
    fn shallower_same_key_search_is_rejected_until_the_generation_changes() {
        let tt = TranspositionTable::new(1);
        let hash = 0x8877_6655;

        tt.store(hash, Move(0x1111), 320, 140, 12, FLAG_EXACT, 0);
        // EXACT is not permission to erase a much deeper same-generation entry.
        let overwrote_deeper = tt.store(hash, Move(0x2222), 40, 20, 2, FLAG_EXACT, 0);
        assert!(!overwrote_deeper);
        let entry = tt.probe(hash).expect("same-key deep result must survive");
        assert_eq!(entry.depth, 12);
        assert_eq!(entry.score, 320);
        assert_eq!(entry.flag, FLAG_EXACT);

        tt.new_search();
        let overwrote_deeper = tt.store(hash, Move(0x2222), 40, 20, 2, FLAG_EXACT, 0);
        assert!(overwrote_deeper);
        let entry = tt.probe(hash).expect("new-generation entry must be stored");
        assert_eq!(entry.depth, 2);
        assert_eq!(entry.score, 40);
        assert_eq!(entry.flag, FLAG_EXACT);
    }

    #[test]
    fn same_key_exact_upgrades_a_bound_only_at_the_same_depth() {
        let tt = TranspositionTable::new(1);
        let hash = 0x5566_7788;

        tt.store(hash, Move(0x1111), 25, 10, 8, FLAG_LOWER, 0);
        tt.store(hash, Move(0x2222), 40, 20, 8, FLAG_EXACT, 0);
        let entry = tt.probe(hash).expect("exact upgrade must remain present");

        assert_eq!(entry.depth, 8);
        assert_eq!(entry.flag, FLAG_EXACT);
        assert_eq!(entry.score, 40);
        assert_eq!(entry.best_move, Move(0x2222));
    }

    #[test]
    fn mate_scores_decode_correctly_at_a_different_ply() {
        for stored_ply in [0usize, 1, 2, 7, 31, 63, 100] {
            for probe_ply in [0usize, 1, 4, 19, 80] {
                for score in [
                    MATE_SCORE_TEST,
                    -MATE_SCORE_TEST,
                    28_001,
                    -28_001,
                    1234,
                    -1234,
                ] {
                    let encoded = TranspositionTable::score_to_tt(score, stored_ply) as i32;
                    let decoded = TranspositionTable::score_from_tt(encoded, probe_ply);
                    let expected = if score > MATE_BOUND {
                        score + stored_ply as i32 - probe_ply as i32
                    } else if score < -MATE_BOUND {
                        score - stored_ply as i32 + probe_ply as i32
                    } else {
                        score
                    };
                    assert_eq!(
                        decoded, expected,
                        "score={score}, stored_ply={stored_ply}, probe_ply={probe_ply}"
                    );
                }
            }
        }
    }

    const MATE_SCORE_TEST: i32 = 28_900;
    #[test]
    fn colliding_concurrent_writers_never_publish_mixed_key_data_pairs() {
        use std::sync::Arc;
        use std::thread;

        let tt = Arc::new(TranspositionTable::new(1));
        let hashes: Vec<u64> = (0..8)
            .map(|id| 0x4000_0000_0000_0000u64 | ((id as u64) << 32) | 17)
            .collect();
        assert!(hashes.iter().all(|hash| ((*hash as usize) & tt.mask) == 17));

        let mut writers = Vec::new();
        for (id, hash) in hashes.iter().copied().enumerate() {
            let table = tt.clone();
            writers.push(thread::spawn(move || {
                let score = 100 + id as i32;
                for _ in 0..20_000 {
                    table.store(hash, Move::NULL, score, score, 12, FLAG_EXACT, 0);
                }
            }));
        }

        let reader_table = tt.clone();
        let reader_hashes = hashes.clone();
        let reader = thread::spawn(move || {
            for _ in 0..80_000 {
                for (id, hash) in reader_hashes.iter().copied().enumerate() {
                    if let Some(entry) = reader_table.probe(hash) {
                        let expected = 100 + id as i32;
                        assert_eq!(entry.score, expected);
                        assert_eq!(entry.static_eval, expected);
                    }
                }
            }
        });

        for writer in writers {
            writer.join().expect("TT writer panicked");
        }
        reader.join().expect("TT reader saw a mixed slot snapshot");
    }
}
