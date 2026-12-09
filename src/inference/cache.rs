//! Byte-budgeted per-model host context LRU. Never retain million-row move logits.
//! Hashes only narrow lookup candidates: exact Game equality remains authoritative.
use crate::retained_memory::{self, Reservation};
use continugo_rules::{Game, Play};
use std::{
    collections::{HashMap, hash_map::RandomState},
    hash::{BuildHasher, Hash, Hasher},
    sync::Arc,
};

pub(super) struct Context {
    pub resolution: usize,
    pub spatial: Vec<f32>,
    pub cells: Vec<f32>,
    pub ownership: Option<Arc<Vec<f32>>>,
    pub pass: f32,
    pub value: f64,
    pub score: f64,
    pub score_stdev: f64,
    pub geometry: Option<Arc<crate::geometry_proposals::Geometry>>,
}
impl Context {
    fn bytes(&self) -> usize {
        (self.spatial.capacity() + self.cells.capacity()) * size_of::<f32>()
            + self
                .ownership
                .as_ref()
                .map_or(0, |o| o.capacity() * size_of::<f32>())
            + self.geometry.as_ref().map_or(0, |g| g.bytes())
    }
}

struct Entry {
    game: Game,
    context: Arc<Context>,
    hash: u64,
    collision: Option<usize>,
    older: Option<usize>,
    newer: Option<usize>,
    _reservation: Reservation,
}

pub(super) struct ContextCache {
    byte_limit: usize,
    pub bytes: usize,
    hashes: RandomState,
    index: HashMap<u64, usize>,
    // Stable slot indices make LRU updates constant-time, without per-entry
    // linked-list allocations. Metadata grows in chunks and survives clear().
    entries: Vec<Option<Entry>>,
    free: Vec<usize>,
    oldest: Option<usize>,
    newest: Option<usize>,
}
impl ContextCache {
    pub fn new(byte_limit: usize) -> Self {
        Self {
            byte_limit,
            bytes: 0,
            hashes: RandomState::new(),
            index: HashMap::new(),
            entries: Vec::new(),
            free: Vec::new(),
            oldest: None,
            newest: None,
        }
    }
    pub fn len(&self) -> usize {
        self.entries.len() - self.free.len()
    }

    fn hash(&self, game: &Game) -> u64 {
        let mut hash = self.hashes.build_hasher();
        game.board().size().hash(&mut hash);
        // Game equality treats negative zero as equal to positive zero.
        let komi = if game.komi() == 0.0 {
            0
        } else {
            game.komi().to_bits()
        };
        komi.hash(&mut hash);
        game.record().len().hash(&mut hash);
        for play in game.record() {
            (play.color() as u8).hash(&mut hash);
            match play {
                Play::Place(stone) => {
                    0u8.hash(&mut hash);
                    stone.spot.x.hash(&mut hash);
                    stone.spot.y.hash(&mut hash);
                }
                Play::Pass(_) => 1u8.hash(&mut hash),
            }
        }
        hash.finish()
    }
    fn find(&self, game: &Game, hash: u64) -> Option<usize> {
        let mut slot = self.index.get(&hash).copied();
        while let Some(i) = slot {
            let entry = self.entries[i].as_ref().unwrap();
            if entry.game == *game {
                return Some(i);
            }
            slot = entry.collision;
        }
        None
    }
    pub fn contains(&self, game: &Game) -> bool {
        self.byte_limit != 0 && self.find(game, self.hash(game)).is_some()
    }
    pub fn get(&mut self, game: &Game) -> Option<Arc<Context>> {
        if self.byte_limit == 0 {
            return None;
        }
        let slot = self.find(game, self.hash(game))?;
        let context = Arc::clone(&self.entries[slot].as_ref().unwrap().context);
        self.detach(slot);
        self.append(slot);
        Some(context)
    }
    fn detach(&mut self, slot: usize) {
        let entry = self.entries[slot].as_ref().unwrap();
        let (older, newer) = (entry.older, entry.newer);
        if let Some(i) = older {
            self.entries[i].as_mut().unwrap().newer = newer;
        } else {
            self.oldest = newer;
        }
        if let Some(i) = newer {
            self.entries[i].as_mut().unwrap().older = older;
        } else {
            self.newest = older;
        }
    }
    fn append(&mut self, slot: usize) {
        let entry = self.entries[slot].as_mut().unwrap();
        entry.older = self.newest;
        entry.newer = None;
        if let Some(i) = self.newest {
            self.entries[i].as_mut().unwrap().newer = Some(slot);
        } else {
            self.oldest = Some(slot);
        }
        self.newest = Some(slot);
    }
    fn remove(&mut self, slot: usize) {
        self.detach(slot);
        let entry = self.entries[slot].take().unwrap();
        let head = self.index[&entry.hash];
        if head == slot {
            if let Some(next) = entry.collision {
                self.index.insert(entry.hash, next);
            } else {
                self.index.remove(&entry.hash);
            }
        } else {
            let mut i = head;
            loop {
                let other = self.entries[i].as_mut().unwrap();
                if other.collision == Some(slot) {
                    other.collision = entry.collision;
                    break;
                }
                i = other.collision.unwrap();
            }
        }
        self.bytes -= entry.context.bytes();
        self.free.push(slot);
        drop(entry); // Releases shared retained-memory accounting.
    }
    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.free.clear();
        self.oldest = None;
        self.newest = None;
        self.bytes = 0;
    }
    /// Return eviction count. Only bytes bound occupancy; there is no entry cap.
    /// Payload accounting excludes game keys, slab/hash metadata and allocator overhead.
    pub fn insert(&mut self, game: &Game, context: Arc<Context>) -> usize {
        if self.byte_limit == 0 {
            return 0;
        }
        let hash = self.hash(game);
        self.insert_hashed(game, context, hash)
    }
    fn insert_hashed(&mut self, game: &Game, context: Arc<Context>, hash: u64) -> usize {
        let bytes = context.bytes();
        if bytes == 0 || bytes > self.byte_limit || bytes > retained_memory::limit() {
            return 0;
        }
        // A preceding pipeline batch may have inserted the same state already.
        if let Some(slot) = self.find(game, hash) {
            self.remove(slot);
        }
        let mut evictions = 0;
        let reservation = loop {
            if self.bytes <= self.byte_limit - bytes
                && let Some(reservation) = retained_memory::reserve(bytes)
            {
                break reservation;
            }
            if let Some(slot) = self.oldest {
                self.remove(slot);
                evictions += 1;
            } else {
                // An idle buffer pool must not permanently prevent the first
                // cache insertion. This path is only reached under budget pressure.
                crate::buffer_pool::trim_idle();
                match retained_memory::reserve(bytes) {
                    Some(reservation) => break reservation,
                    None => return evictions,
                }
            }
        };
        let slot = self.free.pop().unwrap_or_else(|| {
            if self.entries.len() == self.entries.capacity() {
                self.entries.reserve(1024);
                self.free.reserve(1024);
                self.index.reserve(1024);
            }
            let slot = self.entries.len();
            self.entries.push(None);
            slot
        });
        let collision = self.index.insert(hash, slot);
        self.entries[slot] = Some(Entry {
            game: game.clone(),
            context,
            hash,
            collision,
            older: None,
            newer: None,
            _reservation: reservation,
        });
        self.append(slot);
        self.bytes += bytes;
        evictions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use continugo_rules::{Board, Spot};
    fn context() -> Arc<Context> {
        Arc::new(Context {
            resolution: 2,
            spatial: vec![0.0; 4],
            cells: Vec::new(),
            ownership: None,
            pass: 0.0,
            value: 0.25,
            score: -0.1,
            score_stdev: 0.2,
            geometry: None,
        })
    }
    #[test]
    fn geometry_is_included_in_cache_budget_and_clear_drops_it() {
        use crate::geometry_proposals::{Geometry, GroupGeometry};
        let game = Game::new(Board::new(9).unwrap());
        let mut c = context();
        Arc::get_mut(&mut c).unwrap().geometry = Some(Arc::new(Geometry {
            groups: Vec::<GroupGeometry>::with_capacity(8),
        }));
        let bytes = c.bytes();
        assert!(bytes > 16);
        let mut small = ContextCache::new(bytes - 1);
        small.insert(&game, Arc::clone(&c));
        assert_eq!(small.len(), 0);
        let mut exact = ContextCache::new(bytes);
        exact.insert(&game, c);
        assert_eq!(exact.bytes, bytes);
        exact.clear();
        assert_eq!(exact.bytes, 0);
        assert!(exact.get(&game).is_none());
    }
    #[test]
    fn lru_is_byte_bounded_and_keys_use_the_whole_game() {
        let a = Game::new(Board::new(9).unwrap());
        let b = Game::new(Board::new(13).unwrap());
        let c = a.play(Spot { x: 500, y: 500 }).unwrap();
        let mut cache = ContextCache::new(32);
        cache.insert(&a, context());
        cache.insert(&b, context());
        assert!(cache.get(&a).is_some());
        assert_eq!(cache.insert(&c, context()), 1);
        assert!(cache.get(&b).is_none());
        assert!(cache.get(&a).is_some());
        assert!(cache.get(&c).is_some());
        assert!(cache.get(&a.clone().with_komi(7.0).unwrap()).is_none());
        assert!(cache.get(&a.pass().unwrap()).is_none());
        assert!(cache.get(&a.pass().unwrap().pass().unwrap()).is_none());
        assert_eq!(cache.bytes, 32);
        let mut tiny = ContextCache::new(16);
        tiny.insert(&a, context());
        assert_eq!(tiny.insert(&b, context()), 1);
        assert_eq!(tiny.bytes, 16);
        assert_eq!(tiny.len(), 1);
        let mut off = ContextCache::new(0);
        off.insert(&a, context());
        assert!(off.get(&a).is_none());
        let mut too_small = ContextCache::new(15);
        too_small.insert(&a, context());
        assert_eq!(too_small.len(), 0);
    }
    #[test]
    fn duplicate_insert_replaces_without_duplicate_entries_and_zero_komi_hashes_equal() {
        let a = Game::new(Board::new(9).unwrap());
        let mut cache = ContextCache::new(128);
        cache.insert(&a, context());
        let replacement = context();
        cache.insert(&a, replacement.clone());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes, 16);
        let negative_zero = a.with_komi(-0.0).unwrap();
        assert!(Arc::ptr_eq(
            &cache.get(&negative_zero).unwrap(),
            &replacement
        ));
    }
    #[test]
    fn hash_collisions_preserve_exact_keys_and_survive_removal() {
        let a = Game::new(Board::new(9).unwrap());
        let b = Game::new(Board::new(13).unwrap());
        let c = Game::new(Board::new(19).unwrap());
        let mut cache = ContextCache::new(128);
        for game in [&a, &b, &c] {
            cache.insert_hashed(game, context(), 7);
        }
        let middle = cache.find(&b, 7).unwrap();
        cache.remove(middle);
        assert!(cache.find(&b, 7).is_none());
        assert!(cache.find(&a, 7).is_some());
        cache.remove(cache.find(&c, 7).unwrap());
        assert!(cache.find(&a, 7).is_some());
        cache.remove(cache.find(&a, 7).unwrap());
        assert!(cache.index.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.bytes, 0);
    }
    #[test]
    fn cache_grows_past_old_entry_caps_and_reuses_slots() {
        let mut cache = ContextCache::new(17000 * 16);
        for n in 0..18000 {
            let game = Game::new(Board::new(9).unwrap())
                .with_komi(n as f64)
                .unwrap();
            cache.insert(&game, context());
        }
        assert_eq!(cache.len(), 17000);
        assert_eq!(cache.entries.len(), 17000);
        assert_eq!(cache.bytes, 17000 * 16);
        assert!(
            cache
                .get(&Game::new(Board::new(9).unwrap()).with_komi(999.0).unwrap())
                .is_none()
        );
        assert!(
            cache
                .get(&Game::new(Board::new(9).unwrap()).with_komi(1000.0).unwrap())
                .is_some()
        );
    }
}
