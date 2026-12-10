//! Buffer objects of the write-combined and coherent heaps that the CPU
//! writes and the GPU only reads ("uploaded").
//!
//! **The class**, decided at `gbuf_create_resource` 0x14006DC20
//! (`crate::wcheap`): the creation allocated the object's memory, all of it
//! lies in the write-combined heap or in a reservation labelled GPU
//! coherent (`crate::regions`), it has no GPU-write bind (0x80, 0x104,
//! 0x108; a member of a ring made inside `crate::wcheap::object_rings_making`'s
//! functions is judged without its copy-destination bit) and no "the CPU
//! reads this" mark (bit 2 of the GPU's kind).
//! Whether the API makes a resource for it does not enter. A creation on
//! borrowed memory (its memory field set by the caller) starting in one of
//! the two heaps is a candidate by the same rule and two more: the API made
//! no resource for it inside the creation, and no registered buffer or
//! object holds a byte of it (an alias over a live owner); registered at
//! the return, its release is seen at `gbuf_release` 0x144FAFDB0, which
//! names it (`gbuf_release_parts` is passed only memory a buffer owned).
//!
//! **What is done with it.** The object is registered once
//! (`crate::shadow`): by the API's creation inside the title's call when
//! there is one, else at the call's return with count x stride. Its host
//! copy is made at its first use (a bind, view or copy that finds it by
//! address), in the card's memory, shaped as the copy of memory the GPU
//! owns, and title memory's bytes go up to it ahead of the next
//! submission; the whole object goes up again at each close of a write
//! lock on it (`tex_unlock` at entry, mode other than read), seen opened or
//! not. Nothing asks the write watch, refreshes, snapshots, compares or
//! writes back for it. Its range is not the GPU's: title memory stays the
//! truth, for the title and for the layer's own readers of it. A list
//! that reads it while a write lock on it is open is noted
//! (`crate::host::HostList::note_open_use`), and the object's bytes as
//! they are then go up ahead of that list's submission. A table's entry of
//! its copy is asked at the list's first take of it and again after any
//! write lock on an object opens ([`opened`]): a read under an open lock
//! follows an ask made while that lock was open. Its release
//! (`gbuf_release_parts` at entry) takes its entry out however it was
//! registered; lists and waiting uploads keep its copy.
//!
//! **Leaving the class** ([`Leave`]): a read lock on it, shader writes a
//! list declares on its copy, a copy of the title's into it, a write of the
//! layer's into its title memory. The object is mirrored from then on: its
//! entry gets a mirrored copy at the next lookup (`crate::shadow::lookup`).
//! What the operation that found it wrote into the uploaded copy is in
//! neither title memory nor that mirrored copy.
//!
//! **Counts** ([`report`], diagnostics builds): objects alive and the card's
//! memory their copies hold, creations by heap, candidates left out by
//! reason, uploads, objects that left by reason (each said once per reason
//! and creation chain), the miss count (asks in the two heaps that find no
//! registered object, by who asked and what the address is), the open-lock
//! count (lists that used an object while a write lock on it was open, and
//! of them those submitted with it still open) and, in diagnostics builds,
//! the check: a hash of each object's
//! title bytes at each event, taken again where no write lock is open; a
//! difference is a write with no event.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}, fence};
use std::sync::{Arc, RwLock};

/// Every creation seen in the two heaps and the misses named by them.
#[cfg(feature = "diagnostics")]
pub(crate) mod seen;
/// The open-lock diagnostic of the two rings locked across the render frame.
#[cfg(feature = "diagnostics")]
pub(crate) mod rings;

/// The heap an object of the class lies in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum Heap {
    WcHeap = 0,
    Coherent = 1,
}

/// Why a candidate (a creation that allocated its memory, or one on
/// borrowed memory in the two heaps) is not in the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Out {
    /// A GPU-write bind (0x80, 0x104, 0x108).
    GpuWrite = 0,
    /// Marked "the CPU reads this" (a readback ring).
    Readback = 1,
    /// Memory outside the two heaps, or partly outside.
    Elsewhere = 2,
    /// Borrowed memory another registered buffer or object holds (an
    /// alias: the bytes are that one's, its events say when they change).
    Over = 3,
    /// Borrowed memory the API made a resource for inside the creation
    /// (registered as a mirrored buffer, as before).
    Api = 4,
    /// A readback object (`crate::copyback::readbacks`): the readback mark
    /// and a GPU-write bind, the GPU's from its creation.
    ReadbackObject = 5,
}

const OUTS: usize = 6;

#[cfg(feature = "diagnostics")]
const OUT_WORDS: [&str; OUTS] = [
    "a GPU-write bind",
    "the readback mark",
    "memory partly outside the two heaps",
    "over memory another registered buffer holds",
    "an API resource made for it",
    "a readback object (the GPU's, copied back behind its writers)",
];

/// Why an object left the class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Leave {
    /// A read lock on it (the CPU reads GPU output there).
    ReadLock = 1,
    /// A list declares shader writes to its copy.
    ShaderWrites = 2,
    /// A copy of the title's (buffer copy, read back) names it as the
    /// destination, or a bottom-of-pipe write lands in it.
    CopyDest = 3,
    /// A write of the layer's into its title memory (a copy-back of a
    /// mirrored copy over it, a title copy done in title memory).
    LayerWrite = 4,
    /// A GPU-readable allocation is kept in host memory to respect the VRAM budget.
    RamPlacement = 5,
}

const LEAVES: usize = 5;
static DEPARTURES: AtomicBool = AtomicBool::new(false);

pub(crate) fn has_departures() -> bool { DEPARTURES.load(Acquire) }

#[cfg(feature = "diagnostics")]
const LEAVE_WORDS: [&str; LEAVES] = [
    "a read lock",
    "shader writes declared",
    "a copy's destination",
    "a write of the layer's",
    "VRAM budget or allocation fallback",
];

/// A buffer object of the class (or one that left it).
pub(crate) struct Object {
    pub(crate) start: usize,
    pub(crate) len: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    mem_flags: u16,
    heap: Heap,
    /// 0 while in the class, else the [`Leave`] it left by.
    left: AtomicU8,
    /// Write locks open on it now.
    open: AtomicU32,
    /// Lock openings, closes and uploads so far (the check's generation).
    events: AtomicU64,
    /// GPU backing generation, advanced only under the shadow table lock.
    generation: AtomicU64,
    /// Registered by the API's creation inside the title's call.
    by_api: bool,
    /// Its memory is the caller's (the creation's memory field), not
    /// allocated by the creation: its release is seen at `gbuf_release`,
    /// which names it, not at `gbuf_release_parts`.
    borrowed: bool,
    /// Its copy was made (its first use).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    used: AtomicBool,
    /// The title's frames above the creation.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
    /// The check's hash of its title bytes and the events it was taken at;
    /// `None` inside when its bytes could not be read.
    #[cfg(feature = "diagnostics")]
    check: std::sync::Mutex<Option<(u64, Option<Vec<Option<u64>>>)>>,
}

impl Object {
    /// A new object over `[start, start + len)` of `heap`, with the
    /// creator's bind and mem_flags; `by_api`: the API's creation inside
    /// the title's call registers it; `borrowed`: its memory is the
    /// caller's.
    pub(crate) fn new(
        start: usize,
        len: usize,
        bind: u16,
        mem_flags: u16,
        heap: Heap,
        by_api: bool,
        borrowed: bool,
    ) -> Arc<Object> {
        Arc::new(Object {
            start,
            len,
            bind,
            mem_flags,
            heap,
            left: AtomicU8::new(0),
            open: AtomicU32::new(0),
            events: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            by_api,
            borrowed,
            used: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            chain: crate::writers::title_chain(),
            #[cfg(feature = "diagnostics")]
            check: std::sync::Mutex::new(None),
        })
    }

    /// Whether it is in the class still.
    pub(crate) fn in_class(&self) -> bool {
        self.left.load(Relaxed) == 0
    }

    /// Whether a write lock on it is open now.
    pub(crate) fn lock_open(&self) -> bool {
        self.open.load(Acquire) > 0
    }

    /// Borrowed allocations may have untracked aliases. Never migrate
    /// their physical backing using only this object's access history.
    pub(crate) fn rebuildable(&self) -> bool {
        !self.borrowed && !self.lock_open()
    }

    pub(crate) fn ram_placement(&self) -> bool {
        self.left.load(Acquire) == Leave::RamPlacement as u8
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Acquire)
    }

    /// Only a complete, exclusive write-discard on an owned buffer may
    /// replace its GPU allocation. Borrowed aliases must keep their backing.
    pub(crate) fn can_discard(&self, address: usize, len: usize) -> bool {
        !self.borrowed && self.in_class() && self.open.load(Acquire) == 1
            && address == self.start && len == self.len && len != 0
    }

    pub(crate) fn advance_generation(&self) {
        self.generation.fetch_add(1, Release);
    }

    /// It leaves the class for `why` (the first reason only): counted, said
    /// once per reason and creation chain, and the staged views over it are
    /// made again at their next use (`crate::descriptor::stage`), whose
    /// lookup gives them its mirrored copy.
    pub(crate) fn leave(&self, why: Leave) {
        // The transition is permanent. Avoid a locked RMW on repeated declarations
        // from stale views; the CAS still arbitrates concurrent first departures.
        if self.left.load(Relaxed) != 0 {
            return;
        }
        if self.left.compare_exchange(0, why as u8, Relaxed, Relaxed).is_err() {
            return;
        }
        DEPARTURES.store(true, Release);
        add(LEFT + why as usize - 1, 1);
        #[cfg(feature = "diagnostics")]
        {
            // Correlate actual violations of the uploaded policy with the
            // original allocator fields. Count only the first departure.
            static EVENTS: [AtomicU64; 16 * LEAVES] = [const { AtomicU64::new(0) }; 16 * LEAVES];
            static BYTES: [AtomicU64; 16 * LEAVES] = [const { AtomicU64::new(0) }; 16 * LEAVES];
            let cpu_kind = usize::from(self.mem_flags & 3);
            let gpu_kind = usize::from((self.mem_flags >> 3) & 3);
            let reason = why as usize - 1;
            let index = (gpu_kind * 4 + cpu_kind) * LEAVES + reason;
            if reason < LEAVES {
                let bytes = BYTES[index].fetch_add(self.len as u64, Relaxed).wrapping_add(self.len as u64);
                let count = EVENTS[index].fetch_add(1, Relaxed).wrapping_add(1);
                if count.is_power_of_two() {
                    tracing::debug!(cpu_kind, gpu_kind, reason, bind = self.bind,
                        count, bytes, "RAGE allocation policy departure");
                }
            }
        }

        crate::descriptor::stage::changed(self.start as u64, (self.start + self.len) as u64);
        #[cfg(feature = "diagnostics")]
        {
            static SAID: std::sync::Mutex<Vec<(u8, [u64; crate::writers::DEPTH])>> = std::sync::Mutex::new(Vec::new());
            let first = {
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                let key = (why as u8, self.chain);
                let first = !said.contains(&key);
                if first {
                    said.push(key);
                }
                first
            };
            if first {
                tracing::warn!(
                    address = format_args!("{:#x}", self.start),
                    size = self.len,
                    bind = format_args!("{:#x}", self.bind),
                    mem_flags = format_args!("{:#x}", self.mem_flags),
                    heap = ?self.heap,
                    used = self.used.load(Relaxed),
                    created_by = crate::writers::chain_text(&self.chain),
                    "buffer objects: an object left the class ({}), mirrored from now on (said once per reason and \
                     creation chain; counted)",
                    LEAVE_WORDS[why as usize - 1]
                );
            }
        }
    }

    /// Diagnostics: why it left the class, in words (`None`: in it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn left_words(&self) -> Option<&'static str> {
        let why = self.left.load(Relaxed);
        (why != 0).then(|| LEAVE_WORDS[why as usize - 1])
    }

    /// Diagnostics: the title's frames above its creation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn chain(&self) -> [u64; crate::writers::DEPTH] {
        self.chain
    }

    /// Its copy is made: the first use.
    pub(crate) fn first_use(&self) {
        self.used.store(true, Relaxed);
    }
}

#[derive(Clone, Copy, Debug)]
struct HeapBounds {
    count: usize,
    min: usize,
    max: usize,
}

impl HeapBounds {
    const EMPTY: Self = Self {
        count: 0,
        min: usize::MAX,
        max: 0,
    };
}

/// The objects by start (they do not overlap), paired with per-heap live
/// counts and `[min, max)` bounds maintained in O(1) amortized.
struct ObjectsTable {
    map: BTreeMap<usize, Arc<Object>>,
    heaps: [HeapBounds; 2],
    /// Reused keys from range removals and replacements.
    meeting_scratch: Vec<usize>,
    #[cfg(test)]
    boundary_rescans: usize,
}

impl ObjectsTable {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            heaps: [HeapBounds::EMPTY; 2],
            meeting_scratch: Vec::new(),
            #[cfg(test)]
            boundary_rescans: 0,
        }
    }

    /// Updates per-heap bounds incrementally after removing `removed` from
    /// `self.map`. Only rescans a heap's `min` or `max` when an extreme
    /// boundary object of that heap was actually removed (at most 2/N of
    /// removals).
    fn note_removed(&mut self, removed: &[Arc<Object>]) {
        let mut need_min = [false; 2];
        let mut need_max = [false; 2];
        for gone in removed {
            let hi = gone.heap as usize;
            let h = &mut self.heaps[hi];
            h.count -= 1;
            if h.count == 0 {
                *h = HeapBounds::EMPTY;
                need_min[hi] = false;
                need_max[hi] = false;
            } else {
                if gone.start == h.min {
                    need_min[hi] = true;
                }
                if gone.start.saturating_add(gone.len) == h.max {
                    need_max[hi] = true;
                }
            }
        }
        // Objects do not overlap, so starts and ends are monotonically
        // non-decreasing in `BTreeMap` key order.
        for heap in [Heap::WcHeap, Heap::Coherent] {
            let hi = heap as usize;
            if self.heaps[hi].count == 0 {
                continue;
            }
            if need_min[hi] {
                #[cfg(test)]
                {
                    self.boundary_rescans += 1;
                }
                self.heaps[hi].min = self
                    .map
                    .values()
                    .find(|o| o.heap == heap)
                    .map_or(usize::MAX, |o| o.start);
            }
            if need_max[hi] {
                #[cfg(test)]
                {
                    self.boundary_rescans += 1;
                }
                self.heaps[hi].max = self
                    .map
                    .values()
                    .rev()
                    .find(|o| o.heap == heap)
                    .map_or(0, |o| o.start.saturating_add(o.len));
            }
        }
    }

    fn insert_replacing(&mut self, object: &Arc<Object>) -> (Vec<Arc<Object>>, bool) {
        let end = object.start.saturating_add(object.len);
        let mut over = std::mem::take(&mut self.meeting_scratch);
        over.clear();
        over.extend(
            meeting(&self.map, object.start, end)
                .filter(|o| !Arc::ptr_eq(o, object))
                .map(|o| o.start),
        );
        let stale: Vec<Arc<Object>> = over.drain(..).filter_map(|s| self.map.remove(&s)).collect();
        self.meeting_scratch = over;
        if !stale.is_empty() {
            self.note_removed(&stale);
        }
        let prev = self.map.insert(object.start, object.clone());
        let changed = match prev {
            Some(prev) if Arc::ptr_eq(&prev, object) => !stale.is_empty(),
            Some(prev) => {
                self.note_removed(std::slice::from_ref(&prev));
                let h = &mut self.heaps[object.heap as usize];
                h.count += 1;
                h.min = h.min.min(object.start);
                h.max = h.max.max(end);
                true
            }
            None => {
                let h = &mut self.heaps[object.heap as usize];
                h.count += 1;
                h.min = h.min.min(object.start);
                h.max = h.max.max(end);
                true
            }
        };
        (stale, changed)
    }

    fn insert_if_disjoint(&mut self, object: &Arc<Object>) -> bool {
        let end = object.start.saturating_add(object.len);
        // A zero-length entry does not overlap bytes but its exact key
        // still belongs to the table. Never replace it and double-count bounds.
        if self.map.contains_key(&object.start)
            || meeting(&self.map, object.start, end).next().is_some() {
            return false;
        }
        self.map.insert(object.start, object.clone());
        let h = &mut self.heaps[object.heap as usize];
        h.count += 1;
        h.min = h.min.min(object.start);
        h.max = h.max.max(end);
        true
    }

    fn remove_key(&mut self, start: usize, want_borrowed: bool) -> Option<Arc<Object>> {
        if self.map.get(&start).is_none_or(|o| o.borrowed != want_borrowed) {
            return None;
        }
        let gone = self.map.remove(&start)?;
        self.note_removed(std::slice::from_ref(&gone));
        Some(gone)
    }

    fn remove_meeting(&mut self, start: usize, end: usize) -> Vec<Arc<Object>> {
        let mut over = std::mem::take(&mut self.meeting_scratch);
        over.clear();
        over.extend(meeting(&self.map, start, end).map(|o| o.start));
        if over.is_empty() {
            self.meeting_scratch = over;
            return Vec::new();
        }
        let stale: Vec<Arc<Object>> = over.drain(..).filter_map(|s| self.map.remove(&s)).collect();
        self.meeting_scratch = over;
        self.note_removed(&stale);
        stale
    }
}

/// Cache-line-aligned seqlock summary of per-heap live bounds in [`ObjectsTable`].
///
/// Writers serialize under `ObjectIndex::table.write()`. Readers check both
/// heaps' live `[min, max)` spans with zero locks and zero atomic RMWs,
/// rejecting addresses in the graphics heap, alias pool, streaming arena, and
/// inter-heap gaps before ever touching `RwLock::read()`.
#[repr(align(64))]
struct ObjectsFast {
    seq: AtomicU64,
    wc_count: AtomicUsize,
    wc_min: AtomicUsize,
    wc_max: AtomicUsize,
    coh_count: AtomicUsize,
    coh_min: AtomicUsize,
    coh_max: AtomicUsize,
}

impl ObjectsFast {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            wc_count: AtomicUsize::new(0),
            wc_min: AtomicUsize::new(usize::MAX),
            wc_max: AtomicUsize::new(0),
            coh_count: AtomicUsize::new(0),
            coh_min: AtomicUsize::new(usize::MAX),
            coh_max: AtomicUsize::new(0),
        }
    }

    /// Publishes `table.heaps` under the seqlock writer protocol (C++11
    /// `[atomics.fences]` / Boehm 2012 §4). Caller MUST serialize writers
    /// via `ObjectIndex::table.write()`.
    ///
    /// Writer ordering:
    /// 1. Store odd `seq` (`Relaxed`) to mark an in-progress update.
    /// 2. `fence(Release)` so the odd `seq` store cannot sink past the payload
    ///    stores and pairs with both the reader's `Acquire` payload loads and
    ///    the reader's `fence(Acquire)`.
    /// 3. Store the 6 bounds fields (`Relaxed`).
    /// 4. Store even `seq` (`Release`) to publish the completed snapshot.
    fn publish(&self, table: &ObjectsTable) {
        let s = self.seq.load(Relaxed);
        debug_assert_eq!(s & 1, 0);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        let [wc, coh] = table.heaps;
        self.wc_count.store(wc.count, Relaxed);
        self.wc_min.store(wc.min, Relaxed);
        self.wc_max.store(wc.max, Relaxed);
        self.coh_count.store(coh.count, Relaxed);
        self.coh_min.store(coh.min, Relaxed);
        self.coh_max.store(coh.max, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Reads a consistent bounds snapshot, or returns `None` if a concurrent
    /// publish is observed so the caller falls back to `table.read()`.
    ///
    /// Reader ordering:
    /// 1. `s1 = seq.load(Acquire)` synchronizes with the writer's even
    ///    `seq.store(..., Release)` so all stores from generation `<= s1`
    ///    happen-before step 2. Bail if `s1` is odd.
    /// 2. Load each of the 6 bounds fields with `Acquire`. An `Acquire` load
    ///    orders subsequent accesses (including step 4's `seq` re-check) after
    ///    itself AND synchronizes directly with `publish`'s `fence(Release)`
    ///    (C++11 `[atomics.fences]`), so observing any field from a newer
    ///    generation `> s1` guarantees the writer's odd `seq` store
    ///    happens-before step 4, forcing `s2 != s1`.
    /// 3. `fence(Acquire)` before `seq.load(Acquire)` preserves the matching
    ///    fence-to-fence edge as well. On x86_64 all `Acquire` loads and
    ///    `fence(Acquire)` compile to plain `mov` instructions with no barriers.
    #[inline]
    fn snapshot(&self) -> Option<[HeapBounds; 2]> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let wc = HeapBounds {
            count: self.wc_count.load(Acquire),
            min: self.wc_min.load(Acquire),
            max: self.wc_max.load(Acquire),
        };
        let coh = HeapBounds {
            count: self.coh_count.load(Acquire),
            min: self.coh_min.load(Acquire),
            max: self.coh_max.load(Acquire),
        };
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some([wc, coh])
    }
}

struct ObjectIndex {
    table: RwLock<ObjectsTable>,
    fast: ObjectsFast,
}

impl ObjectIndex {
    const fn new() -> Self {
        Self {
            table: RwLock::new(ObjectsTable::new()),
            fast: ObjectsFast::new(),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, ObjectsTable> {
        self.table.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, ObjectsTable> {
        self.table.write().unwrap_or_else(|e| e.into_inner())
    }

    /// True if a registered object could exist with exact start key `start`
    /// (conservatively true during a concurrent write).
    #[inline]
    fn may_hold_key(&self, start: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min <= start && start <= wc.max)
            || (coh.count > 0 && coh.min <= start && start <= coh.max)
    }

    /// True if a registered object could hold byte `address`.
    #[inline]
    fn may_hold_addr(&self, address: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min <= address && address < wc.max)
            || (coh.count > 0 && coh.min <= address && address < coh.max)
    }

    /// True if a registered object could contain all of `[at, end)`.
    #[inline]
    fn may_contain(&self, at: usize, end: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min <= at && at < wc.max && end <= wc.max)
            || (coh.count > 0 && coh.min <= at && at < coh.max && end <= coh.max)
    }

    /// True if a registered object could share a byte with `[at, end)`.
    #[inline]
    fn may_meet(&self, at: usize, end: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min < end && at < wc.max)
            || (coh.count > 0 && coh.min < end && at < coh.max)
    }

    fn insert_replacing(&self, object: &Arc<Object>) -> Vec<Arc<Object>> {
        let mut table = self.write();
        let (stale, changed) = table.insert_replacing(object);
        if changed {
            self.fast.publish(&table);
        }
        stale
    }

    fn insert_borrowed(&self, object: &Arc<Object>) -> bool {
        let mut table = self.write();
        if !table.insert_if_disjoint(object) {
            return false;
        }
        self.fast.publish(&table);
        true
    }

    fn allocated_over(&self, start: usize, len: usize) -> Vec<Arc<Object>> {
        if len == 0 {
            return Vec::new();
        }
        let end = start.saturating_add(len);
        if !self.may_meet(start, end) {
            return Vec::new();
        }
        if meeting(&self.read().map, start, end).next().is_none() {
            return Vec::new();
        }
        let mut table = self.write();
        let stale = table.remove_meeting(start, end);
        if !stale.is_empty() {
            self.fast.publish(&table);
        }
        stale
    }

    fn remove_key(&self, start: usize, want_borrowed: bool) -> Option<Arc<Object>> {
        if !self.may_hold_key(start) {
            return None;
        }
        if !self.read().map.get(&start).is_some_and(|o| o.borrowed == want_borrowed) {
            return None;
        }
        let mut table = self.write();
        let gone = table.remove_key(start, want_borrowed)?;
        self.fast.publish(&table);
        Some(gone)
    }

    #[inline]
    fn meets(&self, start: usize, len: usize) -> bool {
        let end = start.saturating_add(len.max(1));
        self.may_meet(start, end) && meeting(&self.read().map, start, end).next().is_some()
    }

    #[inline]
    fn at(&self, start: usize) -> Option<Arc<Object>> {
        if !self.may_hold_key(start) {
            return None;
        }
        self.read().map.get(&start).cloned()
    }

    #[inline]
    fn holding(&self, address: usize) -> Option<Arc<Object>> {
        if !self.may_hold_addr(address) {
            return None;
        }
        let table = self.read();
        table
            .map
            .range(..=address)
            .rev()
            .map(|(_, o)| o)
            .find(|o| o.len != 0)
            .filter(|o| address < o.start.saturating_add(o.len))
            .cloned()
    }

    #[inline]
    fn in_one(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if !self.may_contain(at, end) {
            return false;
        }
        let table = self.read();
        table
            .map
            .range(..=at)
            .rev()
            .map(|(_, o)| o)
            .find(|o| o.len != 0)
            .is_some_and(|o| {
                let obj_end = o.start.saturating_add(o.len);
                at < obj_end && o.in_class() && end <= obj_end
            })
    }

    fn leave_over(&self, at: usize, len: usize, why: Leave) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if !self.may_meet(at, end) {
            return;
        }
        let mut first: Option<Arc<Object>> = None;
        let mut rest: Vec<Arc<Object>> = Vec::new();
        {
            let table = self.read();
            for o in meeting(&table.map, at, end).filter(|o| o.in_class()) {
                if first.is_none() {
                    first = Some(o.clone());
                } else {
                    rest.push(o.clone());
                }
            }
        }
        if let Some(o) = first {
            o.leave(why);
            for o in rest {
                o.leave(why);
            }
        }
    }
}

/// The objects by start; they do not overlap.
static OBJECTS: ObjectIndex = ObjectIndex::new();
/// Whether any object was registered (asked first by the hot paths).
static ANY: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "diagnostics")]
fn objects() -> std::sync::RwLockReadGuard<'static, ObjectsTable> {
    OBJECTS.read()
}

/// Whether any object was registered.
#[inline]
pub(crate) fn any() -> bool {
    ANY.load(Relaxed)
}

/// Another title buffer is registered over `[start, start + len)`, which
/// an object of the class's entry covers: two entries answer for its bytes
/// (counted, must be 0; said once).
pub(crate) fn registered_over(start: usize, len: usize) {
    if EVER[OVERLAID].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            len,
            "buffer objects: another buffer was registered over an object of the class, whose copy is not its own \
             (said once; counted)"
        );
    }
}

/// The objects of `map` sharing a byte with `[at, end)`.
fn meeting(map: &BTreeMap<usize, Arc<Object>>, at: usize, end: usize) -> impl Iterator<Item = &Arc<Object>> {
    // Empty registrations are not byte owners, but may be interspersed
    // with live objects. Skip them before deciding whether to stop.
    map.range(..end)
        .rev()
        .filter(|(_, o)| o.len != 0)
        .take_while(move |(_, o)| o.start.saturating_add(o.len) > at)
        .filter(move |_| at < end)
        .map(|(_, o)| o)
}

/// The class's rule for a creation that allocated `[start, start + len)`
/// with these bind flags and mem_flags: the heap it lies in, or why it is
/// left out.
pub(crate) fn decide(bind: u16, mem_flags: u16, start: usize, len: usize) -> Result<Heap, Out> {
    // RAGE passes these two fields independently to xmem_alloc_gpu_memory.
    // Record the raw combination, not an assumed CPU/GPU ownership class.
    // Diagnostics only: normal builds keep the existing placement policy.
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::AtomicU64;
        static COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
        static BYTES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
        let cpu_kind = usize::from(mem_flags & 3);
        let gpu_kind = usize::from((mem_flags >> 3) & 3);
        let index = gpu_kind * 4 + cpu_kind;
        let bytes = BYTES[index].fetch_add(len as u64, Relaxed).wrapping_add(len as u64);
        let count = COUNTS[index].fetch_add(1, Relaxed).wrapping_add(1);
        if count.is_power_of_two() {
            tracing::debug!(cpu_kind, gpu_kind, bind, mem_flags, count, bytes,
                "RAGE buffer allocation attribute sample");
        }
    }
    let attrs = crate::wcheap::Attributes::new(bind, mem_flags);
    if attrs.gpu_write() {
        return Err(Out::GpuWrite);
    }
    if attrs.readback() {
        return Err(Out::Readback);
    }
    if crate::regions::in_wc_heap(start, len) {
        Ok(Heap::WcHeap)
    } else if crate::regions::in_coherent(start, len) {
        Ok(Heap::Coherent)
    } else {
        Err(Out::Elsewhere)
    }
}

/// A candidate of the class was left out for `why` (counted).
pub(crate) fn left_out(why: Out) {
    add(OUT + why as usize, 1);
}

/// The title's creation of `object` returned true: it is in the registry
/// from now on, in place of any other object over its bytes (one whose
/// release was not seen: counted, must be 0), which are returned for the
/// caller to let their entries go. The check takes its first hash.
pub(crate) fn created(object: &Arc<Object>) -> Vec<Arc<Object>> {
    let stale = OBJECTS.insert_replacing(object);
    ANY.store(true, Release);
    add(CREATED + object.heap as usize, 1);
    add(CREATED_BYTES + object.heap as usize, object.len as u64);
    add(if object.by_api { BY_API } else { AT_RETURN }, 1);
    add(STALE, stale.len() as u64);
    // (An object used inside its creation keeps the hash of what went up.)
    #[cfg(feature = "diagnostics")]
    if !object.used.load(Relaxed) {
        check::now(object);
    }
    stale
}

/// Another creation that allocated `[start, start + len)` and is not of the
/// class: objects still registered over it (releases not seen) are taken
/// out (counted with [`created`]'s) and returned.
pub(crate) fn allocated_over(start: usize, len: usize) -> Vec<Arc<Object>> {
    let stale = OBJECTS.allocated_over(start, len);
    if !stale.is_empty() {
        add(STALE, stale.len() as u64);
    }
    stale
}

/// Whether a registered object, in the class or not, shares a byte with
/// `[start, start + len)`.
#[inline]
pub(crate) fn meets(start: usize, len: usize) -> bool {
    OBJECTS.meets(start, len)
}

/// The title's creation of `object` on borrowed memory returned true: it is
/// in the registry from now on, unless another object holds a byte of its
/// memory (false: nothing is let go, the memory has a live owner). The
/// check takes its first hash.
pub(crate) fn created_borrowed(object: &Arc<Object>) -> bool {
    if !OBJECTS.insert_borrowed(object) {
        return false;
    }
    ANY.store(true, Release);
    add(BORROWED_IN + object.heap as usize, 1);
    add(BORROWED_IN_BYTES + object.heap as usize, object.len as u64);
    #[cfg(feature = "diagnostics")]
    check::now(object);
    true
}

/// A creation on borrowed memory in the two heaps was left out for `why`
/// (counted).
pub(crate) fn borrowed_out(why: Out) {
    add(BORROWED_OUT + why as usize, 1);
}

/// The release of the object at `start` (`gbuf_release_parts`, memory the
/// buffer owned): out of the registry (returned). An object on borrowed
/// memory there stays (its own release is [`released_borrowed`]).
pub(crate) fn released(start: usize) -> Option<Arc<Object>> {
    let gone = OBJECTS.remove_key(start, false)?;
    add(RELEASED, 1);
    Some(gone)
}

/// The release of a buffer on borrowed memory at `start` (`gbuf_release`):
/// the object on borrowed memory there, if any, out of the registry
/// (returned).
pub(crate) fn released_borrowed(start: usize) -> Option<Arc<Object>> {
    let gone = OBJECTS.remove_key(start, true)?;
    add(BORROWED_RELEASED, 1);
    Some(gone)
}

/// The object at `start`, in the class or not.
#[inline]
pub(crate) fn at(start: usize) -> Option<Arc<Object>> {
    OBJECTS.at(start)
}

/// The object holding `address`, in the class or not.
#[inline]
pub(crate) fn holding(address: usize) -> Option<Arc<Object>> {
    OBJECTS.holding(address)
}

/// Whether all of `[at, at + len)` lies in one object of the class.
#[inline]
pub(crate) fn in_one(at: usize, len: usize) -> bool {
    OBJECTS.in_one(at, len)
}

/// The objects of the class sharing a byte with `[at, at + len)` leave it
/// for `why`.
#[inline]
pub(crate) fn leave_over(at: usize, len: usize, why: Leave) {
    OBJECTS.leave_over(at, len, why);
}

/// The layer is about to write title memory `[at, at + len)` (a copy-back,
/// a title copy carried out in title memory): the objects of the class
/// there leave it.
#[inline]
pub(crate) fn layer_writes(at: usize, len: usize) {
    leave_over(at, len, Leave::LayerWrite);
}

/// A list of the title's names `[at, at + len)` as a copy's destination,
/// or a bottom-of-pipe write lands there: the objects of the class there
/// leave it before the copy is recorded, so the copy finds their mirrored
/// copies.
#[inline]
pub(crate) fn destination(at: usize, len: usize) {
    crate::wcheap::destination_during_creation(at, len);
    leave_over(at, len, Leave::CopyDest);
}

/// Write locks opened on objects so far, counted after the object's own
/// count ([`opened`]).
static OPENED: AtomicU64 = AtomicU64::new(0);

/// A write lock (any mode but read) was opened on `object` (`tex_lock`
/// returned true).
pub(crate) fn lock_opened(object: &Object) {
    object.open.fetch_add(1, std::sync::atomic::Ordering::Release);
    OPENED.fetch_add(1, std::sync::atomic::Ordering::Release);
    object.events.fetch_add(1, Relaxed);
    add(LOCKS, 1);
}

/// Write locks opened on objects so far. Read before an object's
/// [`Object::lock_open`]: that shows every lock this count includes. While
/// it stands, no lock on any object opened, so one open now was open since
/// the count was read: a list's ask of an object's copy since then saw it
/// open and noted the use (`crate::host::HostList::note_open_use`). This
/// is how a table's entry of an object's copy is asked once per list and
/// again only after a lock opens (`crate::draw`'s `Seen`).
pub(crate) fn opened() -> u64 {
    OPENED.load(std::sync::atomic::Ordering::Acquire)
}

/// A write lock on `object` closes (`tex_unlock` at entry): whether one
/// was seen open.
pub(crate) fn lock_closing(object: &Object) -> bool {
    // Publish completion only after the caller staged the CPU bytes.
    let seen = object.open.fetch_update(std::sync::atomic::Ordering::AcqRel, Relaxed, |n| n.checked_sub(1)).is_ok();
    object.events.fetch_add(1, Relaxed);
    if !seen {
        add(CLOSES_UNSEEN, 1);
    }
    seen
}

/// What a close of a write lock did with the object's bytes.
#[derive(Clone, Copy)]
pub(crate) enum Closed {
    /// They went up to its copy.
    Sent,
    /// No copy yet: its first use reads title memory.
    BeforeUse,
    /// The backing changed or staging could not be allocated. Do not
    /// report the write as sent or as a first-use upload.
    NotSent,
}

/// A close of a write lock on `object` was handled.
pub(crate) fn closed(object: &Object, how: Closed) {
    match how {
        Closed::Sent | Closed::NotSent => {}
        Closed::BeforeUse => {
            add(CLOSES_BEFORE_USE, 1);
            #[cfg(feature = "diagnostics")]
            check::now(object);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// Why an object's bytes went up.
#[derive(Clone, Copy)]
pub(crate) enum Sent {
    /// Its first use.
    First,
    /// A write lock closed.
    Close,
}

/// `object`'s bytes, `bytes` (read from title memory now), go up to its
/// copy for `why` (counted; the check takes their hash).
pub(crate) fn sent(object: &Object, why: Sent, bytes: &[u8]) {
    let (n, b) = match why {
        Sent::First => (FIRST_USES, FIRST_BYTES),
        Sent::Close => (CLOSES, CLOSE_BYTES),
    };
    add(n, 1);
    add(b, bytes.len() as u64);
    #[cfg(feature = "diagnostics")]
    check::sent(object, 0, bytes);
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// A partial close uploads exactly this range, not the whole object.
pub(crate) fn sent_range(object: &Object, at: usize, bytes: &[u8]) {
    add(CLOSES, 1);
    add(CLOSE_BYTES, bytes.len() as u64);
    #[cfg(feature = "diagnostics")]
    check::sent(object, at, bytes);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (object, at);
}

/// A list of a program that stores by address declared every copy in the
/// by-address directory written, and one is an object's (`crate::memory`):
/// not acted on, counted.
pub(crate) fn directory_declared() {
    add(DIRECTORY, 1);
}

/// An upload of `object` at a submission is an event of its bytes (the
/// check's generation moves with it).
pub(crate) fn lock_event(object: &Object) {
    object.events.fetch_add(1, Relaxed);
}

/// An object's bytes went up at the submission of a list that used it
/// under an open write lock (counted).
pub(crate) fn sent_at_submission(bytes: u64) {
    add(AT_SUBMIT, 1);
    add(AT_SUBMIT_BYTES, bytes);
}

/// An upload of an object's bytes found no upload memory (counted).
pub(crate) fn no_upload() {
    add(NO_UPLOAD, 1);
}

/// An upload arena was made (`crate::shadow`'s upload memory), or an
/// upload over an arena's piece got a buffer of its own (counted).
pub(crate) fn upload_memory(arena: bool, bytes: u64) {
    if arena {
        add(ARENAS, 1);
        add(ARENA_BYTES, bytes);
    } else {
        add(OWN_UPLOADS, 1);
        add(OWN_UPLOAD_BYTES, bytes);
    }
}

// ----- Counts -----

const CREATED: usize = 0;
const CREATED_BYTES: usize = CREATED + 2;
const BY_API: usize = CREATED_BYTES + 2;
const AT_RETURN: usize = BY_API + 1;
const OUT: usize = AT_RETURN + 1;
const RELEASED: usize = OUT + OUTS;
const STALE: usize = RELEASED + 1;
const FIRST_USES: usize = STALE + 1;
const FIRST_BYTES: usize = FIRST_USES + 1;
const CLOSES: usize = FIRST_BYTES + 1;
const CLOSE_BYTES: usize = CLOSES + 1;
const CLOSES_BEFORE_USE: usize = CLOSE_BYTES + 1;
const CLOSES_UNSEEN: usize = CLOSES_BEFORE_USE + 1;
const LOCKS: usize = CLOSES_UNSEEN + 1;
const LEFT: usize = LOCKS + 1;
const USES_OPEN: usize = LEFT + LEAVES;
const SUBMITTED_OPEN: usize = USES_OPEN + 1;
/// By [`Miss`] ([`MISSES`]).
const MISS: usize = SUBMITTED_OPEN + 1;
const NO_UPLOAD: usize = MISS + MISSES;
const ARENAS: usize = NO_UPLOAD + 1;
const ARENA_BYTES: usize = ARENAS + 1;
const OWN_UPLOADS: usize = ARENA_BYTES + 1;
const OWN_UPLOAD_BYTES: usize = OWN_UPLOADS + 1;
const CHECKS: usize = OWN_UPLOAD_BYTES + 1;
const CHECK_BYTES: usize = CHECKS + 1;
const CHANGED: usize = CHECK_BYTES + 1;
const UNREADABLE: usize = CHANGED + 1;
const OVERLAID: usize = UNREADABLE + 1;
const DIRECTORY: usize = OVERLAID + 1;
const AT_SUBMIT: usize = DIRECTORY + 1;
const AT_SUBMIT_BYTES: usize = AT_SUBMIT + 1;
/// Creations on borrowed memory in the two heaps: in the class by heap
/// (count, bytes), left out by [`Out`], objects of them released.
const BORROWED_IN: usize = AT_SUBMIT_BYTES + 1;
const BORROWED_IN_BYTES: usize = BORROWED_IN + 2;
const BORROWED_OUT: usize = BORROWED_IN_BYTES + 2;
const BORROWED_RELEASED: usize = BORROWED_OUT + OUTS;
const N: usize = BORROWED_RELEASED + 1;

/// Since the start.
static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
fn add(what: usize, n: u64) {
    EVER[what].fetch_add(n, Relaxed);
}

// ----- The miss count -----

/// What an address the miss count found is.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Miss {
    /// Begun inside a registered buffer and ending beyond it.
    Crossing = 0,
    /// Nothing known.
    Unknown = 1,
}

const MISSES: usize = 2;

#[cfg(feature = "diagnostics")]
const MISS_WORDS: [&str; MISSES] = ["begun inside a registered buffer and ending beyond it", "nothing known"];

/// The misses since the start by who asked and what the address was.
#[cfg(feature = "diagnostics")]
static MISSED: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, [u64; MISSES])>> =
    std::sync::Mutex::new(Vec::new());

/// Whether `[address, address + len)` is an ask the miss count takes: the
/// address in one of the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn counts_miss(address: usize) -> bool {
    crate::regions::in_wc_heap(address, 0) || crate::regions::in_coherent(address, 0)
}

/// An ask for `[address, address + len)` made at `who` found no registered
/// object; `what` the address is. Counted; the first of each pair said
/// with its address.
#[cfg(feature = "diagnostics")]
pub(crate) fn missed(address: usize, len: usize, who: &'static std::panic::Location<'static>, what: Miss) {
    add(MISS + what as usize, 1);
    seen::missed(address, address.saturating_add(len.max(1)));
    let first = {
        let mut by = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, who)) {
            Some(e) => {
                e.1[what as usize] += 1;
                e.1[what as usize] == 1
            }
            None => {
                let mut n = [0; MISSES];
                n[what as usize] = 1;
                by.push((who, n));
                true
            }
        }
    };
    if first {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            len,
            asked_at = %who,
            reservation = crate::regions::describe(crate::regions::base_of(address)),
            "buffer objects: an ask in the two heaps found no registered object ({}; said once per asker and kind; \
             counted)",
            MISS_WORDS[what as usize]
        );
    }
}

// ----- The open-lock count -----

/// The objects used under an open lock, by start: (bytes, bind, lists that
/// used it recorded while a write lock on it was open, of them submitted
/// with it still open, its creation chain).
#[cfg(feature = "diagnostics")]
static OPEN_USES: std::sync::Mutex<BTreeMap<usize, (usize, u16, u64, u64, [u64; crate::writers::DEPTH])>> =
    std::sync::Mutex::new(BTreeMap::new());

/// A list used `object` while a write lock on it was open (once per list
/// and object: `crate::host::HostList::note_open_use`).
#[cfg(feature = "diagnostics")]
pub(crate) fn used_open(object: &Object) {
    add(USES_OPEN, 1);
    let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry(object.start).or_insert((object.len, object.bind, 0, 0, object.chain));
    e.2 += 1;
}

/// A list that used `objects` under open locks is being submitted: those
/// whose lock is open still are counted (must be 0).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitting(objects: Vec<Arc<Object>>) {
    for o in objects.iter().filter(|o| o.lock_open() && o.in_class()) {
        add(SUBMITTED_OPEN, 1);
        let first = {
            let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
            let e = map.entry(o.start).or_insert((o.len, o.bind, 0, 0, o.chain));
            e.3 += 1;
            e.3 == 1
        };
        if first {
            tracing::debug!(
                address = format_args!("{:#x}", o.start),
                size = o.len,
                bind = format_args!("{:#x}", o.bind),
                created_by = crate::writers::chain_text(&o.chain),
                "buffer objects: a list that uses an object was submitted while a write lock on it was open (said once \
                 per object; counted)"
            );
        }
    }
}

// ----- The check -----

/// Diagnostics builds: whether each object's title bytes change only at its events: each is hashed at its
/// creation, its uploads and the closes before its first use, and up to 16 MiB a frame hashed again where no
/// write lock is open; a difference is a write with no event.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};

    use super::{CHANGED, CHECK_BYTES, CHECKS, Object, UNREADABLE, add, objects};

    /// Title bytes hashed again per frame, at most.
    const PER_FRAME: usize = 16 << 20;


    pub(crate) fn hash(bytes: &[u8]) -> u64 {
        let h = blake3::hash(bytes);
        let mut first = [0u8; 8];
        first.copy_from_slice(&h.as_bytes()[..8]);
        u64::from_le_bytes(first)
    }

    /// The hash of `object`'s title bytes now; `None` if a page of them
    /// cannot be read.
    const BLOCK: usize = 4096;

    fn hashes(bytes: &[u8]) -> Vec<Option<u64>> {
        bytes.chunks(BLOCK).map(|b| Some(hash(b))).collect()
    }

    fn read(object: &Object) -> Option<Vec<Option<u64>>> {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            s.clear();
            s.resize(object.len, 0);
            crate::finals::reading(crate::finals::Reader::Check);
            if !crate::host::read_title(object.start as *const u8, &mut s) {
                return None;
            }
            add(CHECK_BYTES, object.len as u64);
            Some(hashes(&s))
        })
    }

    /// `object`'s title bytes are as its last event left them: hashed now.
    pub(crate) fn now(object: &Object) {
        let events = object.events.load(Relaxed);
        let sum = read(object);
        if sum.is_none() {
            add(UNREADABLE, 1);
        }
        *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, sum));
    }

    /// `bytes`, read from `object`'s title memory just now, went up.
    pub(crate) fn sent(object: &Object, at: usize, bytes: &[u8]) {
        let events = object.events.load(Relaxed);
        let mut slot = object.check.lock().unwrap_or_else(|e| e.into_inner());
        if at == 0 && bytes.len() == object.len {
            *slot = Some((events, Some(hashes(bytes))));
            return;
        }
        let Some(end) = at.checked_add(bytes.len()).filter(|&end| end <= object.len) else {
            *slot = Some((events, None));
            return;
        };
        if bytes.is_empty() { return; }
        let mut kept = slot.take().and_then(|(_, hashes)| hashes)
            .unwrap_or_else(|| vec![None; object.len.div_ceil(BLOCK)]);
        for i in at / BLOCK..=(end - 1) / BLOCK {
            let from = i * BLOCK;
            let to = from.saturating_add(BLOCK).min(object.len);
            // Without the old bytes a partly covered block cannot be
            // reconstructed. Do not silently bless untracked title writes.
            kept[i] = if at <= from && to <= end {
                Some(hash(&bytes[from - at..to - at]))
            } else {
                None
            };
        }
        *slot = Some((events, Some(kept)));
    }

    /// Where the sweep goes on from, and the frame it last ran in.
    static CURSOR: Mutex<(usize, u64)> = Mutex::new((0, u64::MAX));

    /// Once a frame (called at each submission): up to [`PER_FRAME`] bytes
    /// of objects with no write lock open hashed again, in address order
    /// from where the last sweep stopped, and held against the hash of
    /// their last event. A lock opened or an event made while hashing
    /// leaves the object unjudged.
    pub(crate) fn sweep() {
        let frame = crate::frame::current();
        let from = {
            let mut c = CURSOR.lock().unwrap_or_else(|e| e.into_inner());
            if c.1 == frame {
                return;
            }
            c.1 = frame;
            c.0
        };
        // The ring members the GPU owns in the write-combined heap, by the
        // same rule.
        crate::wcheap::check::sweep();
        let mut todo: Vec<Arc<Object>> = Vec::new();
        let mut bytes = 0usize;
        let mut next = 0usize;
        {
            let table = objects();
            for (&start, o) in table.map.range(from..).chain(table.map.range(..from)) {
                if bytes >= PER_FRAME {
                    next = start;
                    break;
                }
                if !o.in_class() || o.lock_open() {
                    continue;
                }
                bytes += o.len;
                todo.push(o.clone());
            }
        }
        CURSOR.lock().unwrap_or_else(|e| e.into_inner()).0 = next;
        for o in todo {
            let before = o.events.load(Relaxed);
            let Some((at, Some(kept))) = o.check.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
                continue;
            };
            if at != before || o.lock_open() {
                continue;
            }
            let now = read(&o);
            add(CHECKS, 1);
            // The lock state read again after hashing.
            if o.events.load(Relaxed) != before || o.lock_open() || !o.in_class() {
                continue;
            }
            match now {
                Some(now) if kept.iter().zip(now.iter()).any(|(a, b)| a.is_some() && a != b) => changed(&o),
                _ => {}
            }
        }
    }

    /// `object`'s title bytes changed with no event: counted, said once
    /// per creation chain.
    fn changed(object: &Object) {
        add(CHANGED, 1);
        static SAID: Mutex<Vec<[u64; crate::writers::DEPTH]>> = Mutex::new(Vec::new());
        let first = {
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            let first = !said.contains(&object.chain);
            if first {
                said.push(object.chain);
            }
            first
        };
        // Taken again: what it holds now is the next judge.
        now(object);
        if first {
            tracing::warn!(
                address = format_args!("{:#x}", object.start),
                size = object.len,
                bind = format_args!("{:#x}", object.bind),
                mem_flags = format_args!("{:#x}", object.mem_flags),
                heap = ?object.heap,
                created_by = crate::writers::chain_text(&object.chain),
                "buffer objects: an object's title bytes changed with no event of the title's (a write with no lock; \
                 said once per creation chain; counted)"
            );
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::wcheap::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::Mutex;
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    let (alive, alive_bytes, left, left_bytes, used) = {
        let table = objects();
        let mut v = (0u64, 0u64, 0u64, 0u64, 0u64);
        for o in table.map.values() {
            if o.in_class() {
                v.0 += 1;
                v.1 += o.len as u64;
                v.4 += u64::from(o.used.load(Relaxed));
            } else {
                v.2 += 1;
                v.3 += o.len as u64;
            }
        }
        v
    };
    let [copies, copy_bytes] = crate::shadow::uploaded_copies();
    tracing::debug!(
        "  buffer objects: now {alive} in the class ({:.1} MB), {used} of them used, {copies} \
         copies holding {:.1} MB of the card's memory (each on 64 KiB); {left} registered that left the class ({:.1} \
         MB); per frame created in the write-combined heap {:.1} ({:.2} MB), in the coherent heap {:.1} ({:.2} MB); \
         registered by the API's creation {:.1}, at the creation's return {:.1}; candidates left out: a GPU-write bind \
         {:.1}, the readback mark {:.1}, memory elsewhere {:.1}, readback objects (the GPU's) {:.1}; released {:.1}; since \
         the start {} objects let go at a creation over them (release not seen; expected 0), {} other buffers registered over an object (expected 0)",
        alive_bytes as f64 / 1e6,
        copy_bytes as f64 / 1e6,
        left_bytes as f64 / 1e6,
        per(CREATED + Heap::WcHeap as usize),
        mb(CREATED_BYTES + Heap::WcHeap as usize),
        per(CREATED + Heap::Coherent as usize),
        mb(CREATED_BYTES + Heap::Coherent as usize),
        per(BY_API),
        per(AT_RETURN),
        per(OUT + Out::GpuWrite as usize),
        per(OUT + Out::Readback as usize),
        per(OUT + Out::Elsewhere as usize),
        per(OUT + Out::ReadbackObject as usize),
        per(RELEASED),
        ever[STALE],
        ever[OVERLAID],
    );
    let (borrowed, borrowed_bytes) = {
        let table = objects();
        table.map.values().filter(|o| o.borrowed).fold((0u64, 0u64), |(n, b), o| (n + 1, b + o.len as u64))
    };
    let outs: Vec<String> = (0..OUTS)
        .map(|i| format!("{} {:.2} ({} since the start)", OUT_WORDS[i], per(BORROWED_OUT + i), ever[BORROWED_OUT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects on borrowed memory (a creation's memory field set by its caller, in the two heaps): now \
         {borrowed} registered ({:.3} MB); per frame in the class in the write-combined heap {:.2} ({:.3} MB), in the \
         coherent heap {:.2} ({:.3} MB), since the start {}; left out: {}; released {:.2} ({} since the start)",
        borrowed_bytes as f64 / 1e6,
        per(BORROWED_IN + Heap::WcHeap as usize),
        mb(BORROWED_IN_BYTES + Heap::WcHeap as usize),
        per(BORROWED_IN + Heap::Coherent as usize),
        mb(BORROWED_IN_BYTES + Heap::Coherent as usize),
        ever[BORROWED_IN] + ever[BORROWED_IN + 1],
        outs.join(", "),
        per(BORROWED_RELEASED),
        ever[BORROWED_RELEASED],
    );
    tracing::debug!(
        "  buffer objects per frame, uploads from title memory: first uses {:.1} ({:.2} MB), at a write lock's close \
         {:.1} ({:.2} MB); closes before the first use (nothing sent) {:.1}; write locks opened {:.1}, closes with no \
         lock seen open {:.1}; uploads with no upload memory {:.1}; upload arenas made {:.2} ({:.2} MB), uploads with \
         a buffer of their own {:.2} ({:.2} MB); since the start {} first uses, {} closes sent up; sent at the \
         submission of a list that used the object under an open lock {:.1} ({:.2} MB)",
        per(FIRST_USES),
        mb(FIRST_BYTES),
        per(CLOSES),
        mb(CLOSE_BYTES),
        per(CLOSES_BEFORE_USE),
        per(LOCKS),
        per(CLOSES_UNSEEN),
        per(NO_UPLOAD),
        per(ARENAS),
        mb(ARENA_BYTES),
        per(OWN_UPLOADS),
        mb(OWN_UPLOAD_BYTES),
        ever[FIRST_USES],
        ever[CLOSES],
        per(AT_SUBMIT),
        mb(AT_SUBMIT_BYTES),
    );
    let leaves: Vec<String> = (0..LEAVES)
        .map(|i| format!("{} {:.2} ({} since the start)", LEAVE_WORDS[i], per(LEFT + i), ever[LEFT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects that left the class, per frame by reason: {}; objects' copies \
         in the by-address directory when a program that stores by address was recorded (not taken as a write) {:.1} \
         ({} since the start)",
        leaves.join(", "),
        per(DIRECTORY),
        ever[DIRECTORY],
    );
    let misses: Vec<String> = (0..MISSES)
        .map(|i| format!("{} {:.1} ({} since the start)", MISS_WORDS[i], per(MISS + i), ever[MISS + i]))
        .collect();
    let by: Vec<String> = {
        let missed = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(&'static std::panic::Location<'static>, [u64; MISSES])> = missed.clone();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<u64>()));
        rows.iter()
            .take(12)
            .map(|(at, n)| format!("{at} {}/{}", n[0], n[1]))
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the miss count (asks in the two heaps that found no registered object) per frame: {}; by who \
         asked since the start (crossing/unknown): {}",
        misses.join(", "),
        if by.is_empty() { "none".to_owned() } else { by.join(", ") },
    );
    seen::report();
    let objects: Vec<String> = {
        let map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(usize, &(usize, u16, u64, u64, [u64; crate::writers::DEPTH]))> =
            map.iter().map(|(&s, v)| (s, v)).collect();
        rows.sort_by_key(|r| std::cmp::Reverse((r.1.3, r.1.2)));
        rows.iter()
            .take(10)
            .map(|(s, v)| {
                format!(
                    "{s:#x} {} bytes bind {:#x}: {} lists, {} submitted open, created by {}",
                    v.0,
                    v.1,
                    v.2,
                    v.3,
                    crate::writers::chain_text(&v.4)
                )
            })
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the open-lock count: lists recorded using an object while a write lock on it was open, per \
         frame {:.2}, since the start {}; of them submitted with it still open since the start {} (their objects go up at that submission); by \
         object: {}",
        per(USES_OPEN),
        ever[USES_OPEN],
        ever[SUBMITTED_OPEN],
        if objects.is_empty() { "none".to_owned() } else { objects.join("; ") },
    );
    rings::report();
    tracing::debug!(
        "  buffer objects checked per frame: {:.0} objects hashed again ({:.1} MB \
         read for hashes in all); since the start {} objects whose title bytes changed with no event (expected 0), \
         {} hashes not taken (bytes not readable)",
        per(CHECKS),
        mb(CHECK_BYTES),
        ever[CHANGED],
        ever[UNREADABLE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_obj(start: usize, len: usize, heap: Heap, borrowed: bool) -> Arc<Object> {
        Object::new(start, len, 0, 0, heap, false, borrowed)
    }

    #[test]
    fn write_window_remains_non_rebuildable_until_close_is_published() {
        let object = make_obj(0x1000, 0x1000, Heap::WcHeap, false);
        assert!(object.rebuildable());
        lock_opened(&object);
        assert!(object.lock_open());
        assert!(!object.rebuildable());
        lock_opened(&object);
        assert!(lock_closing(&object));
        assert!(object.lock_open(), "another writer is still open");
        assert!(!object.rebuildable());
        assert!(lock_closing(&object));
        assert!(!object.lock_open());
        assert!(object.rebuildable());
    }

    #[test]
    fn empty_registration_does_not_hide_live_buffer_or_replace_key() {
        let idx = ObjectIndex::new();
        let live = make_obj(0x1000, 0x1000, Heap::WcHeap, false);
        let empty = make_obj(0x1800, 0, Heap::WcHeap, false);
        assert!(idx.insert_replacing(&live).is_empty());
        assert!(idx.insert_replacing(&empty).is_empty());
        assert!(Arc::ptr_eq(&idx.holding(0x1900).unwrap(), &live));
        assert!(idx.in_one(0x1900, 0x100));
        assert!(Arc::ptr_eq(&idx.at(0x1800).unwrap(), &empty));
        let duplicate = make_obj(0x1800, 0, Heap::Coherent, true);
        assert!(!idx.insert_borrowed(&duplicate));
        assert_eq!(idx.read().heaps[Heap::WcHeap as usize].count, 2);
    }

    #[test]
    fn object_index_per_heap_bounds_and_queries_match_reference() {
        let idx = ObjectIndex::new();
        let mut reference: BTreeMap<usize, Arc<Object>> = BTreeMap::new();

        let check = |idx: &ObjectIndex, reference: &BTreeMap<usize, Arc<Object>>| {
            let probes = [
                (0x1000usize, 0x100usize),
                (0x2000, 0),
                (0x2000, 0x1000),
                (0x2800, 0x0800),
                (0x2800, 0x0801),
                (0x3000, 0x1000),
                (0x4000, 0x1000), // gap between WC and Coherent
                (0x6000, 0x1000),
                (0x6800, 0x1000),
                (0x7000, 0x1000),
                (0x8000, 0x1000),
                (0x9000, 0x1000),
            ];
            for &(at, len) in &probes {
                let end = at.saturating_add(len.max(1));
                let ref_at = reference.get(&at).map(Arc::as_ptr);
                let ref_holding = reference
                    .range(..=at)
                    .rev()
                    .map(|(_, o)| o)
                    .find(|o| o.len != 0)
                    .filter(|o| at < o.start.saturating_add(o.len))
                    .map(Arc::as_ptr);
                let ref_in_one = reference
                    .range(..=at)
                    .rev()
                    .map(|(_, o)| o)
                    .find(|o| o.len != 0)
                    .is_some_and(|o| {
                        let o_end = o.start.saturating_add(o.len);
                        at < o_end && o.in_class() && end <= o_end
                    });
                let ref_meets = meeting(reference, at, end).next().is_some();

                assert_eq!(idx.at(at).as_ref().map(Arc::as_ptr), ref_at, "at({at:#x})");
                assert_eq!(idx.holding(at).as_ref().map(Arc::as_ptr), ref_holding, "holding({at:#x})");
                assert_eq!(idx.in_one(at, len), ref_in_one, "in_one({at:#x}, {len:#x})");
                assert_eq!(idx.meets(at, len), ref_meets, "meets({at:#x}, {len:#x})");
            }
            // Verify internal bounds mirror the map exactly.
            let t = idx.read();
            for heap in [Heap::WcHeap, Heap::Coherent] {
                let mut count = 0usize;
                let mut min = usize::MAX;
                let mut max = 0usize;
                for o in reference.values().filter(|o| o.heap == heap) {
                    count += 1;
                    min = min.min(o.start);
                    max = max.max(o.start.saturating_add(o.len));
                }
                let h = t.heaps[heap as usize];
                assert_eq!((h.count, h.min, h.max), (count, min, max), "bounds for {heap:?}");
            }
        };

        // 1. Empty table.
        check(&idx, &reference);
        assert!(idx.remove_key(0x2000, false).is_none());
        assert!(idx.allocated_over(0x2000, 0x1000).is_empty());

        // 2. Insert WC and Coherent objects with a gap [0x4000, 0x6000) between them.
        let wc1 = make_obj(0x2000, 0x1000, Heap::WcHeap, false);
        let wc2 = make_obj(0x3000, 0x1000, Heap::WcHeap, true);
        let coh1 = make_obj(0x6000, 0x1000, Heap::Coherent, false);
        let coh2 = make_obj(0x8000, 0x1000, Heap::Coherent, false);

        assert!(idx.insert_replacing(&wc1).is_empty());
        reference.insert(wc1.start, wc1.clone());
        // Re-inserting the exact same Arc must not double-count.
        assert!(idx.insert_replacing(&wc1).is_empty());
        check(&idx, &reference);

        // Borrowed insert rejects overlap, succeeds when disjoint.
        let wc_overlap = make_obj(0x2800, 0x1000, Heap::WcHeap, true);
        assert!(!idx.insert_borrowed(&wc_overlap));
        assert!(idx.insert_borrowed(&wc2));
        reference.insert(wc2.start, wc2.clone());

        assert!(idx.insert_replacing(&coh1).is_empty());
        assert!(idx.insert_replacing(&coh2).is_empty());
        reference.insert(coh1.start, coh1.clone());
        reference.insert(coh2.start, coh2.clone());
        check(&idx, &reference);

        // Inter-heap gap [0x4000, 0x6000) must be rejected lock-free by fast bounds.
        assert!(!idx.may_meet(0x4000, 0x5000));
        assert!(!idx.may_hold_addr(0x4500));
        assert!(!idx.may_hold_key(0x4500));
        assert!(!idx.may_contain(0x4000, 0x5000));

        // 3. Wrong borrowed flag must not remove the entry.
        assert!(idx.remove_key(wc2.start, false).is_none());
        assert!(idx.remove_key(wc1.start, true).is_none());
        assert!(idx.remove_key(wc2.start, true).is_some());
        reference.remove(&wc2.start);
        check(&idx, &reference);

        // 4. Zero-length object replaced by a different Arc on the other heap keeps bounds exact.
        let zero = make_obj(0x7000, 0, Heap::WcHeap, false);
        assert!(idx.insert_replacing(&zero).is_empty());
        reference.insert(zero.start, zero.clone());
        check(&idx, &reference);
        assert!(idx.at(0x7000).is_some());
        let repl = make_obj(0x7000, 0x400, Heap::Coherent, false);
        assert!(idx.insert_replacing(&repl).is_empty());
        reference.insert(repl.start, repl.clone());
        check(&idx, &reference);

        // 5. leave_over marks multiple objects left without losing registry entries.
        idx.leave_over(0x6000, 0x2500, Leave::CopyDest);
        assert!(!coh1.in_class());
        assert!(!repl.in_class());
        assert!(!coh2.in_class());
        assert!(wc1.in_class());
        check(&idx, &reference);

        // 6. allocated_over removes overlapping entries and recomputes bounds.
        let gone = idx.allocated_over(0x6000, 0x2500);
        assert_eq!(gone.len(), 3);
        reference.remove(&coh1.start);
        reference.remove(&repl.start);
        reference.remove(&coh2.start);
        check(&idx, &reference);

        // 7. Removing last WC object resets WC bounds to empty.
        assert!(idx.remove_key(wc1.start, false).is_some());
        reference.remove(&wc1.start);
        check(&idx, &reference);
    }

    #[test]
    fn object_index_concurrent_seqlock_and_release_stress() {
        use std::sync::Barrier;

        const READERS: usize = 4;
        const ITERS: usize = 2_000;
        let idx = ObjectIndex::new();
        let perm_wc = make_obj(0x1000_0000, 0x10_0000, Heap::WcHeap, false);
        let perm_coh = make_obj(0x6000_0000, 0x10_0000, Heap::Coherent, false);
        idx.insert_replacing(&perm_wc);
        idx.insert_replacing(&perm_coh);

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

        std::thread::scope(|s| {
            for r in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    let mut n = 0usize;
                    while !done_ref.load(Acquire) || n < 64 {
                        // Permanent sentinels in both heaps must stay visible.
                        assert!(idx_ref.in_one(0x1000_1000, 0x1000));
                        assert!(idx_ref.in_one(0x6000_1000, 0x1000));
                        assert!(idx_ref.meets(0x1000_0000, 0x100));
                        // Gap between heaps and addresses above both must never match.
                        assert!(!idx_ref.meets(0x4000_0000, 0x1000));
                        assert!(!idx_ref.in_one(0x4000_0000, 0x1000));
                        assert!(idx_ref.holding(0x9000_0000).is_none());
                        // Non-class release misses stay fast and return None.
                        assert!(idx_ref.remove_key(0x4000_0000 + ((n + r) & 0xFF) * 0x100, false).is_none());
                        n += 1;
                    }
                });
            }
            s.spawn(move || {
                start_ref.wait();
                for step in 0..ITERS {
                    let slot = step & 31;
                    let base = 0x2000_0000 + slot * 0x1_0000;
                    if idx_ref.remove_key(base, false).is_none() {
                        let obj = make_obj(base, 0x4000, Heap::WcHeap, false);
                        idx_ref.insert_replacing(&obj);
                    }
                }
                done_ref.store(true, Release);
            });
        });
    }

    #[test]
    fn object_index_concurrent_min_max_removal_cross_heap_replace_and_rescan_rate() {
        use std::sync::Barrier;

        const READERS: usize = 4;
        const ITERS: usize = 1_500;
        let idx = ObjectIndex::new();

        // Stationary interior sentinels in both heaps that are never removed.
        let sent_wc = make_obj(0x2000_0000, 0x10_0000, Heap::WcHeap, false);
        let sent_coh = make_obj(0x6000_0000, 0x10_0000, Heap::Coherent, false);
        idx.insert_replacing(&sent_wc);
        idx.insert_replacing(&sent_coh);

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

        std::thread::scope(|s| {
            for _ in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    let mut checks = 0u64;
                    while !done_ref.load(Acquire) || checks < 64 {
                        // Stationary sentinels must ALWAYS be found by `in_one`.
                        assert!(idx_ref.in_one(0x2000_1000, 0x2000));
                        assert!(idx_ref.in_one(0x6000_1000, 0x2000));
                        // Any consistent snapshot must cover both stationary sentinels and stay well-formed.
                        if let Some([wc, coh]) = idx_ref.fast.snapshot() {
                            assert!(wc.count >= 1 && wc.min <= 0x2000_0000 && wc.max >= 0x2010_0000);
                            assert!(coh.count >= 1 && coh.min <= 0x6000_0000 && coh.max >= 0x6010_0000);
                        }
                        // Addresses below all possible min objects and above all max objects stay false.
                        assert!(!idx_ref.in_one(0x0100_0000, 0x1000));
                        assert!(!idx_ref.in_one(0x9000_0000, 0x1000));
                        checks += 1;
                    }
                });
            }

            s.spawn(move || {
                start_ref.wait();
                for step in 0..ITERS {
                    // 1. Insert & remove the CURRENT min and max objects of BOTH heaps.
                    let wc_min = make_obj(0x1000_0000, 0x1_0000, Heap::WcHeap, false);
                    let wc_max = make_obj(0x3000_0000, 0x1_0000, Heap::WcHeap, false);
                    let coh_min = make_obj(0x5000_0000, 0x1_0000, Heap::Coherent, false);
                    let coh_max = make_obj(0x7000_0000, 0x1_0000, Heap::Coherent, false);
                    idx_ref.insert_replacing(&wc_min);
                    idx_ref.insert_replacing(&wc_max);
                    idx_ref.insert_replacing(&coh_min);
                    idx_ref.insert_replacing(&coh_max);
                    assert!(idx_ref.remove_key(wc_min.start, false).is_some());
                    assert!(idx_ref.remove_key(wc_max.start, false).is_some());
                    assert!(idx_ref.remove_key(coh_min.start, false).is_some());
                    assert!(idx_ref.remove_key(coh_max.start, false).is_some());

                    // 2. Replacement spanning BOTH heaps simultaneously:
                    // place adjacent WcHeap + Coherent objects near 0x4000_0000 and replace/evict both together.
                    let cross_wc = make_obj(0x3F00_0000, 0x1_0000, Heap::WcHeap, false);
                    let cross_coh = make_obj(0x3F01_0000, 0x1_0000, Heap::Coherent, false);
                    idx_ref.insert_replacing(&cross_wc);
                    idx_ref.insert_replacing(&cross_coh);
                    if step & 1 == 0 {
                        let repl = make_obj(0x3F00_0000, 0x2_0000, Heap::WcHeap, false);
                        let stale = idx_ref.insert_replacing(&repl);
                        assert_eq!(stale.len(), 2);
                        assert!(idx_ref.remove_key(repl.start, false).is_some());
                    } else {
                        let gone = idx_ref.allocated_over(0x3F00_0000, 0x2_0000);
                        assert_eq!(gone.len(), 2);
                    }
                }
                done_ref.store(true, Release);
            });
        });

        // Verify final published bounds match exact map contents.
        let snap = idx.fast.snapshot().unwrap();
        assert_eq!((snap[0].count, snap[0].min, snap[0].max), (1, 0x2000_0000, 0x2010_0000));
        assert_eq!((snap[1].count, snap[1].min, snap[1].max), (1, 0x6000_0000, 0x6010_0000));

        // Measure boundary-rescan frequency over realistic interior+boundary churn (512 objects, 2,000 mutations).
        let churn = ObjectIndex::new();
        for i in 0..256usize {
            churn.insert_replacing(&make_obj(0x2_0000_0000 + i * 0x2_0000, 0x1_0000, Heap::WcHeap, false));
            churn.insert_replacing(&make_obj(0x6_0000_0000 + i * 0x2_0000, 0x1_0000, Heap::Coherent, false));
        }
        assert_eq!(churn.read().boundary_rescans, 0, "disjoint inserts perform 0 rescans");
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const MUTATIONS: usize = 2_000;
        for _ in 0..MUTATIONS {
            let slot = (next() % 256) as usize;
            let heap = if next() & 1 == 0 { Heap::WcHeap } else { Heap::Coherent };
            let base = if heap == Heap::WcHeap { 0x2_0000_0000 } else { 0x6_0000_0000 } + slot * 0x2_0000;
            if churn.remove_key(base, false).is_none() {
                churn.insert_replacing(&make_obj(base, 0x1_0000, heap, false));
            }
        }
        let rescans = churn.read().boundary_rescans;
        // Expected rate <= 2/256 (~0.8%) of removals, i.e. well under 2% of total mutations.
        assert!(
            rescans * 50 < MUTATIONS,
            "boundary rescan frequency too high: {rescans} rescans in {MUTATIONS} mutations"
        );
    }

    #[test]
    fn objects_fast_seqlock_litmus_never_accepts_mixed_generation() {
        use std::sync::Barrier;

        let fast = ObjectsFast::new();

        // Helper encoding generation `g` across all 6 bounds fields.
        let publish_gen = |f: &ObjectsFast, g: usize| {
            let mut table = ObjectsTable::new();
            table.heaps = [
                HeapBounds {
                    count: g,
                    min: g << 12,
                    max: (g << 12) + 0x1000,
                },
                HeapBounds {
                    count: g + 1,
                    min: 0x8000_0000usize.wrapping_add(g << 12),
                    max: 0x8000_1000usize.wrapping_add(g << 12),
                },
            ];
            f.publish(&table);
        };

        // 1. Deterministic odd-sequence rejection litmus: an in-progress publish
        //    (odd seq) must always yield `None`, and completion restores `Some`.
        publish_gen(&fast, 1);
        assert!(fast.snapshot().is_some());
        let even_seq = fast.seq.load(Acquire);
        assert_eq!(even_seq & 1, 0);
        fast.seq.store(even_seq + 1, Release);
        assert!(fast.snapshot().is_none(), "odd seq must never yield a snapshot");
        fast.seq.store(even_seq, Release);
        let [wc, coh] = fast.snapshot().expect("even seq must yield snapshot");
        assert_eq!((wc.count, coh.count), (1, 2));

        // 2. Concurrent multi-reader generation-coherence litmus: every accepted
        //    snapshot must agree across all 6 fields on a single generation `g`
        //    and advance monotonically per reader.
        const READERS: usize = 4;
        const GENS: usize = 10_000;
        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (fast_ref, done_ref, start_ref) = (&fast, &done, &start);

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..READERS {
                handles.push(s.spawn(move || {
                    start_ref.wait();
                    let mut accepted = 0u64;
                    let mut last_g = 0usize;
                    while !done_ref.load(Acquire) || accepted == 0 {
                        if let Some([wc, coh]) = fast_ref.snapshot() {
                            let g = wc.count;
                            assert!(
                                g >= last_g,
                                "non-monotonic generation observed: {g} < {last_g}"
                            );
                            assert_eq!(
                                (wc.min, wc.max, coh.count, coh.min, coh.max),
                                (
                                    g << 12,
                                    (g << 12) + 0x1000,
                                    g + 1,
                                    0x8000_0000usize.wrapping_add(g << 12),
                                    0x8000_1000usize.wrapping_add(g << 12),
                                ),
                                "torn/mixed seqlock snapshot across fields for gen={g}: wc={wc:?} coh={coh:?}"
                            );
                            last_g = g;
                            accepted += 1;
                        }
                    }
                    accepted
                }));
            }
            s.spawn(move || {
                start_ref.wait();
                for g in 2..=GENS {
                    publish_gen(fast_ref, g);
                }
                done_ref.store(true, Release);
            });
            for h in handles {
                assert!(h.join().unwrap() > 0);
            }
        });
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_object_index_vs_rwlock() {
        use std::time::Instant;

        let idx = ObjectIndex::new();
        let old: RwLock<BTreeMap<usize, Arc<Object>>> = RwLock::new(BTreeMap::new());
        for i in 0..256usize {
            let wc = make_obj(0x2_0000_0000 + i * 0x20_0000, 0x10_0000, Heap::WcHeap, false);
            let coh = make_obj(0x6_0000_0000 + i * 0x20_0000, 0x10_0000, Heap::Coherent, false);
            idx.insert_replacing(&wc);
            idx.insert_replacing(&coh);
            let mut g = old.write().unwrap();
            g.insert(wc.start, wc);
            g.insert(coh.start, coh);
        }

        // Typical graphics-heap / alias-pool / streaming-arena write/copy probes outside WC & coherent.
        let probes = [
            (0x1_1000_0000usize, 0x1000usize),
            (0x4_2000_0000usize, 0x4000usize),
            (0x8_3000_0000usize, 0x1000usize),
            (0x9_4000_0000usize, 0x2000usize),
        ];
        let threads = 8usize;
        let iters = 1_000_000usize;

        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        let ok = meeting(&old.read().unwrap(), at, at.saturating_add(len)).next().is_some();
                        hits += usize::from(ok);
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        hits += usize::from(idx.meets(at, len));
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let new_dt = t1.elapsed();

        eprintln!(
            "8T x {iters} bufobj probes (512 objects across WC+Coherent): old(RwLock+BTreeMap)={:.2} ms -> new(ObjectIndex seqlock)={:.2} ms, speedup={:.2}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }

    #[test]
    fn objects_table_reuses_meeting_scratch_for_removals_and_replacements() {
        let mut table = ObjectsTable::new();
        let first = make_obj(0x1000, 0x1000, Heap::WcHeap, false);
        assert!(table.insert_if_disjoint(&first));

        let removed = table.remove_meeting(0x1000, 0x2000);
        assert_eq!(removed.len(), 1);
        let capacity = table.meeting_scratch.capacity();
        assert!(capacity > 0);
        drop(removed);

        let second = make_obj(0x3000, 0x1000, Heap::WcHeap, false);
        assert!(table.insert_if_disjoint(&second));
        let replacement = make_obj(0x3000, 0x1000, Heap::WcHeap, false);
        let (stale, changed) = table.insert_replacing(&replacement);
        assert!(changed);
        assert_eq!(stale.len(), 1);
        assert!(table.meeting_scratch.capacity() >= capacity);
        assert!(Arc::ptr_eq(table.map.get(&0x3000).unwrap(), &replacement));
    }
}
