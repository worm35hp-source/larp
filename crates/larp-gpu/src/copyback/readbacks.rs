//! Readback objects: the buffers the title creates with the readback mark
//! (bit 2 of the GPU's kind, `(mem_flags >> 3) & 2`) and a GPU-write bind,
//! in either heap: the members of the readback rings `gbuf_readback_create`
//! 0x141D40F90 makes. The GPU
//! writes them
//! (shaders through UAV views, copies into the ring's write slot), the
//! title marks the write at its recording (`gbuf_readback_mark_written`,
//! a frame stamp, no fence) and reads the member 2 to 3 frames later
//! through `gbuf_readback_try_lock` (a `tex_lock` of mode 1, a Map for
//! reading) [V].
//!
//! Each is the GPU's from its creation to its release (taken at
//! `crate::wcheap::registering`): one card buffer, never refreshed from
//! title memory, never asked about, snapshotted or compared. The ranges the
//! lists of a submission declare written in it are copied behind the
//! submission ([`copies`], in the list `super::behind` records) and land at
//! the title's address once it has run ([`land`]), as the layer's own write.
//! A read lock waits for nothing: it finds the newest copy landed, and is
//! counted by what it finds ([`locked`]).
//!
//! The CPU writes one kind of them: the vfx triangle collection's members
//! (`pass_vfx_triangle_collection_create_q`, 2000 x 4 B, GPU's kind 3),
//! into which `sub_141F79B60` copies the CPU's records while it holds the
//! read lock, before `sub_1401DB890` unlocks it; the next GPU use of the
//! member reads them [V]. So at each lock's close title memory is compared
//! with what the layer last left there (the last landing, or the last
//! upload) and, where it differs, the whole member goes up to the card
//! ahead of the next submission ([`closing`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};
#[cfg(feature = "diagnostics")]
use std::sync::Weak;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{Host, HostList};
use crate::shadow::{Shadow, joined};

#[cfg(test)]
mod tests;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// CPU uploads are assigned a generation when staged, and become visible
/// to subsequent GPU submissions when the upload queue is drained.
#[derive(Default)]
struct UploadOrder {
    staged: u64,
    drained: u64,
    backing: u64,
    writes: Vec<(u64, usize, usize)>,
    copies: BTreeMap<u64, usize>,
    /// Explicit Discard/NoOverwrite locks currently held by the title.
    open: BTreeMap<(usize, usize), usize>,
}
impl UploadOrder {
    fn discard(&mut self, old: u64, next: u64, len: usize) -> bool {
        if self.backing != old || self.open.len() != 1 || self.open.get(&(0, len)) != Some(&1) {
            return false;
        }
        self.backing = next;
        true
    }
    fn stage(&mut self, from: usize, to: usize) -> u64 {
        self.staged += 1;
        self.writes.push((self.staged, from, to));
        self.staged
    }
    fn drain(&mut self, generation: u64) {
        self.drained = self.drained.max(generation);
        self.prune();
    }
    fn begin_copy(&mut self) -> u64 {
        *self.copies.entry(self.drained).or_default() += 1;
        self.drained
    }
    fn rebind_copy(&mut self, old: u64) -> u64 {
        if old == self.drained { return old; }
        let new = self.begin_copy();
        self.end_copy(old);
        new
    }
    fn end_copy(&mut self, generation: u64) {
        if let Some(n) = self.copies.get_mut(&generation) {
            *n -= 1;
            if *n == 0 { self.copies.remove(&generation); }
        }
        self.prune();
    }
    fn prune(&mut self) {
        let oldest = self.copies.keys().next().copied().unwrap_or(self.drained);
        self.writes.retain(|&(generation, _, _)| generation > oldest.min(self.drained));
    }
    fn landing_ranges<'a>(&self, generation: u64, ranges: &'a [(usize, usize)]) -> std::borrow::Cow<'a, [(usize, usize)]> {
        let mut result = std::borrow::Cow::Borrowed(ranges);
        for &(from, to) in self.open.keys() {
            if result.iter().any(|&(a, b)| a < to && b > from) {
                subtract_write(result.to_mut(), from, to);
            }
        }
        for &(_, from, to) in self.writes.iter().filter(|&&(g, _, _)| g > generation) {
            if result.iter().any(|&(a, b)| a < to && b > from) {
                subtract_write(result.to_mut(), from, to);
            }
        }
        result
    }
}

/// Exact CPU-side reference for range updates. Bounded across all live
/// readbacks, including copies held by in-flight submissions.
static BASELINE_BYTES: AtomicU64 = AtomicU64::new(0);
const BASELINE_LIMIT: u64 = 64 << 20;
struct Baseline(Vec<u8>);
impl Baseline {
    fn new(len: usize) -> Option<Self> {
        BASELINE_BYTES.fetch_update(Relaxed, Relaxed, |n| {
            n.checked_add(len as u64).filter(|&v| v <= BASELINE_LIMIT)
        }).ok()?;
        let mut bytes = Vec::new();
        if bytes.try_reserve_exact(len).is_err() {
            BASELINE_BYTES.fetch_sub(len as u64, Relaxed);
            return None;
        }
        bytes.resize(len, 0);
        Some(Self(bytes))
    }
    fn read(start: usize, len: usize) -> Option<Self> {
        let mut b = Self::new(len)?;
        crate::host::read_title(start as *const u8, &mut b.0).then_some(b)
    }
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut b = Self::new(bytes.len())?;
        b.0.copy_from_slice(bytes);
        Some(b)
    }
    fn hash(&self) -> [u8; 32] { *blake3::hash(&self.0).as_bytes() }
}
impl Drop for Baseline {
    fn drop(&mut self) { BASELINE_BYTES.fetch_sub(self.0.len() as u64, Relaxed); }
}

/// A readback object.
pub(crate) struct Readback {
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// In the coherent heap (else the write-combined heap).
    #[cfg(feature = "diagnostics")]
    coherent: bool,
    /// False once released. Holds release off while a landing is writing.
    alive: Mutex<bool>,
    order: Mutex<UploadOrder>,
    /// Its copy on the card, once made (the check's compares).
    #[cfg(feature = "diagnostics")]
    copy: Mutex<Weak<Shadow>>,
    /// Read-back buffers with the submission that last used each.
    buffers: Mutex<Vec<(ID3D12Resource, u64)>>,
    /// Submission and frame of each copy in the air, oldest first.
    in_air: Mutex<VecDeque<(u64, u64)>>,
    /// The frame the last landed copy was sent in, plus one (0: none).
    landed_sent: AtomicU64,
    /// Copies sent (not the check's compares).
    sent: AtomicU64,
    /// Odd while the layer writes its title memory (a landing); moved by
    /// every landing and every upload.
    seq: AtomicU64,
    /// The hash of its title memory as the layer last left it (a landing)
    /// or sent it up (an upload); `None` before either.
    hash: Mutex<Option<[u8; 32]>>,
    /// If known, the exact reference; its full hash is computed lazily
    /// only for implicit CPU writes or diagnostic verification.
    baseline: Mutex<Option<Baseline>>,
    #[cfg(feature = "diagnostics")]
    landings: AtomicU64,
    /// Read locks by what they found ([`Found`]).
    #[cfg(feature = "diagnostics")]
    reads: [AtomicU64; FOUND],
    /// CPU writes found at a lock's close.
    #[cfg(feature = "diagnostics")]
    cpu_writes: AtomicU64,
    /// With the check: title memory's hash at a read with no copy in the
    /// air, with `seq` and `sent` then, for a copy that only compares; and
    /// the frame of the last such read, plus one.
    #[cfg(feature = "diagnostics")]
    verify: Mutex<Option<([u8; 32], u64, u64)>>,
    #[cfg(feature = "diagnostics")]
    verified: AtomicU64,
    /// The frame the check last judged a read in, plus one.
    #[cfg(feature = "diagnostics")]
    checked: AtomicU64,
    #[cfg(feature = "diagnostics")]
    said: AtomicBool,
}

/// What a read lock found.
#[cfg(feature = "diagnostics")]
const FOUND: usize = 4;

impl Readback {
    fn lock_alive(&self) -> std::sync::MutexGuard<'_, bool> {
        self.alive.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Its copy on the card is `shadow` (`crate::shadow`, when it is made).
    pub(crate) fn copy_made(&self, shadow: &Arc<Shadow>) {
        #[cfg(feature = "diagnostics")]
        {
            *self.copy.lock().unwrap_or_else(|e| e.into_inner()) = Arc::downgrade(shadow);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = shadow;
    }

    /// A read-back buffer of its size that no submission in the air uses,
    /// noted as used by `number`.
    fn buffer(&self, host: &Host, number: u64) -> Option<ID3D12Resource> {
        const MOST: usize = 4;
        let finished = crate::host::finished();
        {
            let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            // The fence alone does not prove that the CPU has released
            // every readback reference. Never overwrite an outstanding copy.
            if let Some(b) = buffers.iter_mut().find(|(b, used)| *used <= finished && crate::host::references(b) == 1) {
                b.1 = number;
                return Some(b.0.clone());
            }
        }
        // Allocation may enter the driver: do not hold the pool lock.
        let buffer = host.read_back_buffer(crate::hostmem::Pool::ReadBack, self.len as u64)?;
        crate::host::name(&buffer, || format!("readback object {:#x}+{:#x}, copied back", self.start, self.len));
        add(BUFFERS, 1);
        add(BUFFER_BYTES, self.len as u64);
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if buffers.len() < MOST {
            buffers.push((buffer.clone(), number));
        }
        Some(buffer)
    }

    /// Marks the start of a landing write to title memory (even -> odd `seq`).
    fn begin_land(&self) {
        self.seq.fetch_add(1, Ordering::AcqRel);
        std::sync::atomic::fence(Ordering::Release);
    }

    /// Publishes `hash` and ends a landing write (odd -> even `seq`) under
    /// `self.hash` so readers cannot compare a pre-landing byte snapshot
    /// against a post-landing hash.
    fn finish_land(&self, hash: Option<[u8; 32]>) {
        let mut slot = self.hash.lock().unwrap_or_else(|e| e.into_inner());
        *slot = hash;
        self.seq.fetch_add(1, Ordering::Release);
    }

    /// Publishes an uploaded hash and advances `seq` by 2 under `self.hash`.
    #[cfg(test)]
    fn finish_upload(&self, hash: [u8; 32]) { self.finish_upload_hash(Some(hash)); }

    fn finish_upload_hash(&self, hash: Option<[u8; 32]>) {
        let mut slot = self.hash.lock().unwrap_or_else(|e| e.into_inner());
        *slot = hash;
        self.seq.fetch_add(2, Ordering::Release);
    }

    /// Evaluates `sample()` under the `seq` seqlock and compares it against
    /// `self.hash` only if `seq` remained unchanged and even across both the
    /// sample read and the `self.hash` lookup.
    fn compare_seqlocked(&self, sample: impl FnOnce() -> Option<[u8; 32]>) -> Compared {
        let seq = self.seq.load(Ordering::Acquire);
        if seq % 2 != 0 {
            return Compared::NotJudged;
        }
        let Some(now) = sample() else {
            return Compared::NotJudged;
        };
        std::sync::atomic::fence(Ordering::Acquire);
        let baseline = self.baseline.lock().unwrap_or_else(|e| e.into_inner());
        let mut slot = self.hash.lock().unwrap_or_else(|e| e.into_inner());
        if self.seq.load(Ordering::Acquire) != seq {
            return Compared::NotJudged;
        }
        if slot.is_none() {
            *slot = baseline.as_ref().map(Baseline::hash);
        }
        match *slot {
            Some(want) if want == now => Compared::Equal(now, seq),
            Some(_) => Compared::Different { now, seq, had_hash: true },
            None => Compared::Different { now, seq, had_hash: false },
        }
    }
}

/// Outcome of [`Readback::compare_seqlocked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compared {
    /// A landing or upload ran concurrently, or title memory was unreadable.
    NotJudged,
    /// Sample matched `self.hash` at the observed even `seq`.
    Equal([u8; 32], u64),
    /// Sample differed from `self.hash` (or `self.hash` was `None`) at an
    /// uncontested even `seq`.
    Different {
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        now: [u8; 32],
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        seq: u64,
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        had_hash: bool,
    },
}

/// By start; they do not overlap.
static OBJECTS: RwLock<BTreeMap<usize, Arc<Readback>>> = RwLock::new(BTreeMap::new());
/// Whether any was made (one relaxed load at every lock otherwise).
static ANY: AtomicBool = AtomicBool::new(false);

fn objects() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.read().unwrap_or_else(|e| e.into_inner())
}

fn objects_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Counts (since the start) -----

const MADE: usize = 0; // + heap (0 write-combined, 1 coherent)
const MADE_BYTES: usize = 2; // + heap
const RELEASED: usize = 4;
const OVER: usize = 5;
const WRITER_SUBMISSIONS: usize = 6;
const COPIES: usize = 7;
const COPY_BYTES: usize = 8;
const NO_BUFFER: usize = 9;
const NO_LIST: usize = 10;
const BUFFERS: usize = 11;
const BUFFER_BYTES: usize = 12;
const LANDED: usize = 13;
const LANDED_BYTES: usize = 14;
const LATENCY_FRAMES: usize = 15;
const LATENCY_MOST: usize = 16;
const GONE: usize = 17;
const NOT_MAPPED: usize = 18;
/// Read locks: every copy sent had landed; a newer copy in the air with
/// the last landed sent up to 1, 2, 3 or more frames before; a copy in the
/// air and none landed; no copy ever sent (the GPU never wrote it).
const READ_CURRENT: usize = 19;
const READ_IN_AIR: usize = 20; // + 0..3
const READ_NOTHING: usize = 23;
const READ_NEVER: usize = 24;
const WRITE_LOCKS: usize = 25;
/// At a lock's close: title memory as the layer left it; differing (a CPU
/// write), sent up whole, and its bytes; of them with a copy in the air;
/// of them before the copy was made (sent when it is); not judged (a
/// landing under way, not readable).
const CLOSES: usize = 26;
const CLOSE_UNCHANGED: usize = 27;
const CPU_WRITES: usize = 28;
const CPU_WRITE_BYTES: usize = 29;
const CPU_WRITES_IN_AIR: usize = 30;
const CPU_WRITES_NO_COPY: usize = 31;
const CLOSE_NOT_JUDGED: usize = 32;
/// The check.
#[cfg(feature = "diagnostics")]
const C_READS: usize = 33;
#[cfg(feature = "diagnostics")]
const C_EQUAL: usize = 34;
#[cfg(feature = "diagnostics")]
const C_DIFFERENT: usize = 35;
#[cfg(feature = "diagnostics")]
const C_NOT_HASHED: usize = 36;
#[cfg(feature = "diagnostics")]
const VERIFY_COPIES: usize = 37;
#[cfg(feature = "diagnostics")]
const VERIFY_EQUAL: usize = 38;
#[cfg(feature = "diagnostics")]
const VERIFY_DIFFERENT: usize = 39;
#[cfg(feature = "diagnostics")]
const VERIFY_SKIPPED: usize = 40;
const N: usize = 41;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

/// With the check: compares asked for and not yet sent.
#[cfg(feature = "diagnostics")]
static VERIFY_WAITING: AtomicBool = AtomicBool::new(false);

// ----- Naming -----

/// The title's creation of `[start, start + len)`, a readback object, was
/// taken as the GPU's (`crate::wcheap::registering`). Another one still
/// standing over its bytes (its release not seen) is let go (counted).
pub(crate) fn created(start: usize, len: usize, coherent: bool) {
    let rb = Arc::new(Readback {
        start,
        len,
        #[cfg(feature = "diagnostics")]
        coherent,
        alive: Mutex::new(true),
        order: Mutex::default(),
        #[cfg(feature = "diagnostics")]
        copy: Mutex::new(Weak::new()),
        buffers: Mutex::default(),
        in_air: Mutex::default(),
        landed_sent: AtomicU64::new(0),
        sent: AtomicU64::new(0),
        seq: AtomicU64::new(0),
        hash: Mutex::new(None),
        baseline: Mutex::new(Baseline::read(start, len)),
        #[cfg(feature = "diagnostics")]
        landings: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        reads: [const { AtomicU64::new(0) }; FOUND],
        #[cfg(feature = "diagnostics")]
        cpu_writes: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        verify: Mutex::new(None),
        #[cfg(feature = "diagnostics")]
        verified: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        checked: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        said: AtomicBool::new(false),
    });
    // What the layer leaves there to begin with is what the creation left:
    // a lock closed before the card copy is made (the title's forced reads)
    // is then judged against it, not taken for a CPU write.
    if rb.baseline.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        *rb.hash.lock().unwrap_or_else(|e| e.into_inner()) = title_hash(&rb);
    }
    let end = start + len;
    let mut map = objects_mut();
    let over: Vec<usize> = map.range(..end).rev().take_while(|(s, r)| *s + r.len > start).map(|(s, _)| *s).collect();
    let mut retired = Vec::with_capacity(over.len());
    for s in over {
        if let Some(old) = map.remove(&s) {
            *old.lock_alive() = false;
            add(OVER, 1);
            retired.push(old);
        }
    }
    map.insert(start, rb);
    ANY.store(true, Ordering::Release);
    drop(map);
    // The last Arc can own large baseline and D3D12 readback allocations.
    // Never destroy those while other threads are excluded from OBJECTS.
    drop(retired);
    add(MADE + usize::from(coherent), 1);
    add(MADE_BYTES + usize::from(coherent), len as u64);
    tracing::debug!(
        baseline_bytes = BASELINE_BYTES.load(Relaxed),
        start = format_args!("{start:#x}"),
        len,
        heap = if coherent { "coherent" } else { "write-combined" },
        "a readback object: the GPU's, copied back behind its writers"
    );
}

/// The readback object that starts at `start`.
pub(crate) fn at(start: usize) -> Option<Arc<Readback>> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    objects().get(&start).cloned()
}

/// The readback object over exactly `[start, start + len)`.
pub(crate) fn of(start: usize, len: usize) -> Option<Arc<Readback>> {
    at(start).filter(|r| r.len == len)
}

/// The readback object at `start` is released (or its creation failed):
/// its name goes and copies still in the air are not written. Whether one
/// was there.
pub(crate) fn released(start: usize) -> bool {
    if !ANY.load(Ordering::Acquire) {
        return false;
    }
    let mut map = objects_mut();
    let Some(rb) = map.remove(&start) else { return false };
    *rb.lock_alive() = false;
    drop(map);
    drop(rb);
    add(RELEASED, 1);
    true
}

// ----- The copies -----

/// The guest-address ranges one list declared written in a card copy.
#[derive(Clone)]
pub(crate) struct Writes {
    pub(crate) shadow: Arc<Shadow>,
    /// Sorted, nonempty intervals. Overlapping and touching intervals are joined.
    pub(crate) ranges: Vec<(usize, usize)>,
}

impl Writes {
    pub(crate) fn insert(&mut self, from: usize, to: usize) {
        let first = self.ranges.partition_point(|&(_, end)| end < from);
        let after = self.ranges.partition_point(|&(start, _)| start <= to);
        if first == after {
            self.ranges.insert(first, (from, to));
        } else {
            self.ranges[first] = (from.min(self.ranges[first].0), to.max(self.ranges[after - 1].1));
            self.ranges.drain(first + 1..after);
        }
    }
}

/// Subtract a newer CPU write from a pending GPU landing.
fn subtract_write(ranges: &mut Vec<(usize, usize)>, from: usize, to: usize) {
    if from >= to { return; }
    let mut remaining = Vec::with_capacity(ranges.len());
    for (a, b) in ranges.drain(..) {
        if b <= from || a >= to {
            remaining.push((a, b));
        } else {
            if a < from { remaining.push((a, from)); }
            if to < b { remaining.push((to, b)); }
        }
    }
    *ranges = remaining;
}

#[cfg(test)]
mod write_range_tests {
    use super::{subtract_write, Baseline, UploadOrder};

    #[test]
    fn exact_reference_changes_only_the_declared_interval() {
        let mut b = Baseline::from_bytes(&[1, 2, 3, 4]).unwrap();
        b.0[1..3].copy_from_slice(&[8, 9]);
        assert_eq!(b.hash(), *blake3::hash(&[1, 8, 9, 4]).as_bytes());
        assert_ne!(b.hash(), *blake3::hash(&[0, 8, 9, 0]).as_bytes());
    }

    #[test]
    fn staged_upload_protects_older_but_not_newer_copies() {
        let mut order = UploadOrder::default();
        let old = order.begin_copy();
        let upload = order.stage(20, 40);
        assert_eq!(&*order.landing_ranges(old, &[(0, 100)]), &[(0, 20), (40, 100)]);
        let before_drain = order.begin_copy();
        order.drain(upload);
        let new = order.begin_copy();
        assert_eq!(&*order.landing_ranges(before_drain, &[(0, 100)]), &[(0, 20), (40, 100)]);
        assert_eq!(&*order.landing_ranges(new, &[(0, 100)]), &[(0, 100)]);
        order.end_copy(old);
        order.end_copy(before_drain);
        assert!(order.writes.is_empty());
        order.end_copy(new);
    }

    #[test]
    fn recording_before_upload_drain_binds_to_execution_generation() {
        let mut order = UploadOrder::default();
        let old_flight = order.begin_copy();
        let recorded = order.begin_copy();
        let staged = order.stage(10, 30);
        order.drain(staged);
        let executing = order.rebind_copy(recorded);
        assert_eq!(&*order.landing_ranges(executing, &[(0, 40)]), &[(0, 40)]);
        assert_eq!(&*order.landing_ranges(old_flight, &[(0, 40)]), &[(0, 10), (30, 40)]);
        order.stage(30, 40);
        assert_eq!(&*order.landing_ranges(executing, &[(0, 40)]), &[(0, 30)]);
        order.end_copy(old_flight);
        order.end_copy(executing);
    }

    #[test]
    fn discard_requires_a_single_full_lock() {
        let mut order = UploadOrder::default();
        order.open.insert((0, 40), 2);
        assert!(!order.discard(0, 1, 40));
        order.open.insert((0, 40), 1);
        assert!(!order.discard(0, 1, 80));
        assert!(order.discard(0, 1, 40));
        assert_eq!(order.backing, 1);
        assert!(!order.discard(0, 2, 40));
    }

    #[test]
    fn open_window_is_protected_until_staging() {
        let mut order = UploadOrder::default();
        let old = order.begin_copy();
        order.open.insert((10, 30), 1);
        assert_eq!(&*order.landing_ranges(old, &[(0, 40)]), &[(0, 10), (30, 40)]);
        let upload = order.stage(10, 30);
        order.open.clear();
        assert_eq!(&*order.landing_ranges(old, &[(0, 40)]), &[(0, 10), (30, 40)]);
        order.drain(upload);
        let new = order.begin_copy();
        assert_eq!(&*order.landing_ranges(new, &[(0, 40)]), &[(0, 40)]);
    }

    #[test]
    fn splits_landing() {
        let mut ranges = vec![(0, 100), (120, 200)];
        subtract_write(&mut ranges, 20, 40);
        assert_eq!(ranges, vec![(0, 20), (40, 100), (120, 200)]);
        subtract_write(&mut ranges, 80, 150);
        assert_eq!(ranges, vec![(0, 20), (40, 80), (150, 200)]);
        subtract_write(&mut ranges, 0, 200);
        assert!(ranges.is_empty());
    }
}

/// One object's ranges to copy behind a submission, sharing a read-back buffer.
pub(super) struct Copy {
    rb: Arc<Readback>,
    /// Holds the card buffer until the copy has run.
    shadow: Arc<Shadow>,
    buffer: ID3D12Resource,
    /// Sorted, joined ranges copied, as offsets in the object.
    ranges: Vec<(usize, usize)>,
    /// Upload generation visible to the submission recording this copy.
    generation: Option<u64>,
    /// A copy that only compares (the check): title memory's hash at a
    /// read, with the object's `seq` and `sent` then.
    #[cfg(feature = "diagnostics")]
    verify: Option<([u8; 32], u64, u64)>,
}

impl Drop for Copy {
    fn drop(&mut self) {
        if let Some(generation) = self.generation {
            self.rb.order.lock().unwrap_or_else(|e| e.into_inner()).end_copy(generation);
        }
    }
}

impl Copy {
    fn bytes(&self) -> u64 {
        self.ranges.iter().map(|&(from, to)| (to - from) as u64).sum()
    }
}

/// A copy recorded behind a submission, landed once it has run.
pub(crate) struct Back {
    copy: Copy,
    /// Unique entry, removed even when the host list is reset or abandoned.
    ticket: Option<u64>,
    submission: u64,
    /// The frame it was sent in.
    frame: u64,
}

impl Drop for Back {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket else { return };
        let mut in_air = self.copy.rb.in_air.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = in_air.iter().position(|&(id, _)| id == ticket) {
            in_air.remove(i);
        }
    }
}

/// The ranges of readback objects the lists of `runs` declared written
/// (`HostList::readback_writes`), joined per object generation, with one
/// read-back buffer per object; with the check,
/// the compares asked for at reads of objects this submission does not
/// write.
pub(super) fn copies(host: &Host, runs: &[&HostList], number: u64) -> Vec<Copy> {
    if !ANY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut writes: Vec<(Arc<Readback>, Arc<Shadow>, Vec<_>)> = Vec::new();
    for run in runs {
        for Writes { shadow, mut ranges } in run.readback_writes() {
            let Some(rb) = shadow.readback().cloned() else { continue };
            ranges.retain_mut(|(from, to)| {
                *from = from.saturating_sub(rb.start);
                *to = to.saturating_sub(rb.start).min(rb.len);
                *from < *to
            });
            if ranges.is_empty() {
                continue;
            }
            match writes.iter_mut().find(|(_, copy, _)| Arc::ptr_eq(copy, &shadow)) {
                Some((_, _, merged)) => merged.extend(ranges),
                None => writes.push((rb, shadow, ranges)),
            }
        }
    }
    if !writes.is_empty() {
        add(WRITER_SUBMISSIONS, 1);
    }
    let mut out = Vec::with_capacity(writes.len());
    for (rb, shadow, ranges) in writes {
        if !*rb.lock_alive() {
            continue;
        }
        // Avoid allocating a readback for an already-replaced backing.
        if rb.order.lock().unwrap_or_else(|e| e.into_inner()).backing != shadow.backing() {
            continue;
        }
        let Some(buffer) = rb.buffer(host, number) else {
            add(NO_BUFFER, 1);
            continue;
        };
        let generation = {
            let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
            if order.backing != shadow.backing() { continue; }
            order.begin_copy()
        };
        out.push(Copy {
            generation: Some(generation),
            rb,
            shadow,
            buffer,
            ranges: joined(ranges),
            #[cfg(feature = "diagnostics")]
            verify: None,
        });
    }
    #[cfg(feature = "diagnostics")]
    if VERIFY_WAITING.swap(false, Relaxed) {
        let all: Vec<Arc<Readback>> = objects().values().cloned().collect();
        for rb in all {
            let Some(v) = rb.verify.lock().unwrap_or_else(|e| e.into_inner()).take() else { continue };
            let copy = rb.copy.lock().unwrap_or_else(|e| e.into_inner()).upgrade();
            let Some(shadow) = copy.filter(|_| !out.iter().any(|c| Arc::ptr_eq(&c.rb, &rb))) else {
                add(VERIFY_SKIPPED, 1);
                continue;
            };
            let Some(buffer) = rb.buffer(host, number) else {
                add(VERIFY_SKIPPED, 1);
                continue;
            };
            let len = rb.len;
            out.push(Copy { rb, shadow, buffer, ranges: vec![(0, len)], generation: None, verify: Some(v) });
        }
    }
    out
}

/// Records `copies` on `list`, behind what the submission's shaders wrote.
pub(super) fn record(list: &ID3D12GraphicsCommandList, copies: &[Copy]) {
    if copies.is_empty() {
        return;
    }
    crate::barriers::copy_before_on(list).unwrap_or_else(|e| crate::host::fail(format_args!("readback copy barrier: {e}")));
    // SAFETY: an open list; the card buffers and read-back buffers are live
    // (the copies hold them); each range lies inside both (the read-back
    // buffer has the object's size, the card buffer at least that).
    unsafe {
        for c in copies {
            for &(from, to) in &c.ranges {
                list.CopyBufferRegion(&c.buffer, from as u64, &c.shadow.buffer, from as u64, (to - from) as u64);
            }
        }
    }
}

/// The list holding `copies` could not be recorded.
pub(super) fn not_recorded(copies: &[Copy]) {
    add(NO_LIST, copies.len() as u64);
}

/// `copies` are recorded behind the submission `last` ends, sent in
/// `frame`: they land with it ([`land`]).
pub(super) fn recorded(last: &HostList, copies: Vec<Copy>, frame: u64, submission: u64) {
    if copies.is_empty() {
        return;
    }
    static NEXT_TICKET: AtomicU64 = AtomicU64::new(1);
    let mut backs = Vec::with_capacity(copies.len());
    for c in copies {
        #[cfg(feature = "diagnostics")]
        let compare = c.verify.is_some();
        #[cfg(not(feature = "diagnostics"))]
        let compare = false;
        let ticket = if compare {
            #[cfg(feature = "diagnostics")]
            add(VERIFY_COPIES, 1);
            None
        } else {
            add(COPIES, 1);
            add(COPY_BYTES, c.bytes());
            c.rb.sent.fetch_add(1, Relaxed);
            let id = NEXT_TICKET.fetch_add(1, Relaxed);
            c.rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).push_back((id, frame));
            Some(id)
        };
        backs.push(Back { copy: c, frame, ticket, submission });
    }
    last.defer_readback_backs(backs);
}

/// Copy commands are recorded before the submission drains its CPU
/// uploads. Bind their generation after that drain, before execution.
pub(crate) fn bind_submission(backs: &mut [Back], submission: u64) {
    for back in backs.iter_mut().filter(|b| b.submission == submission) {
        let c = &mut back.copy;
        let Some(old) = c.generation else { continue };
        let mut order = c.rb.order.lock().unwrap_or_else(|e| e.into_inner());
        if order.backing == c.shadow.backing() {
            c.generation = Some(order.rebind_copy(old));
        }
    }
}

/// The hash of the object's title memory now; `None` if not readable.
const HASH_CHUNK: usize = 64 << 10;

fn title_hash(rb: &Readback) -> Option<[u8; 32]> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.resize(rb.len.min(HASH_CHUNK), 0);
        let mut hash = blake3::Hasher::new();
        let mut at = 0;
        while at < rb.len {
            let n = (rb.len - at).min(HASH_CHUNK);
            let bytes = &mut s[..n];
            if !crate::host::read_title((rb.start + at) as *const u8, bytes) { return None; }
            hash.update(bytes);
            at += n;
        }
        Some(*hash.finalize().as_bytes())
    })
}

/// The copies of a submission that has run: each range written at the
/// title's address as the layer's own write.
pub(crate) fn land(backs: Vec<Back>) {
    let _zone = larp_tracy::zone!("copies back: readback objects land");
    let frame = crate::frame::current();
    for back in backs {
        let c = &back.copy;
        let rb = &c.rb;
        #[cfg(feature = "diagnostics")]
        if let Some(v) = c.verify {
            verify(c, v);
            continue;
        }
        // Back::drop removes this exact ticket after landing (or cancellation).
        let waited = frame.saturating_sub(back.frame);
        add(LATENCY_FRAMES, waited);
        EVER[LATENCY_MOST].fetch_max(waited, Relaxed);
        let alive = rb.lock_alive();
        if !*alive {
            add(GONE, 1);
            continue;
        }
        // Serialise staging snapshots with landing. An older copy must not
        // overwrite a CPU upload staged after its submission was prepared.
        let order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
        if order.backing != c.shadow.backing() { continue; }
        let ranges = order.landing_ranges(c.generation.expect("non-verify copy"), &c.ranges);
        if ranges.is_empty() { continue; }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: ranges[0].0, End: ranges.last().unwrap().1 };
        // SAFETY: our read-back buffer, written by the submission that has
        // run; the range lies inside it.
        if unsafe { c.buffer.Map(0, Some(&read), Some(&mut data)) }.is_err() || data.is_null() {
            add(NOT_MAPPED, 1);
            once!("a readback object's read-back buffer could not be mapped: not written");
            continue;
        }
        rb.begin_land();
        let mut baseline = rb.baseline.lock().unwrap_or_else(|e| e.into_inner());
        let mut full_hash = None;
        for &(from, to) in ranges.iter() {
            let at = rb.start + from;
            let len = to - from;
            // SAFETY: this interval lies in the mapped GPU readback.
            let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(from), len) };
            let written = crate::watch::our_write(at, len, || {
                crate::host::write_mapped(at as *mut u8, bytes.as_ptr(), len)
            });
            if written {
                if let Some(b) = baseline.as_mut() {
                    b.0[from..to].copy_from_slice(bytes);
                } else if from == 0 && to == rb.len {
                    *baseline = Baseline::from_bytes(bytes);
                    if baseline.is_none() { full_hash = Some(*blake3::hash(bytes).as_bytes()); }
                }
            } else {
                // A failed/partial guest write cannot establish an exact reference.
                *baseline = None;
                full_hash = None;
            }
        }
        // SAFETY: mapped above; nothing written.
        unsafe { c.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        // Never bless unrelated CPU changes by hashing all guest memory
        // after a partial landing. The exact reference is updated only
        // with bytes that actually landed.
        rb.finish_land(full_hash);
        drop(baseline);
        rb.landed_sent.fetch_max(back.frame.saturating_add(1), Relaxed);
        #[cfg(feature = "diagnostics")]
        rb.landings.fetch_add(1, Relaxed);
        add(LANDED, 1);
        add(LANDED_BYTES, ranges.iter().map(|&(from, to)| (to - from) as u64).sum());
        drop(order);
    }
}

/// `bytes`, the object's title memory, went up to its card copy
/// (`crate::shadow`'s uploads): what the layer left on the card.
pub(crate) fn stage_upload(rb: &Readback, at: usize, into: &mut [u8]) -> u64 {
    let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
    let end = at + into.len();
    // Read exactly the declared interval. The reference is updated with
    // those bytes only; defer whole-object hashing until a read-lock check.
    thread_local! {
        static UPLOAD: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    UPLOAD.with(|scratch| {
        let mut bytes = scratch.borrow_mut();
        bytes.resize(into.len().min(HASH_CHUNK), 0);
        let mut baseline = rb.baseline.lock().unwrap_or_else(|e| e.into_inner());
        let full = at == 0 && end == rb.len;
        if full && baseline.is_none() { *baseline = Baseline::new(rb.len); }
        let need_hash = full && baseline.is_none();
        let mut hasher = blake3::Hasher::new();
        let mut readable = true;
        for (i, dst) in into.chunks_mut(HASH_CHUNK).enumerate() {
            let from = at + i * HASH_CHUNK;
            let source = &mut bytes[..dst.len()];
            if !crate::host::read_title((rb.start + from) as *const u8, source) {
                readable = false;
                break;
            }
            dst.copy_from_slice(source);
            if let Some(b) = baseline.as_mut() { b.0[from..from + dst.len()].copy_from_slice(source); }
            if need_hash { hasher.update(source); }
        }
        if !readable {
            // Preserve the previous whole-range zero fallback, not a mix
            // of valid prefix and unreadable suffix. Never read WC mapping.
            into.fill(0);
            if let Some(b) = baseline.as_mut() { b.0[at..end].fill(0); }
            if need_hash {
                hasher = blake3::Hasher::new();
                bytes.fill(0);
                let mut left = into.len();
                while left != 0 {
                    let n = left.min(HASH_CHUNK);
                    hasher.update(&bytes[..n]);
                    left -= n;
                }
            }
        }
        let hash = need_hash.then(|| *hasher.finalize().as_bytes());
        // No exact reference and a partial upload: keep the hash unknown,
        // never treat unuploaded bytes as synchronized.
        rb.finish_upload_hash(hash);
    });
    order.stage(at, end)
}

/// The upload has been taken for a submission, before its lists run.
pub(crate) fn upload_drained(rb: &Readback, backing: u64, generation: u64) {
    let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
    if order.backing == backing { order.drain(generation); }
}

/// The full explicit lock is already open. Reject all subsequent landings
/// from the replaced allocation, including submissions recorded later.
pub(crate) fn discard_backing(rb: &Readback, old: u64, next: u64) -> bool {
    let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
    if !order.discard(old, next, rb.len) { return false; }
    rb.seq.fetch_add(2, Ordering::Release);
    rb.landed_sent.store(0, Relaxed);
    true
}

// ----- The title's locks -----

/// `tex_lock` returned true on the readback object `rb`; `read`: mode 1
/// (`gbuf_readback_try_lock` sets it). A read finds title memory as it is,
/// the newest copy landed, and is counted by what that is; nothing waits.
pub(crate) fn locked(rb: &Readback, read: bool) {
    if !read {
        add(WRITE_LOCKS, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::debug!(
                start = format_args!("{:#x}", rb.start),
                len = rb.len,
                "readback objects: a lock that may write on one (its close sends a CPU write up; said once; counted)"
            );
        });
        return;
    }
    let in_air = rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).front().map(|&(_, frame)| frame);
    let landed = rb.landed_sent.load(Relaxed);
    let frame = crate::frame::current();
    let found = match (landed, in_air) {
        (0, None) => {
            add(READ_NEVER, 1);
            3
        }
        (0, Some(_)) => {
            add(READ_NOTHING, 1);
            2
        }
        (_, Some(_)) => {
            let age = frame.saturating_sub(landed - 1).clamp(1, 3);
            add(READ_IN_AIR + age as usize - 1, 1);
            1
        }
        (_, None) => {
            add(READ_CURRENT, 1);
            0
        }
    };
    #[cfg(feature = "diagnostics")]
    {
        rb.reads[found].fetch_add(1, Relaxed);
        check(rb, in_air.is_none(), frame);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = found;
}

/// `tex_unlock` is about to run on a lock of the readback object `rb`:
/// title memory differing from what the layer last left there is a CPU
/// write, which goes up whole to the card ahead of the next submission.
pub(crate) fn closing(rb: &Readback) {
    add(CLOSES, 1);
    // A landing cannot change the comparison reference between detecting
    // a CPU write and protecting its range. Do not retain order over staging.
    let range = (0, rb.len);
    {
        let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
        match rb.compare_seqlocked(|| title_hash(rb)) {
            Compared::NotJudged => {
                add(CLOSE_NOT_JUDGED, 1);
                return;
            }
            Compared::Equal(_, _) => {
                add(CLOSE_UNCHANGED, 1);
                return;
            }
            Compared::Different { .. } => {}
        }
        *order.open.entry(range).or_default() += 1;
    }
    add(CPU_WRITES, 1);
    add(CPU_WRITE_BYTES, rb.len as u64);
    #[cfg(feature = "diagnostics")]
    rb.cpu_writes.fetch_add(1, Relaxed);
    if !rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        add(CPU_WRITES_IN_AIR, 1);
    }
    if !crate::shadow::readback_written(rb) {
        add(CPU_WRITES_NO_COPY, 1);
    }
    let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
    close_window(&mut order, range);
}

fn lock_range(rb: &Readback, address: usize, size: usize) -> Option<(usize, usize)> {
    let from = address.checked_sub(rb.start)?;
    let to = from.checked_add(size)?;
    (from < to && to <= rb.len).then_some((from, to))
}

/// An explicit write window is protected before returning its pointer to
/// the title, not merely when the upload is eventually staged.
pub(crate) fn opening_write(rb: &Readback, address: usize, size: usize) {
    let Some(range) = lock_range(rb, address, size) else { return };
    let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
    *order.open.entry(range).or_default() += 1;
}

/// Explicit CPU write windows, including read-write, are protected from
/// older GPU landings until staging. Read-write can be a read only in
/// practice: avoid uploading when an exact reference proves no change.
pub(crate) fn closing_write(rb: &Readback, address: usize, size: usize, read_write: bool) {
    let Some(range) = lock_range(rb, address, size) else { closing(rb); return };
    let unchanged = {
        let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
        if !order.open.contains_key(&range) {
            drop(order);
            closing(rb);
            return;
        }
        let unchanged = read_write && range_matches_baseline(rb, range);
        if unchanged { close_window(&mut order, range); }
        unchanged
    };
    if unchanged {
        add(CLOSES, 1);
        add(CLOSE_UNCHANGED, 1);
        return;
    }
    add(CLOSES, 1);
    add(CPU_WRITES, 1);
    add(CPU_WRITE_BYTES, size as u64);
    #[cfg(feature = "diagnostics")]
    rb.cpu_writes.fetch_add(1, Relaxed);
    if !rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        add(CPU_WRITES_IN_AIR, 1);
    }
    // Leave the active window in place until its staging snapshot has
    // installed the generation. Do not hold order across OWNED_SENDS.
    if !crate::shadow::readback_written_range(rb, Some((address, size))) {
        add(CPU_WRITES_NO_COPY, 1);
    }
    let mut order = rb.order.lock().unwrap_or_else(|e| e.into_inner());
    close_window(&mut order, range);
}

fn close_window(order: &mut UploadOrder, range: (usize, usize)) {
    if let Some(n) = order.open.get_mut(&range) {
        *n -= 1;
        if *n == 0 { order.open.remove(&range); }
    }
}

/// Caller holds order, preventing a landing or upload from changing the
/// reference while this bounded comparison runs. No heap allocation.
fn range_matches_baseline(rb: &Readback, (from, to): (usize, usize)) -> bool {
    let baseline = rb.baseline.lock().unwrap_or_else(|e| e.into_inner());
    let Some(b) = baseline.as_ref() else { return false };
    let mut scratch = [0u8; 4096];
    for (i, expected) in b.0[from..to].chunks(scratch.len()).enumerate() {
        let at = rb.start + from + i * scratch.len();
        let bytes = &mut scratch[..expected.len()];
        if !crate::host::read_title(at as *const u8, bytes) || bytes != expected { return false; }
    }
    true
}

// ----- The check -----

/// The check at a read lock (diagnostics builds), once a frame per
/// object: title memory against what the layer last left there; and every
/// few frames, with no copy in the air, a copy behind the next submission
/// that only compares the card's bytes with title memory at this read.
#[cfg(feature = "diagnostics")]
fn check(rb: &Readback, nothing_in_air: bool, frame: u64) {
    if rb.checked.swap(frame + 1, Relaxed) == frame + 1 {
        return;
    }
    add(C_READS, 1);
    let (have, seq, equal) = match rb.compare_seqlocked(|| title_hash(rb)) {
        Compared::NotJudged => {
            add(C_NOT_HASHED, 1);
            return;
        }
        Compared::Equal(have, seq) => (have, seq, Some(true)),
        Compared::Different { now, seq, had_hash } => (now, seq, had_hash.then_some(false)),
    };
    const VERIFY_EVERY: u64 = 8;
    let last = rb.verified.load(Relaxed);
    if nothing_in_air && (last == 0 || frame + 1 >= last + VERIFY_EVERY) {
        rb.verified.store(frame + 1, Relaxed);
        *rb.verify.lock().unwrap_or_else(|e| e.into_inner()) = Some((have, seq, rb.sent.load(Relaxed)));
        VERIFY_WAITING.store(true, Relaxed);
    }
    match equal {
        None => add(C_NOT_HASHED, 1),
        Some(true) => add(C_EQUAL, 1),
        Some(false) => {
            add(C_DIFFERENT, 1);
            if !rb.said.swap(true, Relaxed) {
                tracing::debug!(
                    start = format_args!("{:#x}", rb.start),
                    len = rb.len,
                    "readback objects checked: title memory at a read lock differs from what the layer last left \
                     there (said once per object)"
                );
            }
        }
    }
}

/// A copy that only compares: the card's bytes, unchanged by any landing,
/// upload or copy sent since the read, against title memory's hash then.
#[cfg(feature = "diagnostics")]
fn verify(copy: &Copy, (hash, seq, sent): ([u8; 32], u64, u64)) {
    let rb = &copy.rb;
    if !*rb.lock_alive() || rb.seq.load(Ordering::Acquire) != seq || rb.sent.load(Relaxed) != sent {
        add(VERIFY_SKIPPED, 1);
        return;
    }
    let mut data = std::ptr::null_mut();
    let read = D3D12_RANGE { Begin: 0, End: rb.len };
    // SAFETY: our read-back buffer of the object's size, written by the
    // submission that has run.
    if unsafe { copy.buffer.Map(0, Some(&read), Some(&mut data)) }.is_err() || data.is_null() {
        add(VERIFY_SKIPPED, 1);
        return;
    }
    // SAFETY: mapped above, `len` bytes.
    let card = *blake3::hash(unsafe { std::slice::from_raw_parts(data.cast::<u8>().cast_const(), rb.len) }).as_bytes();
    // SAFETY: mapped above; nothing written.
    unsafe { copy.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
    if card == hash {
        add(VERIFY_EQUAL, 1);
    } else {
        add(VERIFY_DIFFERENT, 1);
        static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&rb.start) {
            said.push(rb.start);
            tracing::warn!(
                start = format_args!("{:#x}", rb.start),
                len = rb.len,
                "readback objects checked: the card's bytes differ from title memory at a read lock with no copy in \
                 the air (said once per object)"
            );
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `super::report`).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames: f64) {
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
    // Now, by heap and size: objects, and since their making copies sent,
    // landed, read locks by what they found, CPU writes found.
    #[derive(Default)]
    struct Group {
        n: u64,
        sent: u64,
        landed: u64,
        reads: [u64; FOUND],
        cpu: u64,
    }
    let mut groups: BTreeMap<(bool, usize), Group> = BTreeMap::new();
    let mut now = [(0u64, 0u64); 2];
    for rb in objects().values() {
        let g = groups.entry((rb.coherent, rb.len)).or_default();
        g.n += 1;
        g.sent += rb.sent.load(Relaxed);
        g.landed += rb.landings.load(Relaxed);
        for (i, r) in rb.reads.iter().enumerate() {
            g.reads[i] += r.load(Relaxed);
        }
        g.cpu += rb.cpu_writes.load(Relaxed);
        let h = &mut now[usize::from(rb.coherent)];
        h.0 += 1;
        h.1 += rb.len as u64;
    }
    let landed = d[LANDED] + d[GONE] + d[NOT_MAPPED];
    tracing::debug!(
        "  copies back of readback objects (the GPU's from their creation, copied back behind the submissions that \
         write them; never refreshed or asked about): now {} in the coherent heap ({:.3} MB), {} in the write-combined \
         heap ({:.3} MB); since the start made {} / {} ({:.2} / {:.2} MB), released {}, let go under a creation over them \
         {} (expected 0). Per frame: submissions writing one {:.1}; copies {:.1} ({:.3} MB); not made: no read-back \
         buffer {:.2}, no list {:.2}; read-back buffers made {:.2} ({:.3} MB); landed {:.1} ({:.3} MB), frames from send \
         to landing mean {:.2} (most since the start {}); not written: released {:.2}, not mapped {:.2}",
        now[1].0,
        now[1].1 as f64 / 1e6,
        now[0].0,
        now[0].1 as f64 / 1e6,
        ever[MADE + 1],
        ever[MADE],
        ever[MADE_BYTES + 1] as f64 / 1e6,
        ever[MADE_BYTES] as f64 / 1e6,
        ever[RELEASED],
        ever[OVER],
        per(WRITER_SUBMISSIONS),
        per(COPIES),
        mb(COPY_BYTES),
        per(NO_BUFFER),
        per(NO_LIST),
        per(BUFFERS),
        mb(BUFFER_BYTES),
        per(LANDED),
        mb(LANDED_BYTES),
        if landed > 0 { d[LATENCY_FRAMES] as f64 / landed as f64 } else { 0.0 },
        ever[LATENCY_MOST],
        per(GONE),
        per(NOT_MAPPED),
    );
    tracing::debug!(
        "  readback objects' locks per frame: read locks {:.2}: every copy sent had landed (the newest GPU write \
         handed back) {:.2}, a newer copy in the air (the last landed handed back, its copy sent up to 1 frame before \
         {:.2}, 2 {:.2}, 3 or more {:.2}), a copy in the air and none landed {:.2}, no copy ever sent (the GPU never \
         wrote it) {:.2}; locks that may write {:.2} (since the start {}); at a lock's close {:.2}: title memory as the \
         layer left it {:.2}, a CPU write found and the object sent up whole {:.2} ({:.3} MB; of them with a copy in the \
         air {:.2}, before its card copy was made {:.2}), not judged {:.2}; the read waits for no copy (0 ms); since the \
         start {} read locks, {} with a copy in the air, {} CPU writes found",
        per(READ_CURRENT)
            + per(READ_IN_AIR)
            + per(READ_IN_AIR + 1)
            + per(READ_IN_AIR + 2)
            + per(READ_NOTHING)
            + per(READ_NEVER),
        per(READ_CURRENT),
        per(READ_IN_AIR),
        per(READ_IN_AIR + 1),
        per(READ_IN_AIR + 2),
        per(READ_NOTHING),
        per(READ_NEVER),
        per(WRITE_LOCKS),
        ever[WRITE_LOCKS],
        per(CLOSES),
        per(CLOSE_UNCHANGED),
        per(CPU_WRITES),
        mb(CPU_WRITE_BYTES),
        per(CPU_WRITES_IN_AIR),
        per(CPU_WRITES_NO_COPY),
        per(CLOSE_NOT_JUDGED),
        (READ_CURRENT..=READ_NEVER).map(|i| ever[i]).sum::<u64>(),
        (READ_IN_AIR..=READ_NOTHING).map(|i| ever[i]).sum::<u64>(),
        ever[CPU_WRITES],
    );
    for ((coherent, len), g) in &groups {
        tracing::debug!(
            "  readback objects of {len} B in the {} heap: {} now; since their making copies sent {}, landed {}; read \
             locks {} (every copy landed {}, a newer copy in the air {}, a copy in the air and none landed {}, never \
             written {}); CPU writes found at a lock's close {}",
            if *coherent { "coherent" } else { "write-combined" },
            g.n,
            g.sent,
            g.landed,
            g.reads.iter().sum::<u64>(),
            g.reads[0],
            g.reads[1],
            g.reads[2],
            g.reads[3],
            g.cpu,
        );
    }
    tracing::debug!(
        "  readback objects checked per frame, read locks judged (once a frame per \
         object) {:.2}: title memory against what the layer last left there: equal {:.2}, different {:.2}, not \
         hashed {:.2}; copies that only compare {:.2}: the card's bytes equal to title memory at the read {:.2}, \
         different {:.2} (expected 0), not judged {:.2}; since the start {} judged, {} different, {} compares, {} \
         the card different",
        per(C_READS),
        per(C_EQUAL),
        per(C_DIFFERENT),
        per(C_NOT_HASHED),
        per(VERIFY_COPIES),
        per(VERIFY_EQUAL),
        per(VERIFY_DIFFERENT),
        per(VERIFY_SKIPPED),
        ever[C_READS],
        ever[C_DIFFERENT],
        ever[VERIFY_EQUAL] + ever[VERIFY_DIFFERENT],
        ever[VERIFY_DIFFERENT],
    );
}
