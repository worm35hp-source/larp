//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`reserve_placement`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look_with<T>(read: impl FnOnce(Option<Figures>, u64) -> T) -> T {
    look_with_refresh(false, read)
}

fn look_with_refresh<T>(refresh: bool, read: impl FnOnce(Option<Figures>, u64) -> T) -> T {
    let host = crate::host::host_if_initialized();
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Do not cache an absent host; still serialize budget reservations.
    let Some(host) = host else { return read(None, 0) };
    if !refresh && l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return read(l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    l.figures = host.video_memory().map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    read(l.figures, l.heaps)
}

fn look() -> (Option<Figures>, u64) {
    look_with(|f, heaps| (f, heaps))
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The native cache policy sees the same conservative estimate as the
/// adaptive sweep. Keep the original estimate when the feature is off.
pub(crate) fn figures_for_trim() -> Option<Figures> {
    look_with(|f, heaps| f.map(|mut f| {
        if adaptive_buffers() { f.used = effective_used(f, heaps); }
        f
    }))
}

/// Last available sample for logging. Calling look here could refresh the
/// budget and reset the allocation counters just to produce a report.
pub(crate) fn last_figures() -> Option<Figures> {
    LOOK.try_lock().ok()?.figures
}

/// Experimental, reversible placement of idle registered buffer copies.
static ADAPTIVE_BUFFERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn ask_adaptive_buffers(enabled: bool) {
    ADAPTIVE_BUFFERS.store(enabled, Relaxed);
}

pub(crate) fn adaptive_buffers() -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("LARP_ADAPTIVE_BUFFERS").ok()
        .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(true),
            "0" | "off" | "false" | "no" => Some(false),
            _ => None,
        })).unwrap_or_else(|| ADAPTIVE_BUFFERS.load(Relaxed))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BufferPressure { Trim(u64), Hold, Grow(u64) }

/// Hysteresis: reserve room for texture streaming, and require a wider
/// margin before moving a hot RAM buffer back onto the card.
fn buffer_pressure(f: Figures, used: u64) -> BufferPressure {
    match buffer_pressure_at(used, f.target(), f.reserve()) {
        BufferPressure::Grow(n) => {
            // A promotion must fit the same limit as the eventual allocation.
            let room = placement_ceiling(f).saturating_sub(used);
            if room == 0 { BufferPressure::Hold } else { BufferPressure::Grow(n.min(room)) }
        }
        pressure => pressure,
    }
}

fn placement_ceiling(f: Figures) -> u64 {
    // Preserve the original streaming headroom; adaptive placement must
    // never use a looser ceiling than the normal allocation path.
    (f.budget / 10 * 8).min(f.target().saturating_sub(f.reserve()))
}

// Called while LOOK is held: the sample and placement reservations belong
// to one epoch. Texture heap growth since that sample is not free capacity.
fn effective_used(f: Figures, heaps_at_look: u64) -> u64 {
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(heaps_at_look));
    f.used.saturating_add(grown)
        .saturating_add(PLACED_SINCE.load(Relaxed))
        .saturating_add(PLACING.load(Relaxed))
        .saturating_add(GROWING.load(Relaxed))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u64)]
enum Phase { Normal, CacheTrim, WaitRelease, BufferEvict, Recovery }

impl Phase {
    fn blocks_placement(self) -> bool {
        matches!(self, Self::CacheTrim | Self::WaitRelease | Self::BufferEvict)
    }
}

#[derive(Debug)]
struct Coordinator {
    phase: Phase,
    high_ticks: u8,
    low_ticks: u8,
    waited_pending: bool,
}

impl Coordinator {
    const fn new() -> Self {
        Self { phase: Phase::Normal, high_ticks: 0, low_ticks: 0, waited_pending: false }
    }

    fn step(&mut self, pressure: BufferPressure, pending: bool, emergency: bool) -> BufferPressure {
        match pressure {
            BufferPressure::Trim(n) => {
                self.low_ticks = 0;
                self.high_ticks = self.high_ticks.saturating_add(1);
                // The first sweep is for native cache cleanup. On the next
                // sweep, take a new budget sample. Give deferred drops one
                // more sweep to settle, but never wait indefinitely.
                if self.high_ticks == 1 && !emergency {
                    self.phase = Phase::CacheTrim;
                    BufferPressure::Hold
                } else if pending && !self.waited_pending && !emergency {
                    self.waited_pending = true;
                    self.phase = Phase::WaitRelease;
                    BufferPressure::Hold
                } else {
                    // A newly retired batch gets a chance to settle too.
                    // Persistent pressure still makes progress every other
                    // sweep; emergency pressure bypasses the grace.
                    self.waited_pending = false;
                    self.phase = Phase::BufferEvict;
                    BufferPressure::Trim(n)
                }
            }
            BufferPressure::Hold => {
                self.high_ticks = 0;
                self.low_ticks = 0;
                self.waited_pending = false;
                self.phase = if pending { Phase::WaitRelease } else { Phase::Normal };
                BufferPressure::Hold
            }
            BufferPressure::Grow(n) => {
                self.high_ticks = 0;
                self.waited_pending = false;
                if pending {
                    self.low_ticks = 0;
                    self.phase = Phase::WaitRelease;
                    return BufferPressure::Hold;
                }
                self.low_ticks = self.low_ticks.saturating_add(1);
                self.phase = Phase::Recovery;
                // Require two consecutive low-pressure sweeps before
                // scheduling a rebuild on the card.
                if self.low_ticks >= 2 { BufferPressure::Grow(n) } else { BufferPressure::Hold }
            }
        }
    }
}

static COORDINATOR: Mutex<Coordinator> = Mutex::new(Coordinator::new());
static PHASE: AtomicU64 = AtomicU64::new(Phase::Normal as u64);
static RELEASE_PENDING: AtomicU64 = AtomicU64::new(0);
static RELEASE_COMPLETED: AtomicU64 = AtomicU64::new(0);

/// A token is held *after* the resource in the retirement tuple, so it
/// completes only after Drop, including the deferred reaper path. These
/// are estimates of backing bytes, not credit to spend on new allocations.
pub(crate) struct ReleaseCredit(u64);
impl Drop for ReleaseCredit {
    fn drop(&mut self) {
        RELEASE_COMPLETED.fetch_add(self.0, Relaxed);
        RELEASE_PENDING.fetch_sub(self.0, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn track_release(bytes: u64) -> ReleaseCredit {
    RELEASE_PENDING.fetch_add(bytes, Relaxed);
    ReleaseCredit(bytes)
}

fn phase() -> Phase {
    match PHASE.load(std::sync::atomic::Ordering::Acquire) {
        1 => Phase::CacheTrim,
        2 => Phase::WaitRelease,
        3 => Phase::BufferEvict,
        4 => Phase::Recovery,
        _ => Phase::Normal,
    }
}

/// Called once per native sweep, after the ordinary caches were offered a
/// chance to trim. Mip drops may free space inside a heap rather than VRAM;
/// never subtract pending or dropped bytes from the DXGI usage sample.
pub(crate) fn coordinated_pressure(mip_pending: Option<u64>) -> BufferPressure {
    let mut ctl = COORDINATOR.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !adaptive_buffers() {
        *ctl = Coordinator::new();
        PHASE.store(Phase::Normal as u64, std::sync::atomic::Ordering::Release);
        return BufferPressure::Hold;
    }
    // A native sweep may have dropped resources after the last cached
    // DXGI sample. Refresh once here, not on each resource allocation.
    look_with_refresh(true, |f, heaps| {
        let Some(f) = f else {
            *ctl = Coordinator::new();
            PHASE.store(Phase::Normal as u64, std::sync::atomic::Ordering::Release);
            return BufferPressure::Hold;
        };
        let used = effective_used(f, heaps);
        let pending = mip_pending.is_none_or(|n| n != 0)
            || RELEASE_PENDING.load(std::sync::atomic::Ordering::Acquire) != 0;
        // Only bypass the normal grace interval if the actual budget is
        // exhausted, not merely when the softer texture reserve is touched.
        let decision = ctl.step(buffer_pressure(f, used), pending, used >= f.budget);
        PHASE.store(ctl.phase as u64, std::sync::atomic::Ordering::Release);
        decision
    })
}

fn buffer_pressure_at(used: u64, target: u64, reserve: u64) -> BufferPressure {
    let high = target.saturating_sub(reserve);
    let low = high.saturating_sub(reserve).saturating_sub(128 << 20);
    if used > high {
        BufferPressure::Trim(used - high)
    } else if used < low {
        BufferPressure::Grow(low - used)
    } else {
        BufferPressure::Hold
    }
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;
    #[test]
    fn admission_never_wraps_or_spends_unavailable_capacity() {
        assert!(fits(100, 28, 128));
        assert!(!fits(100, 29, 128));
        assert!(!fits(129, 0, 128));
        assert!(!fits(u64::MAX - 1, 2, u64::MAX));
    }

    #[test]
    fn cache_gets_first_chance_and_pending_release_has_a_bound() {
        let mut ctl = Coordinator::new();
        let trim = BufferPressure::Trim(256 << 20);
        assert_eq!(ctl.step(trim, false, false), BufferPressure::Hold);
        assert_eq!(ctl.phase, Phase::CacheTrim);
        assert_eq!(ctl.step(trim, true, false), BufferPressure::Hold);
        assert_eq!(ctl.phase, Phase::WaitRelease);
        assert_eq!(ctl.step(trim, true, false), trim);
        assert_eq!(ctl.phase, Phase::BufferEvict);
        assert_eq!(ctl.step(trim, true, false), BufferPressure::Hold);
        assert_eq!(ctl.step(trim, true, false), trim);
    }

    #[test]
    fn native_cleanup_can_avoid_adaptive_eviction() {
        let mut ctl = Coordinator::new();
        assert_eq!(ctl.step(BufferPressure::Trim(1), false, false), BufferPressure::Hold);
        assert_eq!(ctl.step(BufferPressure::Hold, false, false), BufferPressure::Hold);
        assert_eq!(ctl.phase, Phase::Normal);
    }

    #[test]
    fn recovery_needs_two_samples_and_no_pending_release() {
        let mut ctl = Coordinator::new();
        let grow = BufferPressure::Grow(128 << 20);
        assert_eq!(ctl.step(grow, false, false), BufferPressure::Hold);
        assert_eq!(ctl.step(grow, true, false), BufferPressure::Hold);
        assert!(ctl.phase.blocks_placement());
        assert_eq!(ctl.step(grow, false, false), BufferPressure::Hold);
        assert_eq!(ctl.step(grow, false, false), grow);
        assert!(!ctl.phase.blocks_placement());
    }

    #[test]
    fn emergency_does_not_wait_for_pending_release() {
        let mut ctl = Coordinator::new();
        let trim = BufferPressure::Trim(256 << 20);
        assert_eq!(ctl.step(trim, true, true), trim);
        assert!(ctl.phase.blocks_placement());
    }

    #[test]
    fn promotion_cannot_exceed_normal_placement_ceiling() {
        let f = Figures { budget: 16 << 30, system: 16 << 30, used: 0 };
        let limit = placement_ceiling(f);
        assert_eq!(buffer_pressure(f, limit), BufferPressure::Hold);
        assert_eq!(buffer_pressure(f, limit - 1), BufferPressure::Grow(1));
    }

    #[test]
    fn hysteresis_keeps_middle_band_stable() {
        let mib = 1u64 << 20;
        assert_eq!(buffer_pressure_at(7500*mib, 7680*mib, 512*mib), BufferPressure::Trim(332*mib));
        assert_eq!(buffer_pressure_at(7000*mib, 7680*mib, 512*mib), BufferPressure::Hold);
        assert_eq!(buffer_pressure_at(6200*mib, 7680*mib, 512*mib), BufferPressure::Grow(328*mib));
    }
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn reserve_growth(bytes: u64) -> Option<GrowthReservation> {
    look_with(|f, at_look| {
        let adaptive = adaptive_buffers();
        if let Some(f) = f {
            let used = if adaptive {
                effective_used(f, at_look)
            } else {
                let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
                f.used.saturating_add(grown)
            };
            if !fits(used, bytes, f.target()) { return None; }
        }
        let bytes = if adaptive { bytes } else { 0 };
        if bytes != 0 {
            GROWING.fetch_add(bytes, Relaxed);
        }
        Some(GrowthReservation(bytes))
    })
}

/// The D3D12MA call runs outside LOOK. Its allocated heap is subsequently
/// visible in texheap::bytes; never carry its reservation as extra usage.
pub(crate) struct GrowthReservation(u64);
impl Drop for GrowthReservation {
    fn drop(&mut self) {
        // With adaptive placement disabled the reservation carries no bytes.
        // Do not reacquire the global budget lock for a no-op release.
        if self.0 == 0 { return; }
        let _look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        GROWING.fetch_sub(self.0, Relaxed);
    }
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn reserve_placement(bytes: u64) -> Option<PlacementReservation> {
    look_with(|f, heaps| {
        let adaptive = adaptive_buffers();
        if adaptive && phase().blocks_placement() { return None; }
        if adaptive && f.is_none() { return None; }
        if let Some(f) = f {
            let (used, limit) = if adaptive {
                (effective_used(f, heaps), placement_ceiling(f))
            } else {
                (f.used.saturating_add(PLACED_SINCE.load(Relaxed)).saturating_add(PLACING.load(Relaxed)),
                 f.budget / 10 * 8)
            };
            if !fits(used, bytes, limit) { return None; }
        }
        PLACING.fetch_add(bytes, Relaxed);
        Some(PlacementReservation { bytes, committed: false })
    })
}

fn fits(used: u64, bytes: u64, limit: u64) -> bool {
    used <= limit && bytes <= limit - used
}

/// Keep a reservation alive across sample refreshes until the actual
/// allocation returns. Failed or refused allocations spend no budget.
/// A successful allocation remains charged until the next sample.
pub(crate) struct PlacementReservation { bytes: u64, committed: bool }

impl PlacementReservation {
    pub(crate) fn commit(mut self) { self.committed = true; }
}

impl Drop for PlacementReservation {
    fn drop(&mut self) {
        let _look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.committed { PLACED_SINCE.fetch_add(self.bytes, Relaxed); }
        PLACING.fetch_sub(self.bytes, Relaxed);
    }
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`reserve_placement`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);
/// In-flight allocations survive a sample refresh.
static PLACING: AtomicU64 = AtomicU64::new(0);
static GROWING: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {} MB in heaps of one texture",
            mb(crate::texheap::BLOCK),
            mb(all.saturating_sub(pooled))
        )
    });
    let adaptive = if adaptive_buffers() {
        let [down, down_bytes, up, up_bytes, ram, ram_bytes, card, card_bytes, blocked] = crate::shadow::adaptive_stats();
        format!("; adaptive buffers (cumulative): selected RAM {down}/{} MiB, selected VRAM {up}/{} MiB, rebuilt RAM {ram}/{} MiB, rebuilt VRAM {card}/{} MiB, blocked {blocked}; coordinator {:?}, shadow backing pending {} MiB, dropped {} MiB (cumulative)",
            mb(down_bytes), mb(up_bytes), mb(ram_bytes), mb(card_bytes), phase(),
            mb(RELEASE_PENDING.load(Relaxed)), mb(RELEASE_COMPLETED.load(Relaxed)))
    } else { String::new() };
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB{adaptive}",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}
