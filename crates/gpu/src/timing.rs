//! GPU time of a pass (#15), measured with D3D11 timestamp queries.
//!
//! The CPU only *queues* GPU work, so CPU timers can't say how long the GPU
//! spent on it. Instead we ask the GPU to write its own clock (a "timestamp
//! query") before and after the pass. A "disjoint" query around both says
//! the clock's frequency and whether it stayed steady (it can jump if the
//! GPU changes power state), in which case that sample is dropped.
//!
//! The answers arrive a frame or two later. Waiting for them would stall the
//! CPU, so we keep [`IN_FLIGHT`] sets of queries and read the oldest one
//! without flushing; a set that isn't ready is simply read later. All queries
//! are created up front, so measuring allocates nothing per frame.

use std::time::Duration;

use windows::Win32::Graphics::Direct3D11::{
    D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC,
    D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Device, ID3D11DeviceContext,
    ID3D11Query,
};

use crate::Result;

/// Frames whose results may be outstanding at once.
const IN_FLIGHT: usize = 4;

struct Slot {
    disjoint: ID3D11Query,
    start: ID3D11Query,
    end: ID3D11Query,
    /// Begun and ended, result not read yet.
    pending: bool,
}

pub(crate) struct GpuTimer {
    slots: [Slot; IN_FLIGHT],
    /// The slot the next `begin` uses; also the oldest one in flight.
    next: usize,
}

fn query(device: &ID3D11Device, kind: D3D11_QUERY_DESC) -> Result<ID3D11Query> {
    let mut q = None;
    // SAFETY: `kind` is a valid query description; the out-pointer is a live
    // local of the right type.
    unsafe { device.CreateQuery(&kind, Some(&mut q))? };
    Ok(q.expect("CreateQuery succeeded without a query"))
}

impl GpuTimer {
    pub(crate) fn new(device: &ID3D11Device) -> Result<Self> {
        let desc = |kind| D3D11_QUERY_DESC {
            Query: kind,
            MiscFlags: 0,
        };
        let slot = || -> Result<Slot> {
            Ok(Slot {
                disjoint: query(device, desc(D3D11_QUERY_TIMESTAMP_DISJOINT))?,
                start: query(device, desc(D3D11_QUERY_TIMESTAMP))?,
                end: query(device, desc(D3D11_QUERY_TIMESTAMP))?,
                pending: false,
            })
        };
        Ok(Self {
            slots: [slot()?, slot()?, slot()?, slot()?],
            next: 0,
        })
    }

    /// Marks the start of the pass. Pair with [`GpuTimer::end`].
    pub(crate) fn begin(&mut self, ctx: &ID3D11DeviceContext) {
        let s = &mut self.slots[self.next];
        // Reusing a slot whose result was never read just drops that sample.
        s.pending = false;
        // SAFETY: live queries on the same device as `ctx`. A disjoint query
        // is bracketed with Begin/End; a timestamp query only takes End.
        unsafe {
            ctx.Begin(&s.disjoint);
            ctx.End(&s.start);
        }
    }

    /// Marks the end of the pass.
    pub(crate) fn end(&mut self, ctx: &ID3D11DeviceContext) {
        let s = &mut self.slots[self.next];
        // SAFETY: as in `begin`; this closes the disjoint query begun there.
        unsafe {
            ctx.End(&s.end);
            ctx.End(&s.disjoint);
        }
        s.pending = true;
        self.next = (self.next + 1) % IN_FLIGHT;
    }

    /// The GPU time of the oldest finished pass not read yet, if any. Never
    /// waits. Call about once per frame.
    pub(crate) fn poll(&mut self, ctx: &ID3D11DeviceContext) -> Option<Duration> {
        // Oldest first: the slots after `next`, wrapping around.
        for k in 0..IN_FLIGHT {
            let i = (self.next + k) % IN_FLIGHT;
            if !self.slots[i].pending {
                continue;
            }
            let s = &mut self.slots[i];
            // GetData leaves the output untouched until the result is ready
            // (the `windows` crate maps "not ready" to Ok), so a zero
            // frequency / zero timestamp means "not yet".
            let mut dj = D3D11_QUERY_DATA_TIMESTAMP_DISJOINT::default();
            let (mut t0, mut t1) = (0u64, 0u64);
            let flags = D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32;
            // SAFETY: each output pointer is a live local of exactly the
            // size passed, matching the query's result type.
            unsafe {
                let _ = ctx.GetData(
                    &s.disjoint,
                    Some((&raw mut dj).cast()),
                    size_of_val(&dj) as u32,
                    flags,
                );
                if dj.Frequency == 0 {
                    return None; // the oldest isn't ready, so newer ones aren't either
                }
                let _ = ctx.GetData(&s.start, Some((&raw mut t0).cast()), 8, flags);
                let _ = ctx.GetData(&s.end, Some((&raw mut t1).cast()), 8, flags);
            }
            if t0 == 0 || t1 == 0 {
                return None;
            }
            s.pending = false;
            if dj.Disjoint.as_bool() || t1 < t0 {
                continue; // the clock jumped; drop this sample
            }
            return Some(ticks(t1 - t0, dj.Frequency));
        }
        None
    }
}

/// `n` ticks of a `freq` Hz clock as a Duration.
fn ticks(n: u64, freq: u64) -> Duration {
    Duration::from_nanos((u128::from(n) * 1_000_000_000 / u128::from(freq.max(1))) as u64)
}

#[cfg(test)]
mod tests {
    use super::{GpuTimer, ticks};
    use crate::Gpu;
    use std::time::Duration;

    #[test]
    fn converts_ticks() {
        assert_eq!(ticks(1_000, 1_000_000), Duration::from_millis(1));
        assert_eq!(ticks(5, 0), Duration::from_secs(5)); // never divides by 0
    }

    /// On WARP (CI has no GPU): an empty pass is measured, eventually.
    #[test]
    fn measures_a_pass() {
        let gpu = Gpu::warp().unwrap();
        let mut timer = GpuTimer::new(&gpu.device).unwrap();
        assert_eq!(timer.poll(&gpu.context), None);
        timer.begin(&gpu.context);
        timer.end(&gpu.context);
        let mut got = None;
        for _ in 0..2000 {
            // SAFETY: plain call on our live context; submits queued work.
            unsafe { gpu.context.Flush() };
            got = timer.poll(&gpu.context);
            if got.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let d = got.expect("timestamp result never arrived");
        assert!(d < Duration::from_secs(1), "{d:?}");
        assert_eq!(timer.poll(&gpu.context), None, "each sample is read once");
    }
}
