//! A queue of copies and launches that the device runs in order while the host goes on, events that time them, and
//! captured graphs that replay a recorded sequence with a single driver call.

use crate::driver::Handle;
use crate::{result, Buffer, Element, Error, Gpu, Module, Pinned};
use gpu_core::{Arg, Launch};
use std::cell::Cell;
use std::ffi::{c_int, c_uint};
use std::marker::PhantomData;

/// `CU_STREAM_NON_BLOCKING`: do not synchronize implicitly with the legacy default stream, so capturing on one stream
/// does not conflict with default-stream calls on other threads.
const STREAM_NON_BLOCKING: c_uint = 1;

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: capture only this thread's stream calls, so other threads may keep using the
/// driver while a graph is recorded.
const CAPTURE_THREAD_LOCAL: c_int = 1;

thread_local! {
    static CAPTURING: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn is_capturing() -> bool {
    CAPTURING.with(|depth| depth.get() > 0)
}

pub struct Stream<'g> {
    gpu: &'g Gpu,
    handle: Handle,
}

/// What may be put on a stream inside `Stream::scope`. All that it borrows stays borrowed until the stream is done, as
/// with `std::thread::scope`.
pub struct Scope<'scope, 'env: 'scope> {
    stream: &'scope Stream<'scope>,
    borrows: PhantomData<&'env mut &'env ()>,
}

/// What may be recorded into a `Graph` inside `Stream::capture`.
pub struct Capture<'a, 'g> {
    stream: &'a Stream<'g>,
}

/// An instantiated CUDA graph of copies and kernel launches, ready to replay on any stream of the same `Gpu`.
pub struct Graph<'g> {
    gpu: &'g Gpu,
    exec: Handle,
}

/// Waits when it goes, so a panic in a scope still waits for the device.
struct Wait<'a, 'g>(&'a Stream<'g>);

impl Drop for Wait<'_, '_> {
    fn drop(&mut self) {
        // A stream that can't be waited for has failed, and runs nothing more. `scope` reports it too.
        let _ = self.0.synchronize();
    }
}

/// Ends stream capture if the capture closure panics, so the stream is not left stuck in capture mode.
struct EndCapture<'a, 'g> {
    stream: &'a Stream<'g>,
    active: bool,
}

impl Drop for EndCapture<'_, '_> {
    fn drop(&mut self) {
        if self.active && self.stream.gpu.enter().is_ok() {
            let mut raw = std::ptr::null_mut();
            // SAFETY: capture was begun on this stream and has not ended yet.
            let _ = unsafe { (self.stream.gpu.api.stream_end_capture)(self.stream.handle, &mut raw) };
            if !raw.is_null() {
                // SAFETY: `cuStreamEndCapture` produced `raw` and it is destroyed once.
                let _ = unsafe { (self.stream.gpu.api.graph_destroy)(raw) };
            }
        }
        CAPTURING.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

impl<'g> Stream<'g> {
    /// Waits for all that is on the stream.
    pub fn synchronize(&self) -> Result<(), Error> {
        self.gpu.enter()?;
        // SAFETY: the stream is live.
        result("cuStreamSynchronize", unsafe { (self.gpu.api.stream_synchronize)(self.handle) })
    }

    /// Runs `work`, which puts copies and launches on the stream, and returns once they are all done.
    pub fn scope<'env, R>(
        &'env self,
        work: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let scope = Scope { stream: self, borrows: PhantomData };
        let wait = Wait(self);
        let done = work(&scope);
        std::mem::forget(wait);
        self.synchronize()?;
        done
    }

    /// Records the copies and launches put on the stream by `work` into an executable `Graph`.
    ///
    /// Nothing runs during capture. If `work` returns an error or panics, capture is ended and the stream stays usable.
    pub fn capture(&self, work: impl FnOnce(&Capture<'_, 'g>) -> Result<(), Error>) -> Result<Graph<'g>, Error> {
        let _lock = if is_capturing() {
            None
        } else {
            Some(crate::CAPTURE.write().unwrap_or_else(|poisoned| poisoned.into_inner()))
        };
        self.gpu.enter()?;
        // SAFETY: `self.handle` is a non-default stream created by `cuStreamCreate`.
        result("cuStreamBeginCapture_v2", unsafe {
            (self.gpu.api.stream_begin_capture)(self.handle, CAPTURE_THREAD_LOCAL)
        })?;
        CAPTURING.with(|depth| depth.set(depth.get() + 1));
        let mut guard = EndCapture { stream: self, active: true };
        let recorded = work(&Capture { stream: self });
        guard.active = false;

        let mut raw = std::ptr::null_mut();
        // SAFETY: capture was begun on `self.handle` above and has not ended yet.
        let end_code = unsafe { (self.gpu.api.stream_end_capture)(self.handle, &mut raw) };
        drop(guard);
        drop(_lock);

        if let Err(error) = recorded {
            if !raw.is_null() {
                // SAFETY: `raw` was returned by `cuStreamEndCapture` and is destroyed once.
                let _ = unsafe { (self.gpu.api.graph_destroy)(raw) };
            }
            return Err(error);
        }
        if end_code != 0 {
            if !raw.is_null() {
                // SAFETY: `raw` was returned by `cuStreamEndCapture` and is destroyed once.
                let _ = unsafe { (self.gpu.api.graph_destroy)(raw) };
            }
            return result("cuStreamEndCapture", end_code).map(|()| unreachable!());
        }

        let mut exec = std::ptr::null_mut();
        // SAFETY: `raw` is a valid captured `CUgraph`, and `exec` receives the instantiated `CUgraphExec`.
        let inst_code = unsafe { (self.gpu.api.graph_instantiate)(&mut exec, raw, 0) };
        // SAFETY: `raw` is no longer needed once instantiated (or on failure) and is destroyed once.
        let _ = unsafe { (self.gpu.api.graph_destroy)(raw) };
        result("cuGraphInstantiateWithFlags", inst_code)?;
        Ok(Graph { gpu: self.gpu, exec })
    }

    /// Replays a captured graph on this stream, without waiting for it to finish.
    ///
    /// # Safety
    ///
    /// Every module, device buffer and pinned host allocation referenced by the graph must stay alive until the stream
    /// is synchronized, and the host must not race on pinned memory read or written by the graph while it runs.
    pub unsafe fn replay(&self, graph: &Graph<'_>) -> Result<(), Error> {
        if !std::ptr::eq(graph.gpu, self.gpu) {
            return Err(Error::OtherGpu);
        }
        self.gpu.enter()?;
        // SAFETY: `graph.exec` and `self.handle` are live and belong to the same GPU.
        result("cuGraphLaunch", unsafe { (self.gpu.api.graph_launch)(graph.exec, self.handle) })
    }

    /// Marks this point of the stream: the event happens when the device gets there.
    pub fn record(&self, event: &Event<'_>) -> Result<(), Error> {
        if !std::ptr::eq(event.gpu.context, self.gpu.context) {
            return Err(Error::Driver { call: "cuEventRecord", code: 1 });
        }
        self.gpu.enter()?;
        // SAFETY: the event and the stream are live, and belong to the same GPU.
        result("cuEventRecord", unsafe { (self.gpu.api.event_record)(event.handle, self.handle) })
    }
}

impl<'scope, 'env> Scope<'scope, 'env> {
    /// Copies to the device, after what is already on the stream.
    pub fn write<T: Element>(&self, to: &'env Buffer<'_, T>, from: &'env Pinned<'_, T>) -> Result<(), Error> {
        if !std::ptr::eq(to.gpu.context, self.stream.gpu.context)
            || !std::ptr::eq(from.gpu.context, self.stream.gpu.context)
        {
            return Err(Error::Driver { call: "cuMemcpyHtoDAsync_v2", code: 1 });
        }
        let size = to.matching(from.len())?;
        self.stream.gpu.enter()?;
        if size == 0 {
            return Ok(());
        }
        // SAFETY: both have `size` bytes, stay borrowed until the scope has waited, and the host's pages are pinned.
        let code = unsafe {
            (self.stream.gpu.api.copy_to_device_later)(to.address, from.as_ptr().cast(), size, self.stream.handle)
        };
        result("cuMemcpyHtoDAsync_v2", code)
    }

    /// Copies to the host, after what is already on the stream.
    pub fn read<T: Element>(&self, from: &'env Buffer<'_, T>, to: &'env mut Pinned<'_, T>) -> Result<(), Error> {
        if !std::ptr::eq(from.gpu.context, self.stream.gpu.context)
            || !std::ptr::eq(to.gpu.context, self.stream.gpu.context)
        {
            return Err(Error::Driver { call: "cuMemcpyDtoHAsync_v2", code: 1 });
        }
        let size = from.matching(to.len())?;
        self.stream.gpu.enter()?;
        if size == 0 {
            return Ok(());
        }
        // SAFETY: as above, and `to` is borrowed mutably until the scope has waited.
        let code = unsafe {
            (self.stream.gpu.api.copy_to_host_later)(to.as_mut_ptr().cast(), from.address, size, self.stream.handle)
        };
        result("cuMemcpyDtoHAsync_v2", code)
    }

    /// Launches a kernel, after what is already on the stream.
    ///
    /// # Safety
    ///
    /// As `Module::launch`. The buffers whose addresses are among the arguments also have to live until the scope
    /// ends.
    pub unsafe fn launch(
        &self,
        module: &'env Module<'_>,
        kernel: &str,
        launch: &Launch,
        arguments: &[Arg],
    ) -> Result<(), Error> {
        if !std::ptr::eq(module.gpu.context, self.stream.gpu.context) {
            return Err(Error::Driver { call: "cuLaunchKernel", code: 1 });
        }
        // SAFETY: as the caller says.
        unsafe { module.start(kernel, launch, arguments, self.stream.handle) }
    }

    /// Replays a captured graph, after what is already on the stream.
    ///
    /// # Safety
    ///
    /// As `Stream::replay`, until the scope ends.
    pub unsafe fn replay(&self, graph: &'env Graph<'_>) -> Result<(), Error> {
        // SAFETY: as the caller says, and `Stream::scope` synchronizes before returning.
        unsafe { self.stream.replay(graph) }
    }
}

impl<'a, 'g> Capture<'a, 'g> {
    /// Records an asynchronous host-to-device copy from pinned memory into the graph.
    pub fn write<T: Element>(&self, to: &Buffer<'_, T>, from: &Pinned<'_, T>) -> Result<(), Error> {
        if !std::ptr::eq(to.gpu, self.stream.gpu) || !std::ptr::eq(from.gpu, self.stream.gpu) {
            return Err(Error::OtherGpu);
        }
        let size = to.matching(from.len())?;
        self.stream.gpu.enter()?;
        if size == 0 {
            return Ok(());
        }
        // SAFETY: `self.stream.handle` is in capture mode; no bytes move until `Graph` is replayed, and both have
        // `size` bytes.
        let code = unsafe {
            (self.stream.gpu.api.copy_to_device_later)(to.address, from.as_ptr().cast(), size, self.stream.handle)
        };
        result("cuMemcpyHtoDAsync_v2", code)
    }

    /// Records an asynchronous device-to-host copy into pinned memory in the graph.
    pub fn read<T: Element>(&self, from: &Buffer<'_, T>, to: &mut Pinned<'_, T>) -> Result<(), Error> {
        if !std::ptr::eq(from.gpu, self.stream.gpu) || !std::ptr::eq(to.gpu, self.stream.gpu) {
            return Err(Error::OtherGpu);
        }
        let size = from.matching(to.len())?;
        self.stream.gpu.enter()?;
        if size == 0 {
            return Ok(());
        }
        // SAFETY: `self.stream.handle` is in capture mode; no bytes move until `Graph` is replayed, and both have
        // `size` bytes.
        let code = unsafe {
            (self.stream.gpu.api.copy_to_host_later)(to.as_mut_ptr().cast(), from.address, size, self.stream.handle)
        };
        result("cuMemcpyDtoHAsync_v2", code)
    }

    /// Records a kernel launch into the graph.
    ///
    /// # Safety
    ///
    /// As `Module::launch`. The launch bounds and argument types are checked now; the module and any device buffers
    /// named in `arguments` must stay alive whenever the resulting `Graph` is replayed.
    pub unsafe fn launch(
        &self,
        module: &Module<'_>,
        kernel: &str,
        launch: &Launch,
        arguments: &[Arg],
    ) -> Result<(), Error> {
        if !std::ptr::eq(module.gpu, self.stream.gpu) {
            return Err(Error::OtherGpu);
        }
        // SAFETY: as the caller says.
        unsafe { module.start(kernel, launch, arguments, self.stream.handle) }
    }
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        if !self.exec.is_null() && self.gpu.enter().is_ok() {
            // SAFETY: `self.exec` is from `cuGraphInstantiateWithFlags` and is destroyed once.
            unsafe { (self.gpu.api.graph_exec_destroy)(self.exec) };
        }
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        if self.gpu.enter().is_ok() {
            // SAFETY: the stream was created once, and no scope of it is left.
            unsafe { (self.gpu.api.stream_destroy)(self.handle) };
        }
    }
}

pub struct Event<'g> {
    gpu: &'g Gpu,
    handle: Handle,
}

impl Event<'_> {
    /// Waits until the event has happened.
    pub fn synchronize(&self) -> Result<(), Error> {
        self.gpu.enter()?;
        // SAFETY: the event is live.
        result("cuEventSynchronize", unsafe { (self.gpu.api.event_synchronize)(self.handle) })
    }

    /// The milliseconds from `earlier` to this one. Both have to have been recorded, and to have happened.
    pub fn since(&self, earlier: &Event<'_>) -> Result<f32, Error> {
        if !std::ptr::eq(earlier.gpu.context, self.gpu.context) {
            return Err(Error::Driver { call: "cuEventElapsedTime", code: 1 });
        }
        self.gpu.enter()?;
        let mut milliseconds = 0.0;
        // SAFETY: the events are live, and the driver refuses those that haven't happened.
        let code = unsafe { (self.gpu.api.event_elapsed)(&mut milliseconds, earlier.handle, self.handle) };
        result("cuEventElapsedTime", code)?;
        Ok(milliseconds)
    }
}

impl Drop for Event<'_> {
    fn drop(&mut self) {
        if self.gpu.enter().is_ok() {
            // SAFETY: the event was created once.
            unsafe { (self.gpu.api.event_destroy)(self.handle) };
        }
    }
}

impl Gpu {
    pub fn stream(&self) -> Result<Stream<'_>, Error> {
        self.enter()?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: the pointer leads to a handle.
        result("cuStreamCreate", unsafe { (self.api.stream_create)(&mut handle, STREAM_NON_BLOCKING) })?;
        Ok(Stream { gpu: self, handle })
    }

    pub fn event(&self) -> Result<Event<'_>, Error> {
        self.enter()?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: the pointer leads to a handle.
        result("cuEventCreate", unsafe { (self.api.event_create)(&mut handle, 0) })?;
        Ok(Event { gpu: self, handle })
    }
}
