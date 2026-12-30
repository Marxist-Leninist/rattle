//! The tests that launch kernels run where there is a GPU, and say so where there is none, as on CI.

use super::*;
use gpu_core::{Dim3, Param};

/// `vector_add(a, b, out, n)` adds two arrays of `f32`, one thread for each element.
const ADD: &str = "
.version 8.0
.target sm_70
.address_size 64
.visible .entry vector_add(.param .u64 a, .param .u64 b, .param .u64 out, .param .u32 n)
{
    .reg .pred %p;
    .reg .u32 %r<5>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [n];
    setp.ge.u32 %p, %r3, %r4;
    @%p ret;
    ld.param.u64 %rd0, [a];
    ld.param.u64 %rd1, [b];
    ld.param.u64 %rd2, [out];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
    ret;
}
";

/// The first GPU, unless this machine has no driver or no GPU.
fn first() -> Option<Gpu> {
    match Gpu::new(0) {
        Ok(gpu) => Some(gpu),
        // `CUDA_ERROR_NO_DEVICE`.
        Err(Error::NoDriver | Error::Driver { code: 100, .. }) => {
            eprintln!("no GPU here: nothing was launched");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

fn numbers(count: usize, step: f32) -> Vec<f32> {
    (0..count).map(|i| i as f32 * step).collect()
}

fn add_arguments(a: &Buffer<f32>, b: &Buffer<f32>, out: &Buffer<f32>, count: usize) -> [Arg; 4] {
    [a.arg(), b.arg(), out.arg(), Arg::U32(count as u32)]
}

#[test]
fn a_gpu_that_is_not_there_is_an_error() {
    assert!(Gpu::new(10_000).is_err());
    assert!(matches!(Gpu::new(u32::MAX), Err(Error::TooLarge | Error::NoDriver | Error::OldDriver(_))));
}

#[test]
fn a_kernel_adds_two_arrays_and_leaves_what_is_past_them() {
    let Some(gpu) = first() else { return };
    assert!(!gpu.name().unwrap().is_empty());
    let module = gpu.load(ADD).unwrap();
    for count in [1, 3, 256, 300, 10_000] {
        let a = gpu.buffer_from(&numbers(count, 1.0)).unwrap();
        let b = gpu.buffer_from(&numbers(count, 0.5)).unwrap();
        let out = gpu.buffer_from(&vec![-1.0f32; count + 37]).unwrap();
        let launch = Launch::over(count as u32, 256).unwrap();
        // SAFETY: each buffer has `count` numbers or more.
        unsafe { module.launch("vector_add", &launch, &add_arguments(&a, &b, &out, count)).unwrap() };
        let mut got = vec![0.0; count + 37];
        out.read(&mut got).unwrap();
        let mut expected = numbers(count, 1.5);
        expected.resize(count + 37, -1.0);
        assert_eq!(got, expected, "{count}");
    }
}

#[test]
fn a_stream_copies_launches_and_times() {
    let Some(gpu) = first() else { return };
    let module = gpu.load(ADD).unwrap();
    let count = 100_000;
    let mut host = gpu.pinned::<f32>(count).unwrap();
    host.copy_from_slice(&numbers(count, 1.0));
    let mut back = gpu.pinned::<f32>(count).unwrap();
    let a = gpu.buffer::<f32>(count).unwrap();
    let out = gpu.buffer::<f32>(count).unwrap();
    let stream = gpu.stream().unwrap();
    let (before, after) = (gpu.event().unwrap(), gpu.event().unwrap());

    stream.record(&before).unwrap();
    stream
        .scope(|scope| {
            scope.write(&a, &host)?;
            let launch = Launch::over(count as u32, 256).unwrap();
            // SAFETY: the buffers have `count` numbers and live longer than the scope.
            unsafe { scope.launch(&module, "vector_add", &launch, &add_arguments(&a, &a, &out, count))? };
            scope.read(&out, &mut back)
        })
        .unwrap();
    stream.record(&after).unwrap();
    after.synchronize().unwrap();

    assert_eq!(&back[..], &numbers(count, 2.0)[..]);
    let milliseconds = after.since(&before).unwrap();
    assert!(milliseconds >= 0.0, "{milliseconds}");
}

#[test]
fn what_cannot_be_right_is_refused_before_the_driver_runs_it() {
    let Some(gpu) = first() else { return };
    let module = gpu.load(ADD).unwrap();
    let a = gpu.buffer::<f32>(4).unwrap();
    let launch = Launch::over(4, 4).unwrap();
    let launched = |kernel: &str, launch: &Launch, arguments: &[Arg]| {
        // SAFETY: nothing of this is launched.
        unsafe { module.launch(kernel, launch, arguments) }
    };
    let right = add_arguments(&a, &a, &a, 4);
    assert!(matches!(launched("absent", &launch, &right), Err(Error::NoKernel(_))));
    let short = launched("vector_add", &launch, &right[..3]);
    assert!(matches!(short, Err(Error::Arguments(ArgError::Count { declared: 4, given: 3 }))));
    let wrong = launched("vector_add", &launch, &[right[0], right[1], right[2], Arg::U64(4)]);
    assert!(matches!(wrong, Err(Error::Arguments(ArgError::Type { at: 3, declared: Param::Bits(32) }))));
    let large = Launch { block: Dim3::line(2048), ..launch };
    assert!(matches!(launched("vector_add", &large, &right), Err(Error::Launch(LaunchError::BlockTooLarge))));

    assert!(matches!(a.write(&[0.0; 5]), Err(Error::Lengths { buffer: 4, slice: 5 })));
    assert!(matches!(gpu.load(".version 8.0\nnonsense"), Err(Error::Module(_))));
    assert!(matches!(gpu.buffer::<f64>(usize::MAX), Err(Error::TooLarge)));
    assert!(gpu.buffer::<f32>(0).unwrap().is_empty());
    assert!(gpu.pinned::<f32>(0).unwrap().is_empty());
}

#[test]
fn a_graph_captures_and_replays_across_updated_pinned_inputs() {
    let Some(gpu) = first() else { return };
    let module = gpu.load(ADD).unwrap();
    let count = 16_384;
    let mut host_in = gpu.pinned::<f32>(count).unwrap();
    let mut host_out = gpu.pinned::<f32>(count).unwrap();
    let a = gpu.buffer::<f32>(count).unwrap();
    let mid = gpu.buffer::<f32>(count).unwrap();
    let out = gpu.buffer::<f32>(count).unwrap();
    let stream = gpu.stream().unwrap();
    let launch = Launch::over(count as u32, 256).unwrap();

    // Capture a multi-step sequence: H2D -> mid = a + a -> out = mid + a (= 3*a) -> D2H.
    let graph = stream
        .capture(|cap| {
            cap.write(&a, &host_in)?;
            // SAFETY: each buffer holds `count` elements and stays live across every replay.
            unsafe {
                cap.launch(&module, "vector_add", &launch, &add_arguments(&a, &a, &mid, count))?;
                cap.launch(&module, "vector_add", &launch, &add_arguments(&mid, &a, &out, count))?;
            }
            cap.read(&out, &mut host_out)
        })
        .unwrap();

    // Nothing ran during capture.
    assert!(host_out.iter().all(|&x| x == 0.0));

    // Replay 1 via `Stream::replay` + `Event` timing.
    host_in.copy_from_slice(&numbers(count, 1.0));
    let (before, after) = (gpu.event().unwrap(), gpu.event().unwrap());
    stream.record(&before).unwrap();
    // SAFETY: `module`, `a`, `mid`, `out`, `host_in`, `host_out` are live and untouched until synchronized.
    unsafe { stream.replay(&graph).unwrap() };
    stream.record(&after).unwrap();
    after.synchronize().unwrap();
    assert_eq!(&host_out[..], &numbers(count, 3.0)[..]);
    assert!(after.since(&before).unwrap() >= 0.0);

    // Replay 2 on a second stream of the same GPU, via `Scope::replay`, with updated pinned inputs.
    host_in.copy_from_slice(&numbers(count, 2.5));
    let other_stream = gpu.stream().unwrap();
    other_stream
        .scope(|scope| {
            // SAFETY: all captured resources stay live until `scope` synchronizes.
            unsafe { scope.replay(&graph) }
        })
        .unwrap();
    assert_eq!(&host_out[..], &numbers(count, 7.5)[..]);
}

#[test]
fn a_failed_or_panicking_capture_leaves_the_stream_usable_and_cross_gpu_is_refused() {
    let Some(gpu) = first() else { return };
    let module = gpu.load(ADD).unwrap();
    let count = 256;
    let a = gpu.buffer::<f32>(count).unwrap();
    let out = gpu.buffer::<f32>(count).unwrap();
    let mut host_in = gpu.pinned::<f32>(count).unwrap();
    let mut host_out = gpu.pinned::<f32>(count).unwrap();
    let wrong_len = gpu.pinned::<f32>(count + 1).unwrap();
    let stream = gpu.stream().unwrap();
    let launch = Launch::over(count as u32, 64).unwrap();

    // Error during capture must end capture cleanly without poisoning the stream.
    let err = stream.capture(|cap| cap.write(&a, &wrong_len));
    assert!(matches!(err, Err(Error::Lengths { buffer: 256, slice: 257 })));

    // Panic during capture must also end capture cleanly via the drop guard.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = stream.capture(|cap| {
            cap.write(&a, &host_in)?;
            panic!("abort capture");
        });
    }));
    assert!(panicked.is_err());

    // Cross-GPU resources are refused in both capture and replay.
    let other = Gpu::new(0).unwrap();
    let other_buf = other.buffer::<f32>(count).unwrap();
    let other_pinned = other.pinned::<f32>(count).unwrap();
    let other_module = other.load(ADD).unwrap();
    let other_stream = other.stream().unwrap();
    assert!(matches!(stream.capture(|cap| cap.write(&other_buf, &host_in)), Err(Error::OtherGpu)));
    assert!(matches!(stream.capture(|cap| cap.write(&a, &other_pinned)), Err(Error::OtherGpu)));
    assert!(matches!(
        stream.capture(|cap| unsafe { cap.launch(&other_module, "vector_add", &launch, &add_arguments(&a, &a, &out, count)) }),
        Err(Error::OtherGpu)
    ));

    // After all those aborted captures, the same stream still captures and replays cleanly.
    let graph = stream
        .capture(|cap| {
            cap.write(&a, &host_in)?;
            // SAFETY: `a` and `out` hold `count` elements.
            unsafe { cap.launch(&module, "vector_add", &launch, &add_arguments(&a, &a, &out, count))? };
            cap.read(&out, &mut host_out)
        })
        .unwrap();

    // Replaying on another `Gpu` instance is refused.
    assert!(matches!(unsafe { other_stream.replay(&graph) }, Err(Error::OtherGpu)));

    host_in.copy_from_slice(&numbers(count, 4.0));
    stream
        .scope(|scope| {
            // SAFETY: captured resources stay live until `scope` synchronizes.
            unsafe { scope.replay(&graph) }
        })
        .unwrap();
    assert_eq!(&host_out[..], &numbers(count, 8.0)[..]);

    // A normal stream preserves implicit ordering with default-stream copies (`Buffer::read`) inside `scope`.
    let mut observed = vec![0.0f32; count];
    host_in.copy_from_slice(&numbers(count, 3.0));
    stream
        .scope(|scope| {
            scope.write(&a, &host_in)?;
            // SAFETY: `a` and `out` hold `count` elements.
            unsafe { scope.launch(&module, "vector_add", &launch, &add_arguments(&a, &a, &out, count))? };
            out.read(&mut observed)
        })
        .unwrap();
    assert_eq!(&observed[..], &numbers(count, 6.0)[..]);

    // A capture closure joining a worker thread that launches a kernel on its own `Gpu` does not deadlock.
    let graph2 = stream
        .capture(|cap| {
            let worker = std::thread::spawn(|| {
                let worker_gpu = Gpu::new(0).unwrap();
                let worker_mod = worker_gpu.load(ADD).unwrap();
                let x = worker_gpu.buffer_from(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
                let y = worker_gpu.buffer::<f32>(4).unwrap();
                let l = Launch::over(4, 4).unwrap();
                // SAFETY: buffers hold 4 elements.
                unsafe { worker_mod.launch("vector_add", &l, &add_arguments(&x, &x, &y, 4)).unwrap() };
                let mut r = [0.0f32; 4];
                y.read(&mut r).unwrap();
                assert_eq!(r, [2.0, 4.0, 6.0, 8.0]);
            });
            worker.join().unwrap();
            cap.write(&a, &host_in)?;
            // SAFETY: `a` and `out` hold `count` elements.
            unsafe { cap.launch(&module, "vector_add", &launch, &add_arguments(&a, &a, &out, count))? };
            cap.read(&out, &mut host_out)
        })
        .unwrap();
    host_in.copy_from_slice(&numbers(count, 5.0));
    stream.scope(|scope| unsafe { scope.replay(&graph2) }).unwrap();
    assert_eq!(&host_out[..], &numbers(count, 10.0)[..]);
}


#[test]
fn device_reports_compute_capability_and_ptx_target() {
    let Some(gpu) = first() else { return };
    let (major, minor) = gpu.compute_capability().unwrap();
    assert!(major >= 5, "unexpected compute capability {major}.{minor}");
    assert_eq!(gpu.ptx_target().unwrap(), format!("sm_{major}{minor}"));
    let _integrated = gpu.is_integrated().unwrap();
    let _managed = gpu.supports_managed_memory().unwrap();
}

#[test]
fn managed_unified_memory_runs_zero_copy_kernel() {
    let Some(gpu) = first() else { return };
    if !gpu.supports_managed_memory().unwrap() {
        return;
    }
    let module = gpu.load(ADD).unwrap();
    let count = 4096usize;
    let a = gpu.managed_from(&numbers(count, 2.0)).unwrap();
    let b = gpu.managed_from(&numbers(count, 3.5)).unwrap();
    let mut out = gpu.managed::<f32>(count + 17).unwrap();
    for v in &mut out[count..] {
        *v = -7.0;
    }
    let launch = Launch::over(count as u32, 256).unwrap();
    let args = [a.arg(), b.arg(), out.arg(), Arg::U32(count as u32)];
    // SAFETY: `a`, `b`, `out` hold >= `count` elements in unified memory.
    unsafe { module.launch("vector_add", &launch, &args).unwrap() };
    let mut expected = numbers(count, 5.5);
    expected.resize(count + 17, -7.0);
    assert_eq!(&out[..], &expected[..]);
}

#[test]
fn precompiled_cubin_loads_matches_ptx_and_rejects_corrupt_header() {
    let Some(gpu) = first() else { return };
    assert!(matches!(gpu.load_cubin(b"not-elf", ADD), Err(Error::Module(_))));
    let ptxas = ["/usr/local/cuda/bin/ptxas", "ptxas"]
        .into_iter()
        .find(|cand| std::process::Command::new(cand).arg("--version").output().is_ok());
    let Some(ptxas) = ptxas else { return };
    let target = gpu.ptx_target().unwrap();
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let ptx_path = tmp.join(format!("rattle_gpu_test_{pid}.ptx"));
    let cubin_path = tmp.join(format!("rattle_gpu_test_{pid}.cubin"));
    std::fs::write(&ptx_path, ADD).unwrap();
    let status = std::process::Command::new(ptxas)
        .args([format!("--gpu-name={target}"), String::from("-O3"), String::from("-o")])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&ptx_path);
    assert!(status.success(), "ptxas failed for {target}");
    let cubin = std::fs::read(&cubin_path).unwrap();
    let _ = std::fs::remove_file(&cubin_path);
    let module = gpu.load_cubin(&cubin, ADD).unwrap();
    let count = 1024usize;
    let a = gpu.buffer_from(&numbers(count, 1.25)).unwrap();
    let b = gpu.buffer_from(&numbers(count, 2.75)).unwrap();
    let out = gpu.buffer::<f32>(count).unwrap();
    let launch = Launch::over(count as u32, 256).unwrap();
    // SAFETY: each buffer has `count` elements.
    unsafe { module.launch("vector_add", &launch, &add_arguments(&a, &b, &out, count)).unwrap() };
    let mut got = vec![0.0f32; count];
    out.read(&mut got).unwrap();
    assert_eq!(got, numbers(count, 4.0));
}
