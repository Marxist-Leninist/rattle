extern "C" {
    fn rattle_oq_ct_select_u64(cond_bit: u64, a: u64, b: u64) -> u64;
    fn rattle_oq_interop_slice_valid(ptr: u64, offset: u64, len: u64, cap: u64, align: u64) -> u64;
}

/// Safe Rust wrapper backed by formally proved Rattle #[total] kernels.
pub fn ct_select(cond: bool, a: u64, b: u64) -> u64 {
    unsafe { rattle_oq_ct_select_u64(if cond { 1 } else { 0 }, a, b) }
}

pub fn slice_range_valid(buf: &[u8], offset: usize, len: usize) -> bool {
    let p = (buf.as_ptr() as u64) % 1_000_000_000_000;
    unsafe { rattle_oq_interop_slice_valid(p.max(1), offset as u64, len as u64, buf.len() as u64, 1) == 1 }
}
