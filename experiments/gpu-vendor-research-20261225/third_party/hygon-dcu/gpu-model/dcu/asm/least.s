; `least`: the atomic, the barrier, and then the wave whose number is less than 1 alone goes on, and writes the word
; to `out`. The other jumps past everything to the end of the kernel. `s7` takes the work-item id of the first lane
; at work, `64 * w`, and `s_lshr_b32` makes the wave's number of it.
least:
	v_readfirstlane_b32 s7, v0
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 1
	ds_add_rtn_u32      v3, v0, v2
	s_barrier
	s_lshr_b32          s7, s7, 6
	s_cmp_lt_u32        s7, 1
	s_cbranch_scc1      .Lreport
	s_branch            .Lend
.Lreport:
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	ds_read_b32         v4, v0
	v_mov_b32_e32       v5, {4 * out}
	v_mov_b32_e32       v6, 0
	global_store_dword  v[5:6], v4, off
	.fence system
.Lend:
	s_endpgm
