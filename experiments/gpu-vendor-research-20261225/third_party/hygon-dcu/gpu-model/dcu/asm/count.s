; Lane 0 of each wave adds 1 to the word at 0 of the share, as an atomic that answers the word that was there, and
; both come to the barrier. Then wave 0 alone goes on, and writes the word to `out` of device memory. `s7` takes the
; work-item id of the first lane at work, `64 * w`, before `v0` is written over.
count:
	v_readfirstlane_b32 s7, v0
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 1
	ds_add_rtn_u32      v3, v0, v2
	s_barrier
	s_cmp_eq_u32        s7, 0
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
