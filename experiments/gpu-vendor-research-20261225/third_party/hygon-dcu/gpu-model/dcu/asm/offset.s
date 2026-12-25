; `offset`: the atomic is at the place `v0` names, 0, past the offset of the instruction, 4 bytes: the word at 1 of
; the share. Past the barrier the wave 0 alone goes on, and `v4` and `v5` take the words at 0 and at 1 to `out` and
; `out + 1`. The wave 1 jumps to the end of the kernel.
offset:
	v_readfirstlane_b32 s8, v0
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 1
	ds_add_rtn_u32      v3, v0, v2, offset:4
	s_barrier
	s_cmp_eq_u32        s8, 0
	s_cbranch_scc1      .Lreport
	s_branch            .Lend
.Lreport:
	ds_read_b32         v4, v0
	v_add_u32_e32       v0, v0, 4
	ds_read_b32         v5, v0
	v_mov_b32_e32       v6, {4 * out}
	v_mov_b32_e32       v7, 0
	global_store_dword  v[6:7], v4, off
	v_add_u32_e32       v6, v6, 4
	global_store_dword  v[6:7], v5, off
	.fence system
.Lend:
	s_endpgm
