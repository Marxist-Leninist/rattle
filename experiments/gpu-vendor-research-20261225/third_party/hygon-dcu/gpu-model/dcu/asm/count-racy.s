; The same without the barrier: wave 0 may read the word before wave 1 has added to it, or after. A race.
count_racy:
	v_readfirstlane_b32 s7, v0
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 1
	ds_add_rtn_u32      v3, v0, v2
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
