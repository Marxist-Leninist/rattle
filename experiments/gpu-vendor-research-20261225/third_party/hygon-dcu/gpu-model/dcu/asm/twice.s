; `twice`: `v0 >> 6` is the wave's number `w`, which `v4` keeps and `s8` keeps for the branch. `v0` makes the wave's
; own place in the share, in bytes, `4 * w`, and the wave writes `w` there. Past the first barrier, `v2 v3` make the
; other wave's place, `4 - 4 * w`, and `v4` takes its word; `v0 v1` become the place `2 + w`, and `v4` goes there.
; Past the second barrier the wave 0 alone goes on: `v4` takes the word at 2 of the share, that `v2 v3` name, and
; `v5` the word at 3, and they go to `out` and `out + 1`. The wave 1 jumps to the end of the kernel.
twice:
	v_lshrrev_b32_e32   v0, 6, v0
	v_readfirstlane_b32 s8, v0
	v_mov_b32_e32       v4, v0
	v_mov_b32_e32       v1, 0
	v_lshlrev_b32_e32   v0, 2, v0
	ds_write_b32        v0, v4
	s_barrier
	v_mov_b32_e32       v2, 4
	v_sub_u32_e32       v2, v2, v0
	v_mov_b32_e32       v3, 0
	ds_read_b32         v4, v2
	v_add_u32_e32       v0, v0, 8
	ds_write_b32        v0, v4
	s_barrier
	s_cmp_eq_u32        s8, 0
	s_cbranch_scc1      .Lsum
	s_branch            .Lend
.Lsum:
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 8
	v_mov_b32_e32       v3, 0
	ds_read_b32         v4, v2
	v_add_u32_e32       v2, v2, 4
	ds_read_b32         v5, v2
	v_mov_b32_e32       v6, {4 * out}
	v_mov_b32_e32       v7, 0
	global_store_dword  v[6:7], v4, off
	v_add_u32_e32       v6, v6, 4
	global_store_dword  v[6:7], v5, off
	.fence system
.Lend:
	s_endpgm
