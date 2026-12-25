; The store-buffering test for lane 0 of each wave, which writes 1 to the word at `w`, reads the word at `1 - w`,
; and writes what it read to the word at `2 + w`. The lane 0 of the wave `w` has `64 * w` in `v0` at the entry, and
; `v0 >> 4` is `4 * w`: the place of the wave's own word, in bytes. The other wave's place is `4 - 4 * w`.
sb:
	v_lshrrev_b32_e32   v0, 4, v0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 1
	global_store_dword  v[0:1], v2, off
	v_mov_b32_e32       v3, 4
	v_sub_u32_e32       v3, v3, v0
	global_load_dword   v3, v[3:4], off
	v_add_u32_e32       v4, v0, 8
	global_store_dword  v[4:5], v3, off
	.fence system
	s_endpgm
