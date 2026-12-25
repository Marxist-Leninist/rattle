; `vadd`, for the lanes at work of each wave. `a`, `b` and `c` are the words of device memory at which the arrays
; start, and {...} names each. The lane whose work-item id `v0` is `i` adds the word at `a + i` to the one at `b + i`,
; and puts the sum at `c + i`: the place of a word is its index times four, in bytes. As a launch makes the wave `w`
; of a one-dimensional work-group, the lane `l` has `64 * w + l` in `v0` (`State.entry`).
vadd:
	v_add_u32_e32       v1, v0, {a}
	v_lshlrev_b32_e32   v1, 2, v1
	v_mov_b32_e32       v2, 0
	global_load_dword   v3, v[1:2], off
	v_add_u32_e32       v4, v1, {4 * (b - a)}
	global_load_dword   v5, v[4:5], off
	v_add_u32_e32       v5, v3, v5
	v_add_u32_e32       v6, v1, {4 * (c - a)}
	global_store_dword  v[6:7], v5, off
	.fence system
	s_endpgm
