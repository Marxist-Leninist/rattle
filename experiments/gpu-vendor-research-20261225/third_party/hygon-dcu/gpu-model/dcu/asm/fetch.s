; `fetch`: the atomic leaves the word that was there in `v3`; `v4` makes the place of the word `out + w`, in bytes.
; The lane's work-item id is `64 * w` for lane 0, and `v0 >> 6` is `w`.
fetch:
	v_lshrrev_b32_e32   v4, 6, v0
	v_mov_b32_e32       v0, 0
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 1
	ds_add_rtn_u32      v3, v0, v2
	v_lshlrev_b32_e32   v4, 2, v4
	v_add_u32_e32       v4, v4, {4 * out}
	v_mov_b32_e32       v5, 0
	global_store_dword  v[4:5], v3, off
	.fence system
	s_endpgm
