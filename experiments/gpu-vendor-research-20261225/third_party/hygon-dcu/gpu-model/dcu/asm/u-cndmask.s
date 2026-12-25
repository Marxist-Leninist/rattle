; `v_cndmask_b32` on the lanes 0 to 7, `vcc` the four lowest: the second word where `vcc` is set and the first where
; it is not; from registers and from numbers.
u_cndmask:
	v_mov_b32_e32       v1, 0x11111111
	v_mov_b32_e32       v2, 0x22222222
	v_cmp_gt_u32_e32    vcc, 4, v0
	v_lshlrev_b32_e32   v28, 2, v0
	v_add_u32_e32       v28, {4 * out}, v28
	v_mov_b32_e32       v29, 0
	v_cndmask_b32_e64   v3, v1, v2, vcc
	v_cndmask_b32_e64   v4, 0, 1, vcc
	v_cndmask_b32_e64   v5, v2, v1, vcc
	v_cndmask_b32_e64   v6, -1, 0, vcc
	global_store_dword  v[28:29], v3, off
	global_store_dword  v[28:29], v4, off offset:32
	global_store_dword  v[28:29], v5, off offset:64
	global_store_dword  v[28:29], v6, off offset:96
	s_endpgm            
