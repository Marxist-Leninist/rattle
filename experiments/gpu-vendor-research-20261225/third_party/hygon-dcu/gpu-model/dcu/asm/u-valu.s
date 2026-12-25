; Fourteen instructions of `v_alu` on the lanes 0 to 7, `v0` the lane's number, eleven operations of the vector unit
; among them; the shift count 32 shifts by nothing.
u_valu:
	v_lshlrev_b32_e32   v28, 2, v0
	v_add_u32_e32       v28, {4 * out}, v28
	v_mov_b32_e32       v29, 0
	v_mov_b32_e32       v15, 0x80000000
	v_and_b32_e32       v2, 63, v0
	v_or_b32_e32        v3, 64, v0
	v_xor_b32_e32       v4, 63, v0
	v_sub_u32_e32       v5, 63, v0
	v_subrev_u32_e32    v6, 63, v0
	v_mul_lo_u32_e64    v7, 7, v0
	v_min_u32_e32       v8, 40, v0
	v_max_u32_e32       v9, 40, v0
	v_add_u32_e32       v10, -1, v0
	v_lshlrev_b32_e32   v13, 3, v0
	v_lshrrev_b32_e32   v14, 2, v0
	v_or_b32_e32        v16, v15, v0
	v_ashrrev_i32_e32   v17, 1, v16
	v_lshlrev_b32_e32   v18, 32, v0
	global_store_dword  v[28:29], v2, off
	global_store_dword  v[28:29], v3, off offset:32
	global_store_dword  v[28:29], v4, off offset:64
	global_store_dword  v[28:29], v5, off offset:96
	global_store_dword  v[28:29], v6, off offset:128
	global_store_dword  v[28:29], v7, off offset:160
	global_store_dword  v[28:29], v8, off offset:192
	global_store_dword  v[28:29], v9, off offset:224
	global_store_dword  v[28:29], v10, off offset:256
	global_store_dword  v[28:29], v13, off offset:288
	global_store_dword  v[28:29], v14, off offset:320
	global_store_dword  v[28:29], v17, off offset:352
	global_store_dword  v[28:29], v18, off offset:384
	s_endpgm            
