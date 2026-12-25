; `s_nop`: nothing comes of it, before and after a word is set.
u_nop:
	s_nop               0
	s_mov_b32           s0, 7
	s_nop               1
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s0
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
