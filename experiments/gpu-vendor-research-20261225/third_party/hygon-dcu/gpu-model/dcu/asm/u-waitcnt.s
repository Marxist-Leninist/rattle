; `s_waitcnt` after a load: the word at 2 comes as it was, and one more.
u_waitcnt:
	v_mov_b32_e32       v1, 8
	v_mov_b32_e32       v2, 0
	global_load_dword   v3, v[1:2], off
	s_waitcnt           vmcnt(0) lgkmcnt(0)
	v_add_u32_e32       v4, v3, 1
	v_mov_b32_e32       v5, {4 * out}
	v_mov_b32_e32       v6, 0
	global_store_dword  v[5:6], v4, off
	s_endpgm            
