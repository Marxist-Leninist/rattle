; `s_load_dwordx2`: the words at 2 and 3 come into a pair of SGPRs.
u_sload:
	s_mov_b32           s2, 0
	s_mov_b32           s3, {high}
	s_load_dwordx2      s[4:5], s[2:3], 8
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
