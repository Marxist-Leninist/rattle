; `s_mov_b64` from a pair to a pair, to `vcc`, from `vcc`, and from `exec`.
u_smov64:
	s_mov_b32           s0, 2309737967
	s_mov_b32           s1, 19088743
	s_mov_b64           s[2:3], s[0:1]
	s_mov_b64           vcc, s[2:3]
	s_mov_b64           s[4:5], vcc
	s_mov_b64           s[6:7], exec
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s0
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s1
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s6
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s7
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
