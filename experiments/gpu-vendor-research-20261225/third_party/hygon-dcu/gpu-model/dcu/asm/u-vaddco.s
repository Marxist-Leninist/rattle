; `v_add_co_u32` and `v_addc_co_u32` over the 64 lanes, `v0` the lane's number: the carries go to `vcc`, and to its
; high word from lane 48; the carry in is `vcc` as it stands; a carry in makes a carry out where the sum turns over.
u_vaddco:
	s_mov_b32           s6, -1
	s_mov_b32           s7, -1
	s_and_saveexec_b64  s[4:5], s[6:7]
	v_mov_b32_e32       v1, -48
	v_add_co_u32_e32    v2, vcc, v0, v1
	s_mov_b64           s[0:1], vcc
	v_mov_b32_e32       v5, -49
	v_addc_co_u32_e32   v3, vcc, v0, v5, vcc
	s_mov_b64           s[12:13], vcc
	v_mov_b32_e32       v4, -1
	v_subrev_u32_e32    v9, v0, v4
	s_mov_b32           s8, 240
	s_mov_b32           s9, 0
	s_mov_b64           vcc, s[8:9]
	v_addc_co_u32_e32   v10, vcc, v0, v9, vcc
	s_mov_b64           s[14:15], vcc
	s_mov_b32           s2, 1
	s_mov_b32           s3, 0
	s_mov_b64           exec, s[2:3]
	v_mov_b32_e32       v22, 0
	v_mov_b32_e32       v20, s0
	v_mov_b32_e32       v21, {4 * (out + 64)}
	global_store_dword  v[21:22], v20, off
	v_mov_b32_e32       v20, s1
	v_mov_b32_e32       v21, {4 * (out + 65)}
	global_store_dword  v[21:22], v20, off
	v_mov_b32_e32       v20, s12
	v_mov_b32_e32       v21, {4 * (out + 164)}
	global_store_dword  v[21:22], v20, off
	v_mov_b32_e32       v20, s13
	v_mov_b32_e32       v21, {4 * (out + 165)}
	global_store_dword  v[21:22], v20, off
	v_mov_b32_e32       v20, s14
	v_mov_b32_e32       v21, {4 * (out + 264)}
	global_store_dword  v[21:22], v20, off
	v_mov_b32_e32       v20, s15
	v_mov_b32_e32       v21, {4 * (out + 265)}
	global_store_dword  v[21:22], v20, off
	s_mov_b64           exec, s[4:5]
	v_lshlrev_b32_e32   v28, 2, v0
	v_add_u32_e32       v28, {4 * out}, v28
	v_mov_b32_e32       v29, 0
	global_store_dword  v[28:29], v2, off
	global_store_dword  v[28:29], v3, off offset:400
	global_store_dword  v[28:29], v10, off offset:800
	s_endpgm            
