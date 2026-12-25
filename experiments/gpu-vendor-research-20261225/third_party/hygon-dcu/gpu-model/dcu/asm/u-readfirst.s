; `v_readfirstlane_b32` from the lowest lane at work: lane 16 where the lanes at work are 16 to 47, lane 0 where none
; is, and lane 0 of all 48.
u_readfirst:
	s_mov_b32           s4, -1
	s_mov_b32           s5, -1
	s_and_saveexec_b64  s[2:3], s[4:5]
	s_mov_b32           s12, 1
	s_mov_b32           s13, 0
	v_add_u32_e32       v5, 1000, v0
	s_mov_b32           s4, 4294901760
	s_mov_b32           s5, 65535
	s_and_saveexec_b64  s[8:9], s[4:5]
	v_readfirstlane_b32 s0, v5
	s_mov_b64           exec, s[12:13]
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s0
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[8:9]
	s_mov_b32           s6, 0
	s_mov_b32           s7, 0
	s_and_saveexec_b64  s[14:15], s[6:7]
	v_readfirstlane_b32 s1, v5
	s_mov_b64           exec, s[12:13]
	v_mov_b32_e32       v1, s1
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[2:3]
	v_readfirstlane_b32 s8, v5
	s_mov_b64           exec, s[12:13]
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
