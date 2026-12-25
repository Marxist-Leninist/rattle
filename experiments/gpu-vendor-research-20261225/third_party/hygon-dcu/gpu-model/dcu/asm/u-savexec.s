; `s_and_saveexec_b64` from the lanes 0 to 7: `scc`, the lanes that were at work, and the lanes at work after, for
; four masks and for two in a row.
u_savexec:
	s_mov_b32           s6, -1
	s_mov_b32           s7, -1
	s_and_saveexec_b64  s[2:3], s[6:7]
	s_mov_b32           s8, 1
	s_mov_b32           s9, 0
	s_mov_b32           s0, 15
	s_mov_b32           s1, 0
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b64           s[12:13], exec
	s_mov_b32           s14, 0
	s_cbranch_scc0      .Lc1
	s_mov_b32           s14, 1
.Lc1:
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s14
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[2:3]
	s_mov_b32           s0, 240
	s_mov_b32           s1, 0
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b64           s[12:13], exec
	s_mov_b32           s14, 0
	s_cbranch_scc0      .Lc2
	s_mov_b32           s14, 1
.Lc2:
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s14
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 8)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 9)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[2:3]
	s_mov_b32           s0, 256
	s_mov_b32           s1, 0
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b64           s[12:13], exec
	s_mov_b32           s14, 0
	s_cbranch_scc0      .Lc3
	s_mov_b32           s14, 1
.Lc3:
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s14
	v_mov_b32_e32       v2, {4 * (out + 10)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 11)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 12)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 13)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 14)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[2:3]
	s_mov_b32           s0, 255
	s_mov_b32           s1, 0
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b64           s[12:13], exec
	s_mov_b32           s14, 0
	s_cbranch_scc0      .Lc4
	s_mov_b32           s14, 1
.Lc4:
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s14
	v_mov_b32_e32       v2, {4 * (out + 15)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 16)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 17)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 18)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 19)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[2:3]
	s_mov_b32           s0, 3
	s_mov_b32           s1, 0
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b32           s0, 2
	s_mov_b32           s1, 0
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b64           s[12:13], exec
	s_mov_b32           s14, 0
	s_cbranch_scc0      .Lc5
	s_mov_b32           s14, 1
.Lc5:
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s14
	v_mov_b32_e32       v2, {4 * (out + 20)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 21)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 22)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 23)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 24)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[2:3]
	s_endpgm            
