; `v_cmp` and `v_cmpx` with `vcc` set to all ones before each: the lanes not at work lose their bits; `v_cmpx` cuts
; the lanes at work to those that hold.
u_vcmp:
	s_mov_b32           s0, -1
	s_mov_b32           s1, -1
	s_and_saveexec_b64  s[4:5], s[0:1]
	s_mov_b32           s8, 1
	s_mov_b32           s9, 0
	v_mov_b32_e32       v9, -1
	s_mov_b64           vcc, s[0:1]
	v_cmp_gt_u32_e32    vcc, 4, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_mov_b64           vcc, s[0:1]
	v_cmp_eq_u32_e32    vcc, 5, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_mov_b64           vcc, s[0:1]
	v_cmp_gt_i32_e32    vcc, v9, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 8)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 9)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 10)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 11)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_mov_b64           vcc, s[0:1]
	v_cmp_lt_i32_e32    vcc, v9, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 12)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 13)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 14)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 15)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_mov_b64           vcc, s[0:1]
	v_cmp_le_u32_e32    vcc, 6, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 16)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 17)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 18)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 19)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_mov_b64           vcc, s[0:1]
	v_cmpx_gt_u32_e32   vcc, 4, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 20)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 21)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 22)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 23)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_mov_b64           vcc, s[0:1]
	v_cmpx_eq_u32_e32   vcc, 5, v0
	s_mov_b64           s[2:3], vcc
	s_mov_b64           s[12:13], exec
	s_mov_b64           exec, s[8:9]
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 24)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 25)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s12
	v_mov_b32_e32       v2, {4 * (out + 26)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s13
	v_mov_b32_e32       v2, {4 * (out + 27)}
	global_store_dword  v[2:3], v1, off
	s_mov_b64           exec, s[4:5]
	s_endpgm            
