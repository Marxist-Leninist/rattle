; `s_load_dwordx2` and `global_load_dword` on the same words: what the one reads, the other reads; after
; `global_store_dword` wrote them, both read what it wrote; and the words nothing wrote come as 0. The card does not
; leave this: its scalar data cache keeps the words from before the stores.
u_spaths:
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
	v_mov_b32_e32       v1, 8
	v_mov_b32_e32       v2, 0
	global_load_dword   v7, v[1:2], off
	v_mov_b32_e32       v1, v7
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, 12
	v_mov_b32_e32       v2, 0
	global_load_dword   v8, v[1:2], off
	v_mov_b32_e32       v1, v8
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v5, 0xCAFEBABE
	v_mov_b32_e32       v1, 8
	v_mov_b32_e32       v2, 0
	global_store_dword  v[1:2], v5, off
	v_mov_b32_e32       v6, 0x0BADC0DE
	v_mov_b32_e32       v1, 12
	v_mov_b32_e32       v2, 0
	global_store_dword  v[1:2], v6, off
	s_waitcnt           vmcnt(0)
	s_load_dwordx2      s[4:5], s[2:3], 8
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	s_load_dwordx2      s[4:5], s[2:3], 40
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	v_mov_b32_e32       v1, 8
	v_mov_b32_e32       v2, 0
	global_load_dword   v7, v[1:2], off
	v_mov_b32_e32       v1, v7
	v_mov_b32_e32       v2, {4 * (out + 8)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
