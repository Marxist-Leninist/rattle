; `plain`: 1 to the word at 0 of device memory, and the end of the kernel. No fence shows what was written.
plain:
	v_mov_b32_e32       v1, 1
	v_mov_b32_e32       v2, 0
	v_mov_b32_e32       v3, 0
	global_store_dword  v[2:3], v1, off
	s_endpgm
