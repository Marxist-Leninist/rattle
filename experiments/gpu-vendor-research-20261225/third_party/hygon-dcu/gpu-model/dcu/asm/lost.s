; A load whose address names no word: the byte 1, where none lies. The wave can go no further: `Theory.Lost` shows
; that its run is stuck from that load on, at every fuel.
lost:
	v_mov_b32_e32       v1, 1
	global_load_dword   v2, v[1:2], off
	s_endpgm
