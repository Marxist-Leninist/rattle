; `own`, for the lanes 0 and 1 of the one wave: `v1 v2` make the place of the word 0. Each lane writes its number
; there, each reads it into `v3`, and `v4` makes the place of the word `1 + lane`, where each writes what it read.
; In the wave 0 the work-item id is the lane.
own:
	v_mov_b32_e32       v1, 0
	v_mov_b32_e32       v2, 0
	global_store_dword  v[1:2], v0, off
	global_load_dword   v3, v[1:2], off
	v_lshlrev_b32_e32   v4, 2, v0
	v_add_u32_e32       v4, v4, 4
	global_store_dword  v[4:5], v3, off
	.fence system
	s_endpgm
