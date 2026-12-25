; `v_andn2_b32` and `v_andn1_b32`, `a & ~b` and `~a & b`, on the lanes 0 to 7. The card does not run this one: the
; assembler of DTK 26.04 takes neither instruction on gfx928.
u_vandn:
	v_lshlrev_b32_e32   v28, 2, v0
	v_add_u32_e32       v28, {4 * out}, v28
	v_mov_b32_e32       v29, 0
	v_andn2_b32_e64     v11, 63, v0
	v_andn1_b32_e64     v12, 40, v0
	global_store_dword  v[28:29], v11, off
	global_store_dword  v[28:29], v12, off offset:32
	s_endpgm            
