; `s_alu`: the seven bit-wise operations of the scalar unit, each with `scc`, which says whether the result is not 0.
; The shift counts are cut to five bits: 33 shifts by one, and 32 by nothing.
u_salu:
	s_mov_b32           s0, 2147483649
	s_mov_b32           s1, 33
	s_and_b32           s2, s0, s1
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc1
	s_mov_b32           s9, 1
.Lc1:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	s_or_b32            s3, s0, s1
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc2
	s_mov_b32           s9, 1
.Lc2:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	s_xor_b32           s4, s0, s1
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc3
	s_mov_b32           s9, 1
.Lc3:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	s_andn2_b32         s5, s0, s1
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc4
	s_mov_b32           s9, 1
.Lc4:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	s_andn2_b32         s6, s1, s1
	v_mov_b32_e32       v1, s6
	v_mov_b32_e32       v2, {4 * (out + 8)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc5
	s_mov_b32           s9, 1
.Lc5:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 9)}
	global_store_dword  v[2:3], v1, off
	s_lshl_b32          s2, s1, s1
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 10)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc6
	s_mov_b32           s9, 1
.Lc6:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 11)}
	global_store_dword  v[2:3], v1, off
	s_lshr_b32          s3, s0, s1
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 12)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc7
	s_mov_b32           s9, 1
.Lc7:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 13)}
	global_store_dword  v[2:3], v1, off
	s_ashr_i32          s4, s0, s1
	v_mov_b32_e32       v1, s4
	v_mov_b32_e32       v2, {4 * (out + 14)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc8
	s_mov_b32           s9, 1
.Lc8:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 15)}
	global_store_dword  v[2:3], v1, off
	s_lshr_b32          s5, s0, 32
	v_mov_b32_e32       v1, s5
	v_mov_b32_e32       v2, {4 * (out + 16)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc9
	s_mov_b32           s9, 1
.Lc9:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 17)}
	global_store_dword  v[2:3], v1, off
	s_and_b32           s6, s1, 2
	v_mov_b32_e32       v1, s6
	v_mov_b32_e32       v2, {4 * (out + 18)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc10
	s_mov_b32           s9, 1
.Lc10:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 19)}
	global_store_dword  v[2:3], v1, off
	s_ashr_i32          s7, s1, 31
	v_mov_b32_e32       v1, s7
	v_mov_b32_e32       v2, {4 * (out + 20)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc11
	s_mov_b32           s9, 1
.Lc11:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 21)}
	global_store_dword  v[2:3], v1, off
	s_ashr_i32          s8, s0, 31
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 22)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc12
	s_mov_b32           s9, 1
.Lc12:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 23)}
	global_store_dword  v[2:3], v1, off
	s_lshl_b32          s2, s0, 1
	v_mov_b32_e32       v1, s2
	v_mov_b32_e32       v2, {4 * (out + 24)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc13
	s_mov_b32           s9, 1
.Lc13:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 25)}
	global_store_dword  v[2:3], v1, off
	s_xor_b32           s3, s1, s1
	v_mov_b32_e32       v1, s3
	v_mov_b32_e32       v2, {4 * (out + 26)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc14
	s_mov_b32           s9, 1
.Lc14:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 27)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
