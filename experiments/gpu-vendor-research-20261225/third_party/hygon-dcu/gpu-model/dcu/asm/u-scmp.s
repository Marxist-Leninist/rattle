; `s_cmp`: the twelve comparisons, on words that differ as signed and as unsigned; each word of the report is `scc`
; after one.
u_scmp:
	s_mov_b32           s0, 2147483648
	s_mov_b32           s1, 1
	s_mov_b32           s2, 2147483648
	s_mov_b32           s3, -1
	s_cmp_eq_u32        s0, s2
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc1
	s_mov_b32           s9, 1
.Lc1:
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	s_cmp_eq_u32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc2
	s_mov_b32           s9, 1
.Lc2:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lg_u32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc3
	s_mov_b32           s9, 1
.Lc3:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lg_u32        s0, s2
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc4
	s_mov_b32           s9, 1
.Lc4:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lt_u32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc5
	s_mov_b32           s9, 1
.Lc5:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lt_u32        s1, s0
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc6
	s_mov_b32           s9, 1
.Lc6:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	s_cmp_le_u32        s0, s2
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc7
	s_mov_b32           s9, 1
.Lc7:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	s_cmp_le_u32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc8
	s_mov_b32           s9, 1
.Lc8:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	s_cmp_gt_u32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc9
	s_mov_b32           s9, 1
.Lc9:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 8)}
	global_store_dword  v[2:3], v1, off
	s_cmp_gt_u32        s1, s0
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc10
	s_mov_b32           s9, 1
.Lc10:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 9)}
	global_store_dword  v[2:3], v1, off
	s_cmp_ge_u32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc11
	s_mov_b32           s9, 1
.Lc11:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 10)}
	global_store_dword  v[2:3], v1, off
	s_cmp_ge_u32        s1, s0
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc12
	s_mov_b32           s9, 1
.Lc12:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 11)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lt_i32        s0, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc13
	s_mov_b32           s9, 1
.Lc13:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 12)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lt_i32        s1, s3
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc14
	s_mov_b32           s9, 1
.Lc14:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 13)}
	global_store_dword  v[2:3], v1, off
	s_cmp_gt_i32        s3, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc15
	s_mov_b32           s9, 1
.Lc15:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 14)}
	global_store_dword  v[2:3], v1, off
	s_cmp_gt_i32        s1, s3
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc16
	s_mov_b32           s9, 1
.Lc16:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 15)}
	global_store_dword  v[2:3], v1, off
	s_cmp_le_i32        s3, s1
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc17
	s_mov_b32           s9, 1
.Lc17:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 16)}
	global_store_dword  v[2:3], v1, off
	s_cmp_ge_i32        s0, s2
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc18
	s_mov_b32           s9, 1
.Lc18:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 17)}
	global_store_dword  v[2:3], v1, off
	s_cmp_eq_i32        s3, s3
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc19
	s_mov_b32           s9, 1
.Lc19:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 18)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lg_i32        s0, s3
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc20
	s_mov_b32           s9, 1
.Lc20:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 19)}
	global_store_dword  v[2:3], v1, off
	s_cmp_le_i32        s0, s3
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc21
	s_mov_b32           s9, 1
.Lc21:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 20)}
	global_store_dword  v[2:3], v1, off
	s_cmp_ge_i32        s1, s3
	s_mov_b32           s9, 0
	s_cbranch_scc0      .Lc22
	s_mov_b32           s9, 1
.Lc22:
	v_mov_b32_e32       v1, s9
	v_mov_b32_e32       v2, {4 * (out + 21)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
