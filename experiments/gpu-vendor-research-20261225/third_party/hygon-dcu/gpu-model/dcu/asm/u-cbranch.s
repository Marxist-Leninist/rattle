; `s_cbranch` on the six conditions and `s_branch`: each word says 1 where the branch was taken and 2 where it was
; not; the last, 4, says `s_branch` skipped the 3.
u_cbranch:
	s_cmp_lt_u32        s0, s0
	s_mov_b32           s8, 2
	s_cbranch_scc0      .Lt1
	s_branch            .Ln2
.Lt1:
	s_mov_b32           s8, 1
.Ln2:
	v_mov_b32_e32       v3, 0
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * out}
	global_store_dword  v[2:3], v1, off
	s_cmp_eq_u32        s0, s0
	s_mov_b32           s8, 2
	s_cbranch_scc0      .Lt3
	s_branch            .Ln4
.Lt3:
	s_mov_b32           s8, 1
.Ln4:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 1)}
	global_store_dword  v[2:3], v1, off
	s_cmp_eq_u32        s0, s0
	s_mov_b32           s8, 2
	s_cbranch_scc1      .Lt5
	s_branch            .Ln6
.Lt5:
	s_mov_b32           s8, 1
.Ln6:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 2)}
	global_store_dword  v[2:3], v1, off
	s_cmp_lt_u32        s0, s0
	s_mov_b32           s8, 2
	s_cbranch_scc1      .Lt7
	s_branch            .Ln8
.Lt7:
	s_mov_b32           s8, 1
.Ln8:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 3)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s4, 0
	s_mov_b32           s5, 0
	s_mov_b64           vcc, s[4:5]
	s_mov_b32           s8, 2
	s_cbranch_vccz      .Lt9
	s_branch            .Ln10
.Lt9:
	s_mov_b32           s8, 1
.Ln10:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 4)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s4, 1
	s_mov_b32           s5, 0
	s_mov_b64           vcc, s[4:5]
	s_mov_b32           s8, 2
	s_cbranch_vccz      .Lt11
	s_branch            .Ln12
.Lt11:
	s_mov_b32           s8, 1
.Ln12:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 5)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s4, 1
	s_mov_b32           s5, 0
	s_mov_b64           vcc, s[4:5]
	s_mov_b32           s8, 2
	s_cbranch_vccnz     .Lt13
	s_branch            .Ln14
.Lt13:
	s_mov_b32           s8, 1
.Ln14:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 6)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s4, 0
	s_mov_b32           s5, 0
	s_mov_b64           vcc, s[4:5]
	s_mov_b32           s8, 2
	s_cbranch_vccnz     .Lt15
	s_branch            .Ln16
.Lt15:
	s_mov_b32           s8, 1
.Ln16:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 7)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s8, 2
	s_cbranch_execz     .Lt17
	s_branch            .Ln18
.Lt17:
	s_mov_b32           s8, 1
.Ln18:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 8)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s6, 0
	s_mov_b32           s7, 0
	s_and_saveexec_b64  s[12:13], s[6:7]
	s_mov_b32           s8, 2
	s_cbranch_execz     .Lt19
	s_branch            .Ln20
.Lt19:
	s_mov_b32           s8, 1
.Ln20:
	s_mov_b64           exec, s[12:13]
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 9)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s8, 2
	s_cbranch_execnz    .Lt21
	s_branch            .Ln22
.Lt21:
	s_mov_b32           s8, 1
.Ln22:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 10)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s6, 0
	s_mov_b32           s7, 0
	s_and_saveexec_b64  s[12:13], s[6:7]
	s_mov_b32           s8, 2
	s_cbranch_execnz    .Lt23
	s_branch            .Ln24
.Lt23:
	s_mov_b32           s8, 1
.Ln24:
	s_mov_b64           exec, s[12:13]
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 11)}
	global_store_dword  v[2:3], v1, off
	s_mov_b32           s8, 4
	s_branch            .Lb25
	s_mov_b32           s8, 3
.Lb25:
	v_mov_b32_e32       v1, s8
	v_mov_b32_e32       v2, {4 * (out + 12)}
	global_store_dword  v[2:3], v1, off
	s_endpgm            
