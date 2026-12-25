; `lds-sum` for the waves 0 and 1, with one lane at work. Each brings the word at `src + w` of device memory to the
; word at `64 * w` of the share, and both come to the barrier. Then wave 0 alone goes on: EXEC is cut to its lane 0,
; which adds the words at 0 and 64 of the share into the one at 63, and writes the sum to `out`.
;
; A wave has no register with its own number. Its lane 0 has the work-item id `64 * w` in `v0`; `v0 >> 6` is `w` in
; each lane, and `v_readfirstlane_b32` brings the first lane's to a scalar register, where a compare can branch on it.
lds_sum:
	v_and_b32_e32       v1, v0, 63
	v_lshrrev_b32_e32   v2, 6, v0
	v_readfirstlane_b32 s2, v2
	v_lshlrev_b32_e32   v0, 2, v0
	v_add_u32_e32       v2, v1, {src}
	v_lshlrev_b32_e32   v2, 2, v2
	v_mov_b32_e32       v1, 0
	global_load_dword   v4, v[2:3], off
	ds_write_b32        v0, v4
	s_barrier
	s_cmp_eq_u32        s2, 0
	s_cbranch_scc1      .Lsum
	s_branch            .Lend
.Lsum:
	s_mov_b32           s2, 1
	s_mov_b32           s3, 0
	s_and_saveexec_b64  s[4:5], s[2:3]
	v_mov_b32_e32       v5, 252
	v_mov_b32_e32       v6, 0
	v_mov_b32_e32       v8, 0
	v_mov_b32_e32       v9, 0
	ds_read_b32         v10, v8
	ds_read_b32         v7, v5
	v_add_u32_e32       v7, v7, v10
	ds_write_b32        v5, v7
	v_add_u32_e32       v8, v8, 256
	ds_read_b32         v10, v8
	ds_read_b32         v7, v5
	v_add_u32_e32       v7, v7, v10
	ds_write_b32        v5, v7
	ds_read_b32         v10, v5
	v_mov_b32_e32       v11, {4 * out}
	v_mov_b32_e32       v12, 0
	global_store_dword  v[11:12], v10, off
	.fence system
.Lend:
	s_endpgm
