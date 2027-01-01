.section .text.stub_linear_to_gamma_slice,"ax",@progbits
	.globl	stub_linear_to_gamma_slice
	.p2align	2
.type	stub_linear_to_gamma_slice,@function
stub_linear_to_gamma_slice:
	.cfi_startproc
	stp d15, d14, [sp, #-96]!
	.cfi_def_cfa_offset 96
	stp d13, d12, [sp, #16]
	stp d11, d10, [sp, #32]
	stp d9, d8, [sp, #48]
	stp x29, x30, [sp, #64]
	stp x20, x19, [sp, #80]
	add x29, sp, #64
	.cfi_def_cfa w29, 32
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w30, -24
	.cfi_offset w29, -32
	.cfi_offset b8, -40
	.cfi_offset b9, -48
	.cfi_offset b10, -56
	.cfi_offset b11, -64
	.cfi_offset b12, -72
	.cfi_offset b13, -80
	.cfi_offset b14, -88
	.cfi_offset b15, -96
	.cfi_remember_state
	fmov s1, #1.00000000
	adrp x8, :got:archmage::tokens::generated::arm::NEON_CACHE
	ldr x8, [x8, :got_lo12:archmage::tokens::generated::arm::NEON_CACHE]
	fdiv s0, s1, s0
	ldrb w8, [x8]
	cmp w8, #1
	b.eq .LBB24_15
	cmp w8, #2
	b.ne .LBB24_14
.LBB24_2:
	fcmp s0, #0.0
	fmov s1, #4.00000000
	fccmp s0, s1, #2, ge
	b.hi .LBB24_16
	fcmp s0, #0.0
	and x8, x1, #0x1ffffffffffffffc
	lsl x9, x1, #2
	add x8, x0, x8, lsl #2
	and x1, x1, #0x3
	and x9, x9, #0x7ffffffffffffff0
	b.ne .LBB24_9
	cbz x9, .LBB24_7
	fmov v0.4s, #1.00000000
.LBB24_6:
	ldr q1, [x0]
	subs x9, x9, #16
	fcmgt v2.4s, v1.4s, #0.0
	fcmeq v3.4s, v1.4s, v1.4s
	bic v1.16b, v1.16b, v3.16b
	and v2.16b, v2.16b, v0.16b
	orr v1.16b, v2.16b, v1.16b
	str q1, [x0], #16
	b.ne .LBB24_6
.LBB24_7:
	cbz x1, .LBB24_13
	adrp x2, linear_srgb::tf::math::gamma_tail_zero::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4>
	add x2, x2, :lo12:linear_srgb::tf::math::gamma_tail_zero::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4>
	mov x0, x8
	.cfi_def_cfa wsp, 96
	ldp x20, x19, [sp, #80]
	ldp x29, x30, [sp, #64]
	ldp d9, d8, [sp, #48]
	ldp d11, d10, [sp, #32]
	ldp d13, d12, [sp, #16]
	ldp d15, d14, [sp], #96
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	b linear_srgb::kernels::finish_tail_cold::<archmage::tokens::generated::arm::NeonToken, 4>
.LBB24_9:
	.cfi_restore_state
	.cfi_remember_state
	cbz x9, .LBB24_12
	mov w10, #64269
	fmov s3, #4.00000000
	mov w11, #8388607
	movk w10, #74, lsl #16
	fmov s21, w11
	movi d30, #0000000000000000
	dup v1.4s, w10
	mov w10, #64269
	mvni v27.4s, #127, msl #16
	movk w10, #16330, lsl #16
	fcmp s0, s3
	movi v6.4s, #128, lsl #16
	dup v2.4s, w10
	mov w10, #1267
	movi v16.4s, #127, msl #16
	movk w10, #16181, lsl #16
	fmov v17.4s, #-1.00000000
	movi v18.4s, #67, lsl #24
	dup v4.4s, w10
	mov w10, #27455
	fcsel s29, s3, s0, gt
	movk w10, #16094, lsl #16
	fmov v3.4s, #1.00000000
	fneg v27.4s, v27.4s
	dup v5.4s, w10
	mov w10, #46233
	movk w10, #16147, lsl #16
	dup v7.4s, w10
	fmov w10, s29
	sub w10, w10, #1
	fmov s20, w10
	cmp w10, w11
	mov w10, #14483
	mov w11, #43579
	movk w10, #16246, lsl #16
	fcsel s29, s30, s29, lo
	movk w11, #16440, lsl #16
	dup v19.4s, w10
	mov w10, #-1023672320
	cmhi v24.4s, v21.4s, v20.4s
	dup v20.4s, w11
	mov w11, #1123942400
	dup v21.4s, w10
	mov w10, #63802
	dup v22.4s, w11
	mov w11, #50297
	movk w10, #14625, lsl #16
	movk w11, #15022, lsl #16
	dup v23.4s, w10
	and v28.16b, v24.16b, v3.16b
	mov w10, #38156
	dup v24.4s, w11
	mov w11, #22716
	movk w10, #15389, lsl #16
	movk w11, #15715, lsl #16
	dup v25.4s, w10
	mov w10, #65005
	dup v26.4s, w11
	mov w11, #29208
	movk w10, #15989, lsl #16
	dup v28.4s, v28.s[0]
	movk w11, #16177, lsl #16
	dup v30.4s, w10
	dup v31.4s, w11
.LBB24_11:
	ldr q8, [x0]
	mov v13.16b, v7.16b
	mov v15.16b, v19.16b
	mvni v14.4s, #126
	subs x9, x9, #16
	fcmge v9.4s, v8.4s, v6.4s
	and v9.16b, v9.16b, v8.16b
	fminnm v9.4s, v9.4s, v3.4s
	cmeq v10.4s, v9.4s, #0
	add v9.4s, v9.4s, v1.4s
	bit v9.16b, v2.16b, v10.16b
	and v11.16b, v9.16b, v16.16b
	ssra v14.4s, v9.4s, #23
	mov v9.16b, v20.16b
	add v11.4s, v11.4s, v4.4s
	fadd v12.4s, v11.4s, v17.4s
	fadd v11.4s, v11.4s, v3.4s
	fdiv v11.4s, v12.4s, v11.4s
	fmul v12.4s, v11.4s, v11.4s
	fmla v13.4s, v5.4s, v12.4s
	fmla v15.4s, v12.4s, v13.4s
	mov v13.16b, v24.16b
	fmla v9.4s, v12.4s, v15.4s
	scvtf v12.4s, v14.4s
	mov v14.16b, v25.16b
	fmla v12.4s, v11.4s, v9.4s
	fmul v9.4s, v12.4s, v29.s[0]
	fmaxnm v11.4s, v9.4s, v21.4s
	fcmge v15.4s, v9.4s, v18.4s
	fcmgt v9.4s, v21.4s, v9.4s
	fminnm v11.4s, v11.4s, v18.4s
	frintn v12.4s, v11.4s
	fminnm v12.4s, v12.4s, v22.4s
	fsub v11.4s, v11.4s, v12.4s
	fcvtns v12.4s, v12.4s
	fmla v13.4s, v23.4s, v11.4s
	shl v12.4s, v12.4s, #23
	fmla v14.4s, v11.4s, v13.4s
	mov v13.16b, v26.16b
	fmla v13.4s, v11.4s, v14.4s
	mov v14.16b, v30.16b
	fmla v14.4s, v11.4s, v13.4s
	mov v13.16b, v31.16b
	fmla v13.4s, v11.4s, v14.4s
	fmov v14.4s, #1.00000000
	fmla v14.4s, v11.4s, v13.4s
	add v11.4s, v12.4s, v3.4s
	mvn v12.16b, v15.16b
	bic v9.16b, v12.16b, v9.16b
	fmul v11.4s, v14.4s, v11.4s
	and v9.16b, v9.16b, v11.16b
	and v11.16b, v15.16b, v27.16b
	orr v9.16b, v9.16b, v11.16b
	bit v9.16b, v28.16b, v10.16b
	fcmeq v10.4s, v8.4s, v8.4s
	bit v8.16b, v9.16b, v10.16b
	str q8, [x0], #16
	b.ne .LBB24_11
.LBB24_12:
	cbnz x1, .LBB24_17
.LBB24_13:
	.cfi_def_cfa wsp, 96
	ldp x20, x19, [sp, #80]
	ldp x29, x30, [sp, #64]
	ldp d9, d8, [sp, #48]
	ldp d11, d10, [sp, #32]
	ldp d13, d12, [sp, #16]
	ldp d15, d14, [sp], #96
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	ret
.LBB24_14:
	.cfi_restore_state
	.cfi_remember_state
	mov x19, x0
	fmov s8, s0
	mov x20, x1
	bl archmage::tokens::generated::arm::neon_detect
	fmov s0, s8
	mov x1, x20
	mov w8, w0
	mov x0, x19
	cbnz w8, .LBB24_2
.LBB24_15:
	.cfi_def_cfa wsp, 96
	ldp x20, x19, [sp, #80]
	ldp x29, x30, [sp, #64]
	ldp d9, d8, [sp, #48]
	ldp d11, d10, [sp, #32]
	ldp d13, d12, [sp, #16]
	ldp d15, d14, [sp], #96
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	b linear_srgb::simd::run_mut_scalar::<linear_srgb::simd::gamma_to_linear_slice::Op>
.LBB24_16:
	.cfi_restore_state
	.cfi_remember_state
	.cfi_def_cfa wsp, 96
	ldp x20, x19, [sp, #80]
	ldp x29, x30, [sp, #64]
	ldp d9, d8, [sp, #48]
	ldp d11, d10, [sp, #32]
	ldp d13, d12, [sp, #16]
	ldp d15, d14, [sp], #96
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	b linear_srgb::tf::math::gamma_outside_fit_slice
.LBB24_17:
	.cfi_restore_state
	mov x0, x8
	.cfi_def_cfa wsp, 96
	ldp x20, x19, [sp, #80]
	ldp x29, x30, [sp, #64]
	ldp d9, d8, [sp, #48]
	ldp d11, d10, [sp, #32]
	ldp d13, d12, [sp, #16]
	ldp d15, d14, [sp], #96
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	b linear_srgb::kernels::finish_tail_cold::<(archmage::tokens::generated::arm::NeonToken, f32), 4>
