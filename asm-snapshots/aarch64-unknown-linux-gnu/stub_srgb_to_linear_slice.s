.section .text.stub_srgb_to_linear_slice,"ax",@progbits
	.globl	stub_srgb_to_linear_slice
	.p2align	2
.type	stub_srgb_to_linear_slice,@function
stub_srgb_to_linear_slice:
	.cfi_startproc
	stp x29, x30, [sp, #-32]!
	.cfi_def_cfa_offset 32
	stp x20, x19, [sp, #16]
	mov x29, sp
	.cfi_def_cfa w29, 32
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w30, -24
	.cfi_offset w29, -32
	.cfi_remember_state
	adrp x8, :got:archmage::tokens::generated::arm::NEON_CACHE
	ldr x8, [x8, :got_lo12:archmage::tokens::generated::arm::NEON_CACHE]
	ldrb w8, [x8]
	cmp w8, #1
	b.eq .LBB31_9
	cmp w8, #2
	b.ne .LBB31_8
.LBB31_2:
	lsl x8, x1, #2
	ands x9, x8, #0x7ffffffffffffff0
	and x8, x1, #0x3
	b.eq .LBB31_5
	mov w10, #1338
	mov w11, #6038
	mov w12, #41246
	movk w10, #49380, lsl #16
	movk w11, #16983, lsl #16
	movk w12, #17089, lsl #16
	dup v1.4s, w10
	dup v2.4s, w11
	mov w10, #19964
	mov w11, #32277
	movk w10, #16800, lsl #16
	dup v3.4s, w12
	movk w11, #17060, lsl #16
	dup v4.4s, w10
	mov w10, #5734
	dup v5.4s, w11
	mov w11, #9853
	mov w12, #6038
	movk w10, #17033, lsl #16
	movk w11, #16718, lsl #16
	movk w12, #16207, lsl #16
	dup v6.4s, w10
	dup v7.4s, w11
	dup v16.4s, w12
	mov w10, #2423
	mov w11, #33681
	mov w12, #61974
	fmov v0.4s, #1.00000000
	movk w10, #15497, lsl #16
	movk w11, #15774, lsl #16
	movk w12, #15648, lsl #16
	dup v17.4s, w10
	dup v18.4s, w11
	dup v19.4s, w12
	mov x10, x0
.LBB31_4:
	ldr q20, [x10]
	mov v24.16b, v2.16b
	mov v25.16b, v7.16b
	subs x9, x9, #16
	fminnm v21.4s, v20.4s, v0.4s
	fcmgt v22.4s, v20.4s, #0.0
	fcmge v20.4s, v20.4s, v0.4s
	and v21.16b, v22.16b, v21.16b
	mov v22.16b, v6.16b
	fadd v23.4s, v21.4s, v1.4s
	fmla v22.4s, v5.4s, v21.4s
	fmla v24.4s, v21.4s, v23.4s
	fmla v25.4s, v21.4s, v22.4s
	mov v22.16b, v3.16b
	mov v23.16b, v16.16b
	fmla v22.4s, v21.4s, v24.4s
	fmla v23.4s, v21.4s, v25.4s
	mov v24.16b, v4.16b
	mov v25.16b, v17.16b
	fmla v24.4s, v21.4s, v22.4s
	fmla v25.4s, v21.4s, v23.4s
	fmul v23.4s, v21.4s, v18.4s
	fcmge v21.4s, v19.4s, v21.4s
	fdiv v22.4s, v25.4s, v24.4s
	bsl v21.16b, v23.16b, v22.16b
	bsl v20.16b, v0.16b, v21.16b
	str q20, [x10], #16
	b.ne .LBB31_4
.LBB31_5:
	cbnz x8, .LBB31_7
	.cfi_def_cfa wsp, 32
	ldp x20, x19, [sp, #16]
	ldp x29, x30, [sp], #32
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	ret
.LBB31_7:
	.cfi_restore_state
	.cfi_remember_state
	and x9, x1, #0x1ffffffffffffffc
	adrp x2, linear_srgb::kernels::float::srgb_to_linear_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, 7>
	add x2, x2, :lo12:linear_srgb::kernels::float::srgb_to_linear_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, 7>
	add x0, x0, x9, lsl #2
	mov x1, x8
	.cfi_def_cfa wsp, 32
	ldp x20, x19, [sp, #16]
	ldp x29, x30, [sp], #32
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	b linear_srgb::kernels::finish_tail_cold::<archmage::tokens::generated::arm::NeonToken, 4>
.LBB31_8:
	.cfi_restore_state
	mov x20, x1
	mov x19, x0
	bl archmage::tokens::generated::arm::neon_detect
	mov x1, x20
	mov w8, w0
	mov x0, x19
	cbnz w8, .LBB31_2
.LBB31_9:
	.cfi_def_cfa wsp, 32
	ldp x20, x19, [sp, #16]
	ldp x29, x30, [sp], #32
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w30
	.cfi_restore w29
	b linear_srgb::simd::run_mut_scalar::<linear_srgb::simd::srgb_to_linear_slice::Op>
