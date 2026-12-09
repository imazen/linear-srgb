.section .text.stub_srgb_to_linear_extended_slice,"ax",@progbits
	.globl	stub_srgb_to_linear_extended_slice
	.p2align	2
.type	stub_srgb_to_linear_extended_slice,@function
stub_srgb_to_linear_extended_slice:
	.cfi_startproc
	sub sp, sp, #352
	.cfi_def_cfa_offset 352
	stp x29, x30, [sp, #272]
	str x28, [sp, #288]
	stp x24, x23, [sp, #304]
	stp x22, x21, [sp, #320]
	stp x20, x19, [sp, #336]
	add x29, sp, #272
	.cfi_def_cfa w29, 80
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w21, -24
	.cfi_offset w22, -32
	.cfi_offset w23, -40
	.cfi_offset w24, -48
	.cfi_offset w28, -64
	.cfi_offset w30, -72
	.cfi_offset w29, -80
	.cfi_remember_state
	adrp x8, :got:archmage::tokens::generated::arm::NEON_CACHE
	mov x19, x1
	mov x20, x0
	ldr x8, [x8, :got_lo12:archmage::tokens::generated::arm::NEON_CACHE]
	ldrb w8, [x8]
	cmp w8, #1
	b.eq .LBB28_11
	cmp w8, #2
	b.ne .LBB28_10
.LBB28_2:
	lsl x8, x19, #2
	and x21, x19, #0x3
	ands x23, x8, #0x7ffffffffffffff0
	b.eq .LBB28_7
	mov w8, #33681
	mov w9, #21091
	movi v6.4s, #65, lsl #24
	movk w8, #15774, lsl #16
	movk w9, #18053, lsl #16
	mvni v30.4s, #128, lsl #24
	dup v7.4s, w8
	mov w8, #45243
	dup v16.4s, w9
	movk w8, #18434, lsl #16
	mov w9, #26646
	adrp x22, linear_srgb::kernels::float::srgb_to_linear_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	add x22, x22, :lo12:linear_srgb::kernels::float::srgb_to_linear_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	dup v17.4s, w8
	mov w8, #54856
	movk w8, #18518, lsl #16
	movk w9, #18037, lsl #16
	mov x24, x20
	dup v18.4s, w8
	mov w8, #22505
	dup v20.4s, w9
	movk w8, #18375, lsl #16
	mov w9, #23593
	stp q16, q7, [x29, #-64]
	dup v19.4s, w8
	mov w8, #49826
	movk w9, #49790, lsl #16
	movk w8, #17507, lsl #16
	dup v23.4s, w9
	mov w9, #61050
	dup v21.4s, w8
	mov w8, #11201
	movk w9, #18528, lsl #16
	movk w8, #16784, lsl #16
	dup v26.4s, w9
	mov w9, #61974
	dup v22.4s, w8
	mov w8, #51710
	movk w9, #15648, lsl #16
	movk w8, #17803, lsl #16
	dup v29.4s, w9
	stp q20, q19, [x29, #-128]
	dup v24.4s, w8
	mov w8, #60686
	stp q18, q17, [x29, #-96]
	movk w8, #18336, lsl #16
	stp q22, q21, [sp, #112]
	dup v25.4s, w8
	mov w8, #20961
	str q29, [sp]
	movk w8, #18451, lsl #16
	stp q24, q23, [sp, #80]
	dup v27.4s, w8
	mov w8, #46089
	movk w8, #18088, lsl #16
	stp q26, q25, [sp, #48]
	dup v28.4s, w8
	stp q28, q27, [sp, #16]
.LBB28_4:
	ldr q0, [x24]
	fabs v1.4s, v0.4s
	stur q0, [x29, #-32]
	fcmgt v2.4s, v1.4s, v6.4s
	addp d2, v2.2d
	fmov x8, d2
	cbnz x8, .LBB28_6
	mov v2.16b, v17.16b
	fadd v3.4s, v1.4s, v23.4s
	mov v4.16b, v18.16b
	mov v5.16b, v24.16b
	fmla v2.4s, v16.4s, v1.4s
	fmla v5.4s, v1.4s, v3.4s
	mov v3.16b, v25.16b
	fmla v4.4s, v1.4s, v2.4s
	mov v2.16b, v19.16b
	fmla v3.4s, v1.4s, v5.4s
	mov v5.16b, v26.16b
	fmla v2.4s, v1.4s, v4.4s
	mov v4.16b, v20.16b
	fmla v5.4s, v1.4s, v3.4s
	mov v3.16b, v27.16b
	fmla v4.4s, v1.4s, v2.4s
	mov v2.16b, v21.16b
	fmla v3.4s, v1.4s, v5.4s
	mov v5.16b, v28.16b
	fmla v2.4s, v1.4s, v4.4s
	mov v4.16b, v22.16b
	fmla v5.4s, v1.4s, v3.4s
	fmul v3.4s, v1.4s, v7.4s
	fmla v4.4s, v1.4s, v2.4s
	fcmgt v1.4s, v29.4s, v1.4s
	fdiv v2.4s, v4.4s, v5.4s
	bsl v1.16b, v3.16b, v2.16b
	bit v0.16b, v1.16b, v30.16b
	stur q0, [x29, #-16]
	ldur q0, [x29, #-16]
	add x8, x24, #16
	subs x23, x23, #16
	str q0, [x24]
	mov x24, x8
	b.ne .LBB28_4
	b .LBB28_7
.LBB28_6:
	sub x8, x29, #16
	sub x0, x29, #32
	mov x1, x22
	bl linear_srgb::kernels::slow_chunk_cold::<archmage::tokens::generated::arm::NeonToken, 4>
	movi v6.4s, #65, lsl #24
	mvni v30.4s, #128, lsl #24
	ldr q21, [sp, #128]
	ldp q29, q28, [sp]
	ldp q27, q26, [sp, #32]
	ldp q25, q24, [sp, #64]
	ldp q23, q22, [sp, #96]
	ldp q20, q19, [x29, #-128]
	ldp q18, q17, [x29, #-96]
	ldp q16, q7, [x29, #-64]
	ldur q0, [x29, #-16]
	add x8, x24, #16
	subs x23, x23, #16
	str q0, [x24]
	mov x24, x8
	b.ne .LBB28_4
.LBB28_7:
	cbnz x21, .LBB28_9
.LBB28_8:
	.cfi_def_cfa wsp, 352
	ldp x20, x19, [sp, #336]
	ldr x28, [sp, #288]
	ldp x22, x21, [sp, #320]
	ldp x24, x23, [sp, #304]
	ldp x29, x30, [sp, #272]
	add sp, sp, #352
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w21
	.cfi_restore w22
	.cfi_restore w23
	.cfi_restore w24
	.cfi_restore w28
	.cfi_restore w30
	.cfi_restore w29
	ret
.LBB28_9:
	.cfi_restore_state
	and x8, x19, #0x1ffffffffffffffc
	adrp x2, linear_srgb::kernels::float::srgb_to_linear_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	add x2, x2, :lo12:linear_srgb::kernels::float::srgb_to_linear_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	add x0, x20, x8, lsl #2
	mov x1, x21
	bl linear_srgb::kernels::finish_tail_cold::<archmage::tokens::generated::arm::NeonToken, 4>
	b .LBB28_8
.LBB28_10:
	bl archmage::tokens::generated::arm::neon_detect
	cbnz w0, .LBB28_2
.LBB28_11:
	mov x0, x20
	mov x1, x19
	.cfi_def_cfa wsp, 352
	ldp x20, x19, [sp, #336]
	ldr x28, [sp, #288]
	ldp x22, x21, [sp, #320]
	ldp x24, x23, [sp, #304]
	ldp x29, x30, [sp, #272]
	add sp, sp, #352
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w21
	.cfi_restore w22
	.cfi_restore w23
	.cfi_restore w24
	.cfi_restore w28
	.cfi_restore w30
	.cfi_restore w29
	b linear_srgb::simd::run_mut_scalar::<linear_srgb::simd::srgb_to_linear_extended_slice::Op>
