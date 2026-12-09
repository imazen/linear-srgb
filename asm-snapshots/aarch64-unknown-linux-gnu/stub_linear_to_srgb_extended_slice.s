.section .text.stub_linear_to_srgb_extended_slice,"ax",@progbits
	.globl	stub_linear_to_srgb_extended_slice
	.p2align	2
.type	stub_linear_to_srgb_extended_slice,@function
stub_linear_to_srgb_extended_slice:
	.cfi_startproc
	sub sp, sp, #368
	.cfi_def_cfa_offset 368
	stp x29, x30, [sp, #288]
	str x28, [sp, #304]
	stp x24, x23, [sp, #320]
	stp x22, x21, [sp, #336]
	stp x20, x19, [sp, #352]
	add x29, sp, #288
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
	b.eq .LBB25_11
	cmp w8, #2
	b.ne .LBB25_10
.LBB25_2:
	lsl x8, x19, #2
	and x21, x19, #0x3
	ands x23, x8, #0x7ffffffffffffff0
	b.eq .LBB25_7
	mov w8, #1115684864
	mov w9, #47186
	mvni v31.4s, #128, lsl #24
	dup v7.4s, w8
	mov w8, #59837
	movk w9, #16718, lsl #16
	movk w8, #17200, lsl #16
	dup v16.4s, w9
	mov w9, #60277
	dup v17.4s, w8
	mov w8, #21186
	movk w9, #17737, lsl #16
	movk w8, #17949, lsl #16
	dup v18.4s, w9
	mov w9, #26919
	dup v19.4s, w8
	mov w8, #44370
	movk w9, #17536, lsl #16
	movk w8, #17885, lsl #16
	dup v21.4s, w9
	mov w9, #63323
	dup v20.4s, w8
	mov w8, #30049
	movk w9, #17310, lsl #16
	movk w8, #48797, lsl #16
	dup v24.4s, w9
	mov w9, #18007
	dup v22.4s, w8
	mov w8, #17028
	movk w9, #17852, lsl #16
	movk w8, #49027, lsl #16
	dup v27.4s, w9
	mov w9, #20545
	dup v23.4s, w8
	mov w8, #60486
	movk w9, #15175, lsl #16
	movk w8, #17793, lsl #16
	dup v30.4s, w9
	adrp x22, linear_srgb::kernels::float::linear_to_srgb_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	add x22, x22, :lo12:linear_srgb::kernels::float::linear_to_srgb_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	dup v25.4s, w8
	mov w8, #4173
	movk w8, #17952, lsl #16
	mov x24, x20
	stp q20, q19, [x29, #-128]
	dup v26.4s, w8
	mov w8, #46319
	stp q18, q17, [x29, #-96]
	movk w8, #17487, lsl #16
	stp q16, q7, [x29, #-64]
	dup v28.4s, w8
	mov w8, #12900
	stp q24, q23, [sp, #96]
	movk w8, #16798, lsl #16
	stp q26, q25, [sp, #64]
	dup v29.4s, w8
	stp q22, q21, [sp, #128]
	stp q28, q27, [sp, #32]
	stp q30, q29, [sp]
.LBB25_4:
	ldr q0, [x24]
	fabs v1.4s, v0.4s
	stur q0, [x29, #-32]
	fcmgt v2.4s, v1.4s, v7.4s
	addp d2, v2.2d
	fmov x8, d2
	cbnz x8, .LBB25_6
	fsqrt v2.4s, v1.4s
	mov v3.16b, v18.16b
	mov v5.16b, v19.16b
	mov v6.16b, v25.16b
	fmla v3.4s, v17.4s, v2.4s
	fadd v4.4s, v2.4s, v24.4s
	fmla v5.4s, v2.4s, v3.4s
	fmla v6.4s, v2.4s, v4.4s
	mov v3.16b, v20.16b
	mov v4.16b, v26.16b
	fmla v3.4s, v2.4s, v5.4s
	fmla v4.4s, v2.4s, v6.4s
	mov v5.16b, v21.16b
	mov v6.16b, v27.16b
	fmla v5.4s, v2.4s, v3.4s
	fmla v6.4s, v2.4s, v4.4s
	mov v3.16b, v22.16b
	mov v4.16b, v28.16b
	fmla v3.4s, v2.4s, v5.4s
	fmla v4.4s, v2.4s, v6.4s
	mov v5.16b, v23.16b
	mov v6.16b, v29.16b
	fmla v5.4s, v2.4s, v3.4s
	fmla v6.4s, v2.4s, v4.4s
	fmul v3.4s, v1.4s, v16.4s
	fcmgt v1.4s, v30.4s, v1.4s
	fdiv v2.4s, v5.4s, v6.4s
	bsl v1.16b, v3.16b, v2.16b
	bit v0.16b, v1.16b, v31.16b
	stur q0, [x29, #-16]
	ldur q0, [x29, #-16]
	add x8, x24, #16
	subs x23, x23, #16
	str q0, [x24]
	mov x24, x8
	b.ne .LBB25_4
	b .LBB25_7
.LBB25_6:
	sub x8, x29, #16
	sub x0, x29, #32
	mov x1, x22
	bl linear_srgb::kernels::slow_chunk_cold::<archmage::tokens::generated::arm::NeonToken, 4>
	mvni v31.4s, #128, lsl #24
	ldp q30, q29, [sp]
	ldp q28, q27, [sp, #32]
	ldp q26, q25, [sp, #64]
	ldp q24, q23, [sp, #96]
	ldp q22, q21, [sp, #128]
	ldp q20, q19, [x29, #-128]
	ldp q18, q17, [x29, #-96]
	ldp q16, q7, [x29, #-64]
	ldur q0, [x29, #-16]
	add x8, x24, #16
	subs x23, x23, #16
	str q0, [x24]
	mov x24, x8
	b.ne .LBB25_4
.LBB25_7:
	cbnz x21, .LBB25_9
.LBB25_8:
	.cfi_def_cfa wsp, 368
	ldp x20, x19, [sp, #352]
	ldr x28, [sp, #304]
	ldp x22, x21, [sp, #336]
	ldp x24, x23, [sp, #320]
	ldp x29, x30, [sp, #288]
	add sp, sp, #368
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
.LBB25_9:
	.cfi_restore_state
	and x8, x19, #0x1ffffffffffffffc
	adrp x2, linear_srgb::kernels::float::linear_to_srgb_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	add x2, x2, :lo12:linear_srgb::kernels::float::linear_to_srgb_extended_tail::<magetypes::simd::generic::generated::f32x4_impl::f32x4<archmage::tokens::generated::arm::NeonToken>, 4, true>
	add x0, x20, x8, lsl #2
	mov x1, x21
	bl linear_srgb::kernels::finish_tail_cold::<archmage::tokens::generated::arm::NeonToken, 4>
	b .LBB25_8
.LBB25_10:
	bl archmage::tokens::generated::arm::neon_detect
	cbnz w0, .LBB25_2
.LBB25_11:
	mov x0, x20
	mov x1, x19
	.cfi_def_cfa wsp, 368
	ldp x20, x19, [sp, #352]
	ldr x28, [sp, #304]
	ldp x22, x21, [sp, #336]
	ldp x24, x23, [sp, #320]
	ldp x29, x30, [sp, #288]
	add sp, sp, #368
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
	b linear_srgb::simd::run_mut_scalar::<linear_srgb::simd::linear_to_srgb_extended_slice::Op>
