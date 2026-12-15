!memref_gmem_bf16 = !cute.memref<bf16, gmem, align<16>, "(?):(1)">
!memref_gmem_f16 = !cute.memref<f16, gmem, align<16>, "(?{i64}):(1)">
!memref_gmem_f32 = !cute.memref<f32, gmem, "(?):(1)">
!memref_gmem_i32 = !cute.memref<i32, gmem, "(?):(1)">
!memref_gmem_i32_1 = !cute.memref<i32, gmem, "(?{i64}):(1)">
module attributes {gpu.container_module} {
  gpu.module @kernels {
    lir.func public @kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelW4A16TopKSumKernel_object_at__tensorptrbf16gmemalign16o1_tensorptrbf16gmemalign16o1_tensorptrf32gmemo1_tensorptri32gmemo1_tensorptri3_0(%arg0: !memref_gmem_bf16, %arg1: !memref_gmem_bf16, %arg2: !memref_gmem_f32, %arg3: !memref_gmem_i32, %arg4: !memref_gmem_i32_1, %arg5: !memref_gmem_f16, %arg6: i32, %arg7: i32, %arg8: i32) attributes {cc_attr = #core.compute_capability<arch = sm_121>, cu_attrs = {max_dynamic_shared_size_bytes = #cuda.dev_max_shared_memory_optin, non_portable_cluster_size_allowed = 1 : i32}, cute.kernel, cutlass_launch_facts = {cluster_launch = false, cooperative_launch = false, exact_block_dim = array<i64: 256, 1, 1>, schema_version = 1 : i64}, gpu.kernel, nvvm.reqntid = array<i32: 256, 1, 1>, smem.hint_smem_base_uniform, smem.partition_num = 2 : i32} {
      %c256_i64 = arith.constant 256 : i64
      %cst = arith.constant 0.000000e+00 : f32
      %c1_i32 = arith.constant 1 : i32
      %c-1_i32 = arith.constant -1 : i32
      %c0_i32 = arith.constant 0 : i32
      %c2_i32 = arith.constant 2 : i32
      %c256_i32 = arith.constant 256 : i32
      %0 = nvvm.read.ptx.sreg.tid.x : i32
      %1 = nvvm.read.ptx.sreg.ctaid.x : i32
      %2 = arith.muli %1, %c256_i32 : i32
      %3 = arith.addi %2, %0 : i32
      %4 = arith.muli %arg8, %c256_i32 : i32
      %5 = arith.cmpi slt, %3, %4 : i32
      scf.if %5 {
        %6 = arith.floordivsi %3, %c256_i32 : i32
        %7 = arith.muli %6, %c256_i32 : i32
        %8 = arith.subi %3, %7 : i32
        %9 = arith.muli %6, %c2_i32 : i32
        %coord = cute.make_coord(%9) : (i32) -> !cute.coord<"?">
        %10 = cute.memref.load(%arg3, %coord) : (!memref_gmem_i32, !cute.coord<"?">) -> i32
        %11 = arith.cmpi sge, %10, %c0_i32 : i32
        %12 = arith.cmpi slt, %10, %arg7 : i32
        %13 = arith.andi %11, %12 : i1
        %14 = scf.if %13 -> (i32) {
          %coord_2 = cute.make_coord(%10) : (i32) -> !cute.coord<"?">
          %36 = cute.memref.load(%arg4, %coord_2) : (!memref_gmem_i32_1, !cute.coord<"?">) -> i32
          scf.yield %36 : i32
        } else {
          scf.yield %c-1_i32 : i32
        }
        %15 = arith.cmpi slt, %14, %c0_i32 : i32
        %16 = arith.cmpi sge, %14, %arg6 : i32
        %17 = arith.extui %15 : i1 to i32
        %18 = arith.extui %16 : i1 to i32
        %19 = arith.select %15, %17, %18 : i32
        %20 = arith.cmpi eq, %19, %c0_i32 : i32
        %21 = scf.if %20 -> (f32) {
          %36 = arith.extsi %9 : i32 to i64
          %37 = arith.muli %36, %c256_i64 : i64
          %38 = arith.extsi %8 : i32 to i64
          %39 = arith.addi %37, %38 : i64
          %coord_2 = cute.make_coord(%39) : (i64) -> !cute.coord<"?{i64}">
          %40 = cute.memref.load(%arg0, %coord_2) : (!memref_gmem_bf16, !cute.coord<"?{i64}">) -> bf16
          %41 = arith.extf %40 : bf16 to f32
          %42 = llvm.inline_asm asm_dialect = att "mov.b32 $0, $1;", "=f,f" %41 : (f32) -> f32
          %43 = arith.addf %42, %cst : f32
          scf.yield %43 : f32
        } else {
          scf.yield %cst : f32
        }
        %22 = arith.addi %9, %c1_i32 : i32
        %coord_0 = cute.make_coord(%22) : (i32) -> !cute.coord<"?">
        %23 = cute.memref.load(%arg3, %coord_0) : (!memref_gmem_i32, !cute.coord<"?">) -> i32
        %24 = arith.cmpi sge, %23, %c0_i32 : i32
        %25 = arith.cmpi slt, %23, %arg7 : i32
        %26 = arith.andi %24, %25 : i1
        %27 = scf.if %26 -> (i32) {
          %coord_2 = cute.make_coord(%23) : (i32) -> !cute.coord<"?">
          %36 = cute.memref.load(%arg4, %coord_2) : (!memref_gmem_i32_1, !cute.coord<"?">) -> i32
          scf.yield %36 : i32
        } else {
          scf.yield %c-1_i32 : i32
        }
        %28 = arith.cmpi slt, %27, %c0_i32 : i32
        %29 = arith.cmpi sge, %27, %arg6 : i32
        %30 = arith.extui %28 : i1 to i32
        %31 = arith.extui %29 : i1 to i32
        %32 = arith.select %28, %30, %31 : i32
        %33 = arith.cmpi eq, %32, %c0_i32 : i32
        %34 = scf.if %33 -> (f32) {
          %36 = arith.extsi %22 : i32 to i64
          %37 = arith.muli %36, %c256_i64 : i64
          %38 = arith.extsi %8 : i32 to i64
          %39 = arith.addi %37, %38 : i64
          %coord_2 = cute.make_coord(%39) : (i64) -> !cute.coord<"?{i64}">
          %40 = cute.memref.load(%arg0, %coord_2) : (!memref_gmem_bf16, !cute.coord<"?{i64}">) -> bf16
          %41 = arith.extf %40 : bf16 to f32
          %42 = llvm.inline_asm asm_dialect = att "mov.b32 $0, $1;", "=f,f" %41 : (f32) -> f32
          %43 = arith.addf %21, %42 : f32
          scf.yield %43 : f32
        } else {
          scf.yield %21 : f32
        }
        %35 = arith.truncf %34 : f32 to bf16
        %coord_1 = cute.make_coord(%3) : (i32) -> !cute.coord<"?">
        cute.memref.store(%arg1, %coord_1, %35) : (!memref_gmem_bf16, !cute.coord<"?">, bf16) -> ()
      }
      return
    }
  }
  func.func @cutlass___call___b12xmoe_sharedkernelsw4a16kernelW4A16TopKSumKernel_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem___1_CUstream0x0(%arg0: !cute.ptr<bf16, gmem, align<16>>, %arg1: !cute.ptr<bf16, gmem, align<16>>, %arg2: !cute.ptr<f32, gmem>, %arg3: !cute.ptr<i32, gmem>, %arg4: !cute.ptr<i32, gmem>, %arg5: !cute.ptr<f16, gmem, align<16>>, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: !cuda.stream) -> i32 attributes {llvm.emit_c_interface} {
    %c255_i32 = arith.constant 255 : i32
    %c0_i32 = arith.constant 0 : i32
    %c101376_i64 = arith.constant 101376 : i64
    %c1_i32 = arith.constant 1 : i32
    %c256_i64 = arith.constant 256 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c256_i32 = arith.constant 256 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = arith.muli %arg8, %c512_i32 : i32
    %shape = cute.make_shape(%0) : (i32) -> !cute.shape<"(?)">
    %stride = cute.make_stride() : () -> !cute.stride<"(1)">
    %lay = cute.make_layout(%shape, %stride) : !cute.layout<"(?):(1)">
    %view = cute.make_view(%arg0, %lay) : !memref_gmem_bf16
    %1 = arith.muli %arg8, %c256_i32 : i32
    %shape_0 = cute.make_shape(%1) : (i32) -> !cute.shape<"(?)">
    %lay_1 = cute.make_layout(%shape_0, %stride) : !cute.layout<"(?):(1)">
    %view_2 = cute.make_view(%arg1, %lay_1) : !memref_gmem_bf16
    %2 = arith.muli %arg8, %c2_i32 : i32
    %shape_3 = cute.make_shape(%2) : (i32) -> !cute.shape<"(?)">
    %lay_4 = cute.make_layout(%shape_3, %stride) : !cute.layout<"(?):(1)">
    %view_5 = cute.make_view(%arg2, %lay_4) : !memref_gmem_f32
    %view_6 = cute.make_view(%arg3, %lay_4) : !memref_gmem_i32
    %3 = arith.extsi %arg7 : i32 to i64
    %4 = arith.addi %3, %c1_i64 : i64
    %shape_7 = cute.make_shape(%4) : (i64) -> !cute.shape<"(?{i64})">
    %lay_8 = cute.make_layout(%shape_7, %stride) : !cute.layout<"(?{i64}):(1)">
    %view_9 = cute.make_view(%arg4, %lay_8) : !memref_gmem_i32_1
    %5 = arith.extsi %arg6 : i32 to i64
    %6 = arith.muli %5, %c256_i64 : i64
    %shape_10 = cute.make_shape(%6) : (i64) -> !cute.shape<"(?{i64})">
    %lay_11 = cute.make_layout(%shape_10, %stride) : !cute.layout<"(?{i64}):(1)">
    %view_12 = cute.make_view(%arg5, %lay_11) : !memref_gmem_f16
    %7 = arith.addi %1, %c255_i32 : i32
    %8 = arith.floordivsi %7, %c256_i32 : i32
    %9 = cute.kernel_smem_size @kernels::@kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelW4A16TopKSumKernel_object_at__tensorptrbf16gmemalign16o1_tensorptrbf16gmemalign16o1_tensorptrf32gmemo1_tensorptri32gmemo1_tensorptri3_0 : i64
    %10 = arith.cmpi sgt, %9, %c101376_i64 : i64
    scf.if %10 {
      cute.print("\0AError: kernel '@kernels::@kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelW4A16TopKSumKernel_object_at__tensorptrbf16gmemalign16o1_tensorptrbf16gmemalign16o1_tensorptrf32gmemo1_tensorptri32gmemo1_tensorptri3_0' launch shared memory exceeds current GPU arch sm_121a allowed. Allocated: {} bytes. Max: 101376 bytes.\0A\0A", %9) : i64
    }
    %11 = cuda.launch_cfg.create<max_attrs = 16 : i32> (blockDim = (%c256_i32, %c1_i32, %c1_i32), dynamicSmemBytes = %9, gridDim = (%8, %c1_i32, %c1_i32), stream = %arg9) : i32, i32, i32, i64, i32, i32, i32, !cuda.stream -> !cuda.launch_cfg<max_attrs = 16>
    cuda.launch_cfg.programmatic_stream_serialization_allowed[%11] %c0_i32 : !cuda.launch_cfg<max_attrs = 16>, i32
    cuda.launch_cfg.cooperative[%11] %c0_i32 : !cuda.launch_cfg<max_attrs = 16>, i32
    %12 = cuda.launch_ex @kernels::@kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelW4A16TopKSumKernel_object_at__tensorptrbf16gmemalign16o1_tensorptrbf16gmemalign16o1_tensorptrf32gmemo1_tensorptri32gmemo1_tensorptri3_0<%11> (%view, %view_2, %view_5, %view_6, %view_9, %view_12, %arg6, %arg7, %arg8) {assume_kernel_attr = #cuda.assume_kernel_attr<true>} : !cuda.launch_cfg<max_attrs = 16>, (!memref_gmem_bf16, !memref_gmem_bf16, !memref_gmem_f32, !memref_gmem_i32, !memref_gmem_i32_1, !memref_gmem_f16, i32, i32, i32) -> !cuda.result
    %13 = cuda.cast %12 : !cuda.result -> i32
    cuda.return_if_error %13 : i32
    return %c0_i32 : i32
  }
}

