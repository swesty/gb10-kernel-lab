!memref_gmem_i32 = !cute.memref<i32, gmem, "(?):(1)">
!memref_gmem_i64 = !cute.memref<i64, gmem, "(?):(1)">
module attributes {gpu.container_module} {
  gpu.module @kernels {
    lir.func public @kernel_cutlass_kernel_b12x_libquantcsf_routing_ActiveExperts_object_at__tensorptri64_gmem_o_1_tensorptri32_gmem_o_1___0(%arg0: !memref_gmem_i64, %arg1: !memref_gmem_i32, %arg2: i32, %arg3: i32) attributes {cc_attr = #core.compute_capability<arch = sm_121>, cu_attrs = {max_dynamic_shared_size_bytes = #cuda.dev_max_shared_memory_optin, non_portable_cluster_size_allowed = 1 : i32}, cute.kernel, cutlass_launch_facts = {cluster_launch = false, cooperative_launch = false, exact_block_dim = array<i64: 256, 1, 1>, schema_version = 1 : i64}, gpu.kernel, nvvm.reqntid = array<i32: 256, 1, 1>, smem.hint_smem_base_uniform, smem.partition_num = 2 : i32} {
      %c0_i32 = arith.constant 0 : i32
      %c-1_i32 = arith.constant -1 : i32
      %false = arith.constant false
      %c32_i32 = arith.constant 32 : i32
      %c8_i32 = arith.constant 8 : i32
      %0 = nvvm.read.ptx.sreg.tid.x : i32
      %1 = nvvm.read.ptx.sreg.ctaid.x : i32
      %2 = arith.muli %1, %c8_i32 : i32
      %3 = arith.floordivsi %0, %c32_i32 : i32
      %4 = arith.addi %2, %3 : i32
      %5 = arith.remsi %0, %c32_i32 {divmod_migration} : i32
      %6 = arith.cmpi slt, %4, %arg3 : i32
      scf.if %6 {
        %7:2 = scf.while (%arg4 = %false, %arg5 = %5) : (i1, i32) -> (i1, i32) {
          %10 = arith.cmpi slt, %arg5, %arg2 : i32
          scf.condition(%10) %arg4, %arg5 : i1, i32
        } do {
        ^bb0(%arg4: i1, %arg5: i32):
          %coord = cute.make_coord(%arg5) : (i32) -> !cute.coord<"?">
          %10 = cute.memref.load(%arg0, %coord) : (!memref_gmem_i64, !cute.coord<"?">) -> i64
          %11 = arith.extsi %4 : i32 to i64
          %12 = arith.cmpi eq, %10, %11 : i64
          %13 = arith.ori %arg4, %12 : i1
          %14 = arith.addi %arg5, %c32_i32 : i32
          scf.yield %13, %14 : i1, i32
        }
        %8 = nvvm.vote.sync any %c-1_i32, %7#0 -> i1
        %9 = arith.cmpi eq, %5, %c0_i32 : i32
        scf.if %9 {
          %10 = arith.extui %8 : i1 to i32
          %coord = cute.make_coord(%4) : (i32) -> !cute.coord<"?">
          cute.memref.store(%arg1, %coord, %10) : (!memref_gmem_i32, !cute.coord<"?">, i32) -> ()
        }
      }
      return
    }
  }
  func.func @cutlass___call___b12x_libquantcsf_routing_ActiveExperts_object_at__Ptrgmem_Ptrgmem_1_1_CUstream0x0(%arg0: !cute.ptr<i64, gmem>, %arg1: !cute.ptr<i32, gmem>, %arg2: i32, %arg3: i32, %arg4: !cuda.stream) -> i32 attributes {llvm.emit_c_interface} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c256_i32 = arith.constant 256 : i32
    %c101376_i64 = arith.constant 101376 : i64
    %c8_i32 = arith.constant 8 : i32
    %c7_i32 = arith.constant 7 : i32
    %shape = cute.make_shape(%arg2) : (i32) -> !cute.shape<"(?)">
    %lay = cute.make_layout(%shape) : !cute.layout<"(?):(1)">
    %view = cute.make_view(%arg0, %lay) : !memref_gmem_i64
    %shape_0 = cute.make_shape(%arg3) : (i32) -> !cute.shape<"(?)">
    %lay_1 = cute.make_layout(%shape_0) : !cute.layout<"(?):(1)">
    %view_2 = cute.make_view(%arg1, %lay_1) : !memref_gmem_i32
    %0 = arith.addi %arg3, %c7_i32 : i32
    %1 = arith.floordivsi %0, %c8_i32 : i32
    %2 = cute.kernel_smem_size @kernels::@kernel_cutlass_kernel_b12x_libquantcsf_routing_ActiveExperts_object_at__tensorptri64_gmem_o_1_tensorptri32_gmem_o_1___0 : i64
    %3 = arith.cmpi sgt, %2, %c101376_i64 : i64
    scf.if %3 {
      cute.print("\0AError: kernel '@kernels::@kernel_cutlass_kernel_b12x_libquantcsf_routing_ActiveExperts_object_at__tensorptri64_gmem_o_1_tensorptri32_gmem_o_1___0' launch shared memory exceeds current GPU arch sm_121a allowed. Allocated: {} bytes. Max: 101376 bytes.\0A\0A", %2) : i64
    }
    %4 = cuda.launch_cfg.create<max_attrs = 16 : i32> (blockDim = (%c256_i32, %c1_i32, %c1_i32), dynamicSmemBytes = %2, gridDim = (%1, %c1_i32, %c1_i32), stream = %arg4) : i32, i32, i32, i64, i32, i32, i32, !cuda.stream -> !cuda.launch_cfg<max_attrs = 16>
    cuda.launch_cfg.programmatic_stream_serialization_allowed[%4] %c0_i32 : !cuda.launch_cfg<max_attrs = 16>, i32
    cuda.launch_cfg.cooperative[%4] %c0_i32 : !cuda.launch_cfg<max_attrs = 16>, i32
    %5 = cuda.launch_ex @kernels::@kernel_cutlass_kernel_b12x_libquantcsf_routing_ActiveExperts_object_at__tensorptri64_gmem_o_1_tensorptri32_gmem_o_1___0<%4> (%view, %view_2, %arg2, %arg3) {assume_kernel_attr = #cuda.assume_kernel_attr<true>} : !cuda.launch_cfg<max_attrs = 16>, (!memref_gmem_i64, !memref_gmem_i32, i32, i32) -> !cuda.result
    %6 = cuda.cast %5 : !cuda.result -> i32
    cuda.return_if_error %6 : i32
    return %c0_i32 : i32
  }
}

