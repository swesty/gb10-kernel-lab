!memref_gmem_i16 = !cute.memref<i16, gmem, "1:0">
!memref_gmem_i32 = !cute.memref<i32, gmem, "(?):(1)">
!memref_gmem_i32_1 = !cute.memref<i32, gmem, "1:0">
!memref_gmem_i64 = !cute.memref<i64, gmem, "(?):(1)">
module attributes {gpu.container_module} {
  gpu.module @kernels {
    lir.func public @kernel_cutlass_kernel_b12x_libquantnvfp4_csf_Pair_object_at__ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_tensorptri64_gmem_o_1____tensorptri32_gmem_o_1_ten_0(%arg0: !cute.ptr<i8, gmem, align<16>>, %arg1: !cute.ptr<i8, gmem, align<16>>, %arg2: !cute.ptr<i8, gmem, align<16>>, %arg3: !cute.ptr<i8, gmem, align<16>>, %arg4: !memref_gmem_i64, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: !memref_gmem_i32, %arg9: !memref_gmem_i32, %arg10: i32) attributes {cc_attr = #core.compute_capability<arch = sm_121>, cu_attrs = {max_dynamic_shared_size_bytes = #cuda.dev_max_shared_memory_optin, non_portable_cluster_size_allowed = 1 : i32}, cute.kernel, cutlass_launch_facts = {cluster_launch = false, cooperative_launch = false, exact_block_dim = array<i64: 256, 1, 1>, schema_version = 1 : i64}, gpu.kernel, nvvm.reqntid = array<i32: 256, 1, 1>, smem.hint_smem_base_uniform, smem.partition_num = 2 : i32} {
      %c1792_i64 = arith.constant 1792 : i64
      %c2176_i64 = arith.constant 2176 : i64
      %c256_i64 = arith.constant 256 : i64
      %c384_i64 = arith.constant 384 : i64
      %c832_i64 = arith.constant 832 : i64
      %c255_i32 = arith.constant 255 : i32
      %c8_i32 = arith.constant 8 : i32
      %c1_i64 = arith.constant 1 : i64
      %c32_i64 = arith.constant 32 : i64
      %c4_i64 = arith.constant 4 : i64
      %c4_i32 = arith.constant 4 : i32
      %c252645135_i32 = arith.constant 252645135 : i32
      %c12_i32 = arith.constant 12 : i32
      %c2_i64 = arith.constant 2 : i64
      %c64_i64 = arith.constant 64 : i64
      %c128_i32 = arith.constant 128 : i32
      %c512_i32 = arith.constant 512 : i32
      %c2048_i64 = arith.constant 2048 : i64
      %c128_i64 = arith.constant 128 : i64
      %c1152_i64 = arith.constant 1152 : i64
      %c1024_i64 = arith.constant 1024 : i64
      %c1280_i64 = arith.constant 1280 : i64
      %c1_i32 = arith.constant 1 : i32
      %false = arith.constant false
      %c32_i32 = arith.constant 32 : i32
      %c-1_i32 = arith.constant -1 : i32
      %c0_i64 = arith.constant 0 : i64
      %c2_i32 = arith.constant 2 : i32
      %c3_i32 = arith.constant 3 : i32
      %c256_i32 = arith.constant 256 : i32
      %c0_i32 = arith.constant 0 : i32
      %0 = nvvm.read.ptx.sreg.tid.x : i32
      %1 = nvvm.read.ptx.sreg.ctaid.x : i32
      %2 = arith.cmpi eq, %1, %c0_i32 : i32
      scf.if %2 {
        %10 = scf.while (%arg11 = %0) : (i32) -> i32 {
          %11 = arith.cmpi slt, %arg11, %arg10 : i32
          scf.condition(%11) %arg11 : i32
        } do {
        ^bb0(%arg11: i32):
          %coord = cute.make_coord(%arg11) : (i32) -> !cute.coord<"?">
          cute.memref.store(%arg8, %coord, %c0_i32) : (!memref_gmem_i32, !cute.coord<"?">, i32) -> ()
          cute.memref.store(%arg9, %coord, %c0_i32) : (!memref_gmem_i32, !cute.coord<"?">, i32) -> ()
          %11 = arith.addi %arg11, %c256_i32 : i32
          scf.yield %11 : i32
        }
      }
      %3 = arith.floordivsi %1, %c3_i32 : i32
      %4 = arith.remsi %1, %c3_i32 {divmod_migration} : i32
      %5 = arith.cmpi ne, %arg7, %c3_i32 : i32
      %6 = scf.if %5 -> (i32) {
        %coord = cute.make_coord(%3) : (i32) -> !cute.coord<"?">
        %10 = cute.memref.load(%arg4, %coord) : (!memref_gmem_i64, !cute.coord<"?">) -> i64
        %11 = arith.cmpi eq, %arg7, %c2_i32 : i32
        %12 = scf.if %11 -> (i32) {
          %13 = arith.cmpi sle, %10, %c0_i64 : i64
          %14 = arith.select %13, %c-1_i32, %3 : i32
          scf.yield %14 : i32
        } else {
          %13 = arith.cmpi sge, %10, %c0_i64 : i64
          %14 = arith.extsi %arg5 : i32 to i64
          %15 = arith.cmpi slt, %10, %14 : i64
          %16 = arith.andi %13, %15 : i1
          %17 = scf.if %16 -> (i32) {
            %20 = arith.trunci %10 : i64 to i32
            scf.yield %20 : i32
          } else {
            scf.yield %c-1_i32 : i32
          }
          %18 = arith.cmpi eq, %arg7, %c0_i32 : i32
          %19 = scf.if %18 -> (i32) {
            %20 = arith.remsi %0, %c32_i32 {divmod_migration} : i32
            %21:2 = scf.while (%arg11 = %false, %arg12 = %20) : (i1, i32) -> (i1, i32) {
              %24 = arith.cmpi slt, %arg12, %3 : i32
              scf.condition(%24) %arg11, %arg12 : i1, i32
            } do {
            ^bb0(%arg11: i1, %arg12: i32):
              %coord_0 = cute.make_coord(%arg12) : (i32) -> !cute.coord<"?">
              %24 = cute.memref.load(%arg4, %coord_0) : (!memref_gmem_i64, !cute.coord<"?">) -> i64
              %25 = arith.cmpi eq, %24, %10 : i64
              %26 = arith.ori %arg11, %25 : i1
              %27 = arith.addi %arg12, %c32_i32 : i32
              scf.yield %26, %27 : i1, i32
            }
            %22 = nvvm.vote.sync any %c-1_i32, %21#0 -> i1
            %23 = arith.select %22, %c-1_i32, %17 : i32
            scf.yield %23 : i32
          } else {
            scf.yield %17 : i32
          }
          scf.yield %19 : i32
        }
        scf.yield %12 : i32
      } else {
        scf.yield %3 : i32
      }
      %7 = arith.cmpi sge, %6, %c0_i32 : i32
      %8 = arith.cmpi slt, %6, %arg5 : i32
      %9 = arith.andi %7, %8 : i1
      scf.if %9 {
        %10 = arith.cmpi slt, %4, %c1_i32 : i32
        scf.if %10 {
          %iter = cute.recast_iter(%arg0) : !cute.ptr<i8, gmem, align<16>> to !cute.ptr<i16, gmem, align<16>>
          %iter_0 = cute.recast_iter(%arg0) : !cute.ptr<i8, gmem, align<16>> to !cute.ptr<i32, gmem, align<16>>
          %iter_1 = cute.recast_iter(%arg1) : !cute.ptr<i8, gmem, align<16>> to !cute.ptr<i32, gmem, align<16>>
          %11 = arith.extsi %6 : i32 to i64
          %12 = arith.muli %11, %c1280_i64 : i64
          %13 = arith.addi %12, %c1024_i64 : i64
          %14 = arith.extsi %4 : i32 to i64
          %15 = arith.muli %14, %c1152_i64 : i64
          %16 = arith.addi %13, %15 : i64
          %17 = arith.addi %12, %c2176_i64 : i64
          %18 = arith.muli %14, %c128_i64 : i64
          %19 = arith.addi %17, %18 : i64
          %20 = arith.muli %11, %c2048_i64 : i64
          %21 = arith.addi %20, %18 : i64
          %22 = scf.while (%arg11 = %0) : (i32) -> i32 {
            %23 = arith.cmpi slt, %arg11, %c512_i32 : i32
            scf.condition(%23) %arg11 : i32
          } do {
          ^bb0(%arg11: i32):
            %23 = arith.floordivsi %arg11, %c32_i32 : i32
            %24 = arith.remsi %arg11, %c32_i32 {divmod_migration} : i32
            %25 = arith.muli %24, %c2_i32 : i32
            %26 = arith.addi %25, %c128_i32 : i32
            %27 = arith.extsi %26 : i32 to i64
            %28 = arith.addi %16, %27 : i64
            %29 = arith.extsi %23 : i32 to i64
            %30 = arith.muli %29, %c64_i64 : i64
            %31 = arith.addi %28, %30 : i64
            %32 = arith.floordivsi %31, %c2_i64 : i64
            %int_tuple = cute.make_int_tuple(%32) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr = cute.add_offset(%iter, %int_tuple) : (!cute.ptr<i16, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i16, gmem>
            %shape = cute.make_shape() : () -> !cute.shape<"1">
            %lay = cute.make_layout(%shape) : !cute.layout<"1:0">
            %view = cute.make_view(%ptr, %lay) : !memref_gmem_i16
            %coord = cute.make_coord() : () -> !cute.coord<"0">
            %33 = cute.memref.load(%view, %coord) : (!memref_gmem_i16, !cute.coord<"0">) -> i16
            %34 = arith.extui %33 : i16 to i32
            %35 = arith.shli %34, %c12_i32 : i32
            %36 = arith.ori %34, %35 : i32
            %37 = arith.andi %36, %c252645135_i32 : i32
            %38 = arith.muli %24, %c4_i32 : i32
            %39 = arith.extsi %38 : i32 to i64
            %40 = arith.addi %16, %39 : i64
            %41 = arith.floordivsi %40, %c4_i64 : i64
            %int_tuple_2 = cute.make_int_tuple(%41) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr_3 = cute.add_offset(%iter_0, %int_tuple_2) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
            %view_4 = cute.make_view(%ptr_3, %lay) : !memref_gmem_i32_1
            %42 = cute.memref.load(%view_4, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
            %43 = arith.addi %37, %42 : i32
            %44 = arith.floordivsi %23, %c4_i32 : i32
            %45 = arith.extsi %44 : i32 to i64
            %46 = arith.muli %45, %c32_i64 : i64
            %47 = arith.addi %19, %46 : i64
            %48 = arith.floordivsi %47, %c4_i64 : i64
            %49 = arith.remsi %23, %c4_i32 {divmod_migration} : i32
            %50 = arith.addi %49, %c4_i32 : i32
            %51 = arith.extsi %50 : i32 to i64
            %52 = arith.addi %48, %51 : i64
            %int_tuple_5 = cute.make_int_tuple(%52) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr_6 = cute.add_offset(%iter_0, %int_tuple_5) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
            %view_7 = cute.make_view(%ptr_6, %lay) : !memref_gmem_i32_1
            %53 = cute.memref.load(%view_7, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
            %54 = arith.shli %c1_i32, %24 : i32
            %55 = arith.andi %53, %54 : i32
            %56 = arith.cmpi ne, %55, %c0_i32 : i32
            %57 = scf.if %56 -> (i32) {
              %64 = arith.addi %48, %c1_i64 : i64
              %int_tuple_10 = cute.make_int_tuple(%64) : (i64) -> !cute.int_tuple<"?{i64}">
              %ptr_11 = cute.add_offset(%iter_0, %int_tuple_10) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
              %view_12 = cute.make_view(%ptr_11, %lay) : !memref_gmem_i32_1
              %65 = cute.memref.load(%view_12, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
              %int_tuple_13 = cute.make_int_tuple(%48) : (i64) -> !cute.int_tuple<"?{i64}">
              %ptr_14 = cute.add_offset(%iter_0, %int_tuple_13) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
              %view_15 = cute.make_view(%ptr_14, %lay) : !memref_gmem_i32_1
              %66 = cute.memref.load(%view_15, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
              %67 = arith.muli %49, %c8_i32 : i32
              %68 = arith.shrui %65, %67 : i32
              %69 = arith.andi %68, %c255_i32 : i32
              %70 = arith.addi %66, %69 : i32
              %71 = arith.subi %54, %c1_i32 : i32
              %72 = arith.andi %53, %71 : i32
              %73 = math.ctpop %72 : i32
              %74 = arith.addi %70, %73 : i32
              %75 = arith.extui %74 : i32 to i64
              %int_tuple_16 = cute.make_int_tuple(%75) : (i64) -> !cute.int_tuple<"?{i64}">
              %ptr_17 = cute.add_offset(%iter_0, %int_tuple_16) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
              %view_18 = cute.make_view(%ptr_17, %lay) : !memref_gmem_i32_1
              %76 = cute.memref.load(%view_18, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
              scf.yield %76 : i32
            } else {
              scf.yield %43 : i32
            }
            %58 = arith.muli %29, %c128_i64 : i64
            %59 = arith.addi %21, %58 : i64
            %60 = arith.addi %59, %39 : i64
            %61 = arith.floordivsi %60, %c4_i64 : i64
            %int_tuple_8 = cute.make_int_tuple(%61) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr_9 = cute.add_offset(%iter_1, %int_tuple_8) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
            %62 = builtin.unrealized_conversion_cast %ptr_9 : !cute.ptr<i32, gmem> to !llvm.ptr<1>
            llvm.store %57, %62 : i32, !llvm.ptr<1>
            %63 = arith.addi %arg11, %c256_i32 : i32
            scf.yield %63 : i32
          }
        } else {
          %11 = arith.subi %4, %c1_i32 : i32
          %iter = cute.recast_iter(%arg2) : !cute.ptr<i8, gmem, align<16>> to !cute.ptr<i16, gmem, align<16>>
          %iter_0 = cute.recast_iter(%arg2) : !cute.ptr<i8, gmem, align<16>> to !cute.ptr<i32, gmem, align<16>>
          %iter_1 = cute.recast_iter(%arg3) : !cute.ptr<i8, gmem, align<16>> to !cute.ptr<i32, gmem, align<16>>
          %12 = arith.extsi %6 : i32 to i64
          %13 = arith.muli %12, %c832_i64 : i64
          %14 = arith.addi %13, %c1024_i64 : i64
          %15 = arith.extsi %11 : i32 to i64
          %16 = arith.muli %15, %c384_i64 : i64
          %17 = arith.addi %14, %16 : i64
          %18 = arith.addi %13, %c1792_i64 : i64
          %19 = arith.muli %15, %c32_i64 : i64
          %20 = arith.addi %18, %19 : i64
          %21 = arith.muli %12, %c1024_i64 : i64
          %22 = arith.muli %15, %c128_i64 : i64
          %23 = arith.addi %21, %22 : i64
          %24 = scf.while (%arg11 = %0) : (i32) -> i32 {
            %25 = arith.cmpi slt, %arg11, %c128_i32 : i32
            scf.condition(%25) %arg11 : i32
          } do {
          ^bb0(%arg11: i32):
            %25 = arith.floordivsi %arg11, %c32_i32 : i32
            %26 = arith.remsi %arg11, %c32_i32 {divmod_migration} : i32
            %27 = arith.muli %26, %c2_i32 : i32
            %28 = arith.addi %27, %c128_i32 : i32
            %29 = arith.extsi %28 : i32 to i64
            %30 = arith.addi %17, %29 : i64
            %31 = arith.extsi %25 : i32 to i64
            %32 = arith.muli %31, %c64_i64 : i64
            %33 = arith.addi %30, %32 : i64
            %34 = arith.floordivsi %33, %c2_i64 : i64
            %int_tuple = cute.make_int_tuple(%34) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr = cute.add_offset(%iter, %int_tuple) : (!cute.ptr<i16, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i16, gmem>
            %shape = cute.make_shape() : () -> !cute.shape<"1">
            %lay = cute.make_layout(%shape) : !cute.layout<"1:0">
            %view = cute.make_view(%ptr, %lay) : !memref_gmem_i16
            %coord = cute.make_coord() : () -> !cute.coord<"0">
            %35 = cute.memref.load(%view, %coord) : (!memref_gmem_i16, !cute.coord<"0">) -> i16
            %36 = arith.extui %35 : i16 to i32
            %37 = arith.shli %36, %c12_i32 : i32
            %38 = arith.ori %36, %37 : i32
            %39 = arith.andi %38, %c252645135_i32 : i32
            %40 = arith.muli %26, %c4_i32 : i32
            %41 = arith.extsi %40 : i32 to i64
            %42 = arith.addi %17, %41 : i64
            %43 = arith.floordivsi %42, %c4_i64 : i64
            %int_tuple_2 = cute.make_int_tuple(%43) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr_3 = cute.add_offset(%iter_0, %int_tuple_2) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
            %view_4 = cute.make_view(%ptr_3, %lay) : !memref_gmem_i32_1
            %44 = cute.memref.load(%view_4, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
            %45 = arith.addi %39, %44 : i32
            %46 = arith.floordivsi %25, %c4_i32 : i32
            %47 = arith.extsi %46 : i32 to i64
            %48 = arith.muli %47, %c32_i64 : i64
            %49 = arith.addi %20, %48 : i64
            %50 = arith.floordivsi %49, %c4_i64 : i64
            %51 = arith.remsi %25, %c4_i32 {divmod_migration} : i32
            %52 = arith.addi %51, %c4_i32 : i32
            %53 = arith.extsi %52 : i32 to i64
            %54 = arith.addi %50, %53 : i64
            %int_tuple_5 = cute.make_int_tuple(%54) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr_6 = cute.add_offset(%iter_0, %int_tuple_5) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
            %view_7 = cute.make_view(%ptr_6, %lay) : !memref_gmem_i32_1
            %55 = cute.memref.load(%view_7, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
            %56 = arith.shli %c1_i32, %26 : i32
            %57 = arith.andi %55, %56 : i32
            %58 = arith.cmpi ne, %57, %c0_i32 : i32
            %59 = scf.if %58 -> (i32) {
              %66 = arith.addi %50, %c1_i64 : i64
              %int_tuple_10 = cute.make_int_tuple(%66) : (i64) -> !cute.int_tuple<"?{i64}">
              %ptr_11 = cute.add_offset(%iter_0, %int_tuple_10) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
              %view_12 = cute.make_view(%ptr_11, %lay) : !memref_gmem_i32_1
              %67 = cute.memref.load(%view_12, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
              %int_tuple_13 = cute.make_int_tuple(%50) : (i64) -> !cute.int_tuple<"?{i64}">
              %ptr_14 = cute.add_offset(%iter_0, %int_tuple_13) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
              %view_15 = cute.make_view(%ptr_14, %lay) : !memref_gmem_i32_1
              %68 = cute.memref.load(%view_15, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
              %69 = arith.muli %51, %c8_i32 : i32
              %70 = arith.shrui %67, %69 : i32
              %71 = arith.andi %70, %c255_i32 : i32
              %72 = arith.addi %68, %71 : i32
              %73 = arith.subi %56, %c1_i32 : i32
              %74 = arith.andi %55, %73 : i32
              %75 = math.ctpop %74 : i32
              %76 = arith.addi %72, %75 : i32
              %77 = arith.extui %76 : i32 to i64
              %int_tuple_16 = cute.make_int_tuple(%77) : (i64) -> !cute.int_tuple<"?{i64}">
              %ptr_17 = cute.add_offset(%iter_0, %int_tuple_16) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
              %view_18 = cute.make_view(%ptr_17, %lay) : !memref_gmem_i32_1
              %78 = cute.memref.load(%view_18, %coord) : (!memref_gmem_i32_1, !cute.coord<"0">) -> i32
              scf.yield %78 : i32
            } else {
              scf.yield %45 : i32
            }
            %60 = arith.muli %31, %c256_i64 : i64
            %61 = arith.addi %23, %60 : i64
            %62 = arith.addi %61, %41 : i64
            %63 = arith.floordivsi %62, %c4_i64 : i64
            %int_tuple_8 = cute.make_int_tuple(%63) : (i64) -> !cute.int_tuple<"?{i64}">
            %ptr_9 = cute.add_offset(%iter_1, %int_tuple_8) : (!cute.ptr<i32, gmem, align<16>>, !cute.int_tuple<"?{i64}">) -> !cute.ptr<i32, gmem>
            %64 = builtin.unrealized_conversion_cast %ptr_9 : !cute.ptr<i32, gmem> to !llvm.ptr<1>
            llvm.store %59, %64 : i32, !llvm.ptr<1>
            %65 = arith.addi %arg11, %c256_i32 : i32
            scf.yield %65 : i32
          }
        }
      }
      return
    }
  }
  func.func @cutlass___call___b12x_libquantnvfp4_csf_Pair_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_1_1_1_1_0_Ptrgmem_Ptrgmem_0_CUstream(%arg0: !cute.ptr<i8, gmem, align<16>>, %arg1: !cute.ptr<i8, gmem, align<16>>, %arg2: !cute.ptr<i64, gmem>, %arg3: !cute.ptr<i8, gmem, align<16>>, %arg4: !cute.ptr<i8, gmem, align<16>>, %arg5: !cute.ptr<i8, gmem, align<16>>, %arg6: !cute.ptr<i8, gmem, align<16>>, %arg7: !cute.ptr<i64, gmem>, %arg8: !cute.ptr<i8, gmem, align<16>>, %arg9: !cute.ptr<i8, gmem, align<16>>, %arg10: !cute.ptr<i64, gmem>, %arg11: i32, %arg12: i64, %arg13: i64, %arg14: i32, %arg15: i32, %arg16: !cute.ptr<i32, gmem>, %arg17: !cute.ptr<i32, gmem>, %arg18: i32, %arg19: !cuda.stream) -> i32 attributes {llvm.emit_c_interface} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c256_i32 = arith.constant 256 : i32
    %c101376_i64 = arith.constant 101376 : i64
    %c3_i32 = arith.constant 3 : i32
    %shape = cute.make_shape(%arg14) : (i32) -> !cute.shape<"(?)">
    %lay = cute.make_layout(%shape) : !cute.layout<"(?):(1)">
    %view = cute.make_view(%arg10, %lay) : !memref_gmem_i64
    %shape_0 = cute.make_shape(%arg18) : (i32) -> !cute.shape<"(?)">
    %lay_1 = cute.make_layout(%shape_0) : !cute.layout<"(?):(1)">
    %view_2 = cute.make_view(%arg16, %lay_1) : !memref_gmem_i32
    %view_3 = cute.make_view(%arg17, %lay_1) : !memref_gmem_i32
    %0 = arith.muli %arg14, %c3_i32 : i32
    %1 = cute.kernel_smem_size @kernels::@kernel_cutlass_kernel_b12x_libquantnvfp4_csf_Pair_object_at__ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_tensorptri64_gmem_o_1____tensorptri32_gmem_o_1_ten_0 : i64
    %2 = arith.cmpi sgt, %1, %c101376_i64 : i64
    scf.if %2 {
      cute.print("\0AError: kernel '@kernels::@kernel_cutlass_kernel_b12x_libquantnvfp4_csf_Pair_object_at__ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_tensorptri64_gmem_o_1____tensorptri32_gmem_o_1_ten_0' launch shared memory exceeds current GPU arch sm_121a allowed. Allocated: {} bytes. Max: 101376 bytes.\0A\0A", %1) : i64
    }
    %3 = cuda.launch_cfg.create<max_attrs = 16 : i32> (blockDim = (%c256_i32, %c1_i32, %c1_i32), dynamicSmemBytes = %1, gridDim = (%0, %c1_i32, %c1_i32), stream = %arg19) : i32, i32, i32, i64, i32, i32, i32, !cuda.stream -> !cuda.launch_cfg<max_attrs = 16>
    cuda.launch_cfg.programmatic_stream_serialization_allowed[%3] %c0_i32 : !cuda.launch_cfg<max_attrs = 16>, i32
    cuda.launch_cfg.cooperative[%3] %c0_i32 : !cuda.launch_cfg<max_attrs = 16>, i32
    %4 = cuda.launch_ex @kernels::@kernel_cutlass_kernel_b12x_libquantnvfp4_csf_Pair_object_at__ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_ptri8_gmem_align16_tensorptri64_gmem_o_1____tensorptri32_gmem_o_1_ten_0<%3> (%arg0, %arg3, %arg5, %arg8, %view, %arg11, %arg14, %arg15, %view_2, %view_3, %arg18) {assume_kernel_attr = #cuda.assume_kernel_attr<true>} : !cuda.launch_cfg<max_attrs = 16>, (!cute.ptr<i8, gmem, align<16>>, !cute.ptr<i8, gmem, align<16>>, !cute.ptr<i8, gmem, align<16>>, !cute.ptr<i8, gmem, align<16>>, !memref_gmem_i64, i32, i32, i32, !memref_gmem_i32, !memref_gmem_i32, i32) -> !cuda.result
    %5 = cuda.cast %4 : !cuda.result -> i32
    cuda.return_if_error %5 : i32
    return %c0_i32 : i32
  }
}

