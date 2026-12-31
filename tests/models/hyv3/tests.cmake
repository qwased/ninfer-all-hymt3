ninfer_add_test(ninfer_hyv3_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_hyv3_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer::json)
set_tests_properties(ninfer_hyv3_frontend_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_hyv3_executor_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_executor.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_op_test(ninfer_hyv3_weight_oracle_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_weight_oracle.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/layer_bank_burn.cu"
          "${CMAKE_CURRENT_LIST_DIR}/router_tile_probe.cu"
          "${CMAKE_CURRENT_LIST_DIR}/residual_rmsnorm_probe.cu"
          "${CMAKE_CURRENT_LIST_DIR}/bf16_rows_probe.cu"
          "${CMAKE_CURRENT_LIST_DIR}/norm_q8_probe.cu"
  LIBRARIES ninfer_model_runtime)
target_include_directories(ninfer_hyv3_weight_oracle_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")

ninfer_add_test(ninfer_hyv3_real_artifact_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_real_artifact.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hyv3_real_artifact_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hyv3_engine_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_hyv3_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)
