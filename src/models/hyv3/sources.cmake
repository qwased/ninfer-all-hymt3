target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/moe_ops.cu"
  "${CMAKE_CURRENT_LIST_DIR}/qk_ops.cu"
)
