# Each failure runs in its own process, including cleanup during stack unwinding.
# 77 means fail-closed ran before local storage could be released; 99 means release.
foreach(unwind RANGE 0 1)
  foreach(boundary RANGE 1 11)
    execute_process(
      COMMAND "${TEST_PROGRAM}" --peer-unselect-failure ${boundary} ${unwind}
      RESULT_VARIABLE result
      OUTPUT_VARIABLE output
      ERROR_VARIABLE error
      TIMEOUT 10)
    if(NOT "${result}" STREQUAL "77")
      message(FATAL_ERROR "unselect boundary=${boundary} unwind=${unwind}: ${result}\n${output}${error}")
    endif()
  endforeach()
endforeach()
