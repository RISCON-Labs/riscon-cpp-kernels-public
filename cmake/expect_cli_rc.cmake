# SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.20)
# Asserts that each benchmark CLI rejects malformed, out-of-range and surplus arguments with
# EXACTLY exit status 2 (status 0, ordinary exit status 1, a crash, a signal, or a timeout
# all fail the test; this is stricter than CTest's WILL_FAIL inversion, which would also
# accept an ordinary nonzero failure with exit status 1), and pairs every executable with a
# passing positive control (`bench_columnar 65`, `bench_aad 1 1`, `bench_sparse --quick`).
#
#   cmake -DBENCH_COLUMNAR=<path> -DBENCH_AAD=<path> -DBENCH_SPARSE=<path> -P expect_cli_rc.cmake
foreach(var BENCH_COLUMNAR BENCH_AAD BENCH_SPARSE)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "${var} is not set")
  endif()
endforeach()

set(qc_failures 0)
function(qc_expect_rc_timeout expected timeout_s exe)
  execute_process(COMMAND "${exe}" ${ARGN}
                  RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET TIMEOUT "${timeout_s}")
  string(JOIN " " shown ${ARGN})
  if(NOT rc STREQUAL "${expected}")
    message(SEND_ERROR "expected exit status ${expected}, got '${rc}': ${exe} ${shown}")
    math(EXPR n "${qc_failures} + 1")
    set(qc_failures ${n} PARENT_SCOPE)
  else()
    message(STATUS "rc=${expected} ok: ${exe} ${shown}")
  endif()
endfunction()

function(qc_expect_rc expected exe)
  qc_expect_rc_timeout("${expected}" 60 "${exe}" ${ARGN})
  set(qc_failures ${qc_failures} PARENT_SCOPE)
endfunction()

function(qc_expect_empty_arg expected exe)
  execute_process(COMMAND "${exe}" ""
                  RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET TIMEOUT 60)
  if(NOT rc STREQUAL "${expected}")
    message(SEND_ERROR "expected exit status ${expected}, got '${rc}': ${exe} \"\"")
    math(EXPR n "${qc_failures} + 1")
    set(qc_failures ${n} PARENT_SCOPE)
  else()
    message(STATUS "rc=${expected} ok: ${exe} \"\"")
  endif()
endfunction()

qc_expect_rc(0 "${BENCH_COLUMNAR}" 65)                         # valid minimum row count (positive boundary control)
qc_expect_empty_arg(2 "${BENCH_COLUMNAR}")                     # explicit empty-string argument (distinct from omitted)
qc_expect_rc(2 "${BENCH_COLUMNAR}" 64)                         # below the minimum row count
qc_expect_rc(2 "${BENCH_COLUMNAR}" 65x)                        # trailing garbage on valid minimum
qc_expect_rc(2 "${BENCH_COLUMNAR}" -1)                         # sign
qc_expect_rc(2 "${BENCH_COLUMNAR}" 4294967297)                 # above the maximum row count
qc_expect_rc(2 "${BENCH_COLUMNAR}" 18446744073709551616)       # UINT64_MAX + 1 parser overflow (wraps to 0)
qc_expect_rc(2 "${BENCH_COLUMNAR}" 18446744073709551681)       # 2^64 + 65 parser overflow (wraps to valid 65)
qc_expect_rc(2 "${BENCH_COLUMNAR}" 65 2)                       # surplus argument with valid first argument

qc_expect_rc(0 "${BENCH_AAD}" 1 1)                             # valid minimum invocation (positive control)
qc_expect_empty_arg(2 "${BENCH_AAD}")                          # explicit empty-string argument (distinct from omitted)
qc_expect_rc(2 "${BENCH_AAD}" 0)                               # zero paths
qc_expect_rc(2 "${BENCH_AAD}" -1)                              # sign
qc_expect_rc(2 "${BENCH_AAD}" 10x)                             # trailing garbage
qc_expect_rc(2 "${BENCH_AAD}" 18446744073709551616 1)          # UINT64_MAX + 1 paths parser overflow (wraps to 0)
qc_expect_rc(2 "${BENCH_AAD}" 18446744073709551617 1)          # 2^64 + 1 paths parser overflow (wraps to valid 1)
qc_expect_rc(2 "${BENCH_AAD}" 10 0)                            # zero steps
qc_expect_rc(2 "${BENCH_AAD}" 10 10000001)                     # steps above the maximum
qc_expect_rc(2 "${BENCH_AAD}" 10 18446744073709551616)         # UINT64_MAX + 1 steps parser overflow (wraps to 0)
qc_expect_rc(2 "${BENCH_AAD}" 10 18446744073709551617)         # 2^64 + 1 steps parser overflow (wraps to valid 1)
qc_expect_rc(2 "${BENCH_AAD}" 10 12 extra)                     # surplus argument

qc_expect_rc_timeout(0 300 "${BENCH_SPARSE}" --quick)          # valid quick invocation (positive control, separate timeout)
qc_expect_empty_arg(2 "${BENCH_SPARSE}")                       # explicit empty-string argument
qc_expect_rc(2 "${BENCH_SPARSE}" --bad-arg)                    # unknown flag
qc_expect_rc(2 "${BENCH_SPARSE}" quick)                        # flag without dashes
qc_expect_rc(2 "${BENCH_SPARSE}" --quick extra)                # surplus argument

if(qc_failures GREATER 0)
  message(FATAL_ERROR "${qc_failures} CLI negative check(s) failed")
endif()
