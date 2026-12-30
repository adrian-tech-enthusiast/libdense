/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file main.c
 * @brief The unit tests of libdense.
 */

#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "difference_unit_tests.h"
#include "known_answer_unit_tests.h"
#include "layer_unit_tests.h"
#include "refusal_unit_tests.h"
#include "rows_unit_tests.h"
#include "shared_memory_unit_tests.h"
#include "special_number_unit_tests.h"
#include "thread_unit_tests.h"
#include "way_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory or an open file fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  if (allocator_counter_install(counter) != 0) {
    (void)unit_test_report("the counter", 0, "stands before malloc()"); // The program ends with a failure anyway.
    return EXIT_FAILURE;
  }
  static const struct unit_test_group groups[] = {
    {"the shape and the first weights", run_layer_unit_tests},
    {"numbers that were calculated by hand", run_known_answer_unit_tests},
    {"finite differences", run_difference_unit_tests},
    {"several sums at once", run_rows_unit_tests},
    {"the choice of a way", run_way_unit_tests},
    {"several threads", run_thread_unit_tests},
    {"zeros, NaN and infinities", run_special_number_unit_tests},
    {"what the functions refuse", run_refusal_unit_tests},
    {"arrays that share memory", run_shared_memory_unit_tests},
    {"missing memory", run_allocation_unit_tests},
  };
  return unit_test_run_groups(groups, sizeof(groups) / sizeof(groups[0]), allocator_counter_blocks_of_context, counter);
}
