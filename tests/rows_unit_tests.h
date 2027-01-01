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
 * @file rows_unit_tests.h
 * @brief The tests that compare the functions for several rows with plain loops, bit for bit.
 */

#ifndef ROWS_UNIT_TESTS_H
#define ROWS_UNIT_TESTS_H

#include <stddef.h>

/**
 * Check the functions that calculate several sums at once: every result must be the same,
 * bit for bit, as that of plain loops that calculate one sum after the other.
 *
 * @return size_t
 *   The number of failed checks.
 */
size_t run_rows_unit_tests(void);

#endif // ROWS_UNIT_TESTS_H
