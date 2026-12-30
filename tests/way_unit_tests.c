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
 * @file way_unit_tests.c
 * @brief The tests of the choice between the ways to calculate sums of products.
 *
 * All ways give the same bits, so a wrong choice only takes longer, and no other test would notice
 * it.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../src/way.h"
#include "way_unit_tests.h"

/**
 * The numbers of some sums, and the way that is the fastest for them.
 */
struct way_case {

  /**
   * What the sums are.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Their numbers.
   *
   * @var struct dense_sums_shape shape.
   */
  struct dense_sums_shape shape;

  /**
   * The way.
   *
   * @var enum dense_way way.
   */
  enum dense_way way;
};

/**
 * The cases: 8 sums are enough to stand side by side, and 4 rows for values that are transposed.
 */
static const struct way_case way_cases[] = {
  {"one sum of one product", {.sum_count = 1, .product_count = 1}, DENSE_WAY_SINGLE_PRODUCTS},
  {"64 sums of one product", {.sum_count = 64, .product_count = 1}, DENSE_WAY_SINGLE_PRODUCTS},
  {"7 sums of 2 products", {.sum_count = 7, .product_count = 2}, DENSE_WAY_ONE_BY_ONE},
  {"8 sums of 2 products", {.sum_count = 8, .product_count = 2}, DENSE_WAY_SIDE_BY_SIDE},
  {"7 sums of 100 products", {.sum_count = 7, .product_count = 100}, DENSE_WAY_ONE_BY_ONE},
  {"3 rows of 8 sums, transposed", {.sum_count = 8, .product_count = 5, .transposed_row_count = 3}, DENSE_WAY_ONE_BY_ONE},
  {"4 rows of 8 sums, transposed", {.sum_count = 8, .product_count = 5, .transposed_row_count = 4}, DENSE_WAY_SIDE_BY_SIDE},
  {"4 rows of 7 sums, transposed", {.sum_count = 7, .product_count = 5, .transposed_row_count = 4}, DENSE_WAY_ONE_BY_ONE},
  {"one row of sums of one product, transposed", {.sum_count = 8, .product_count = 1, .transposed_row_count = 1}, DENSE_WAY_ONE_BY_ONE},
  {"4 rows of sums of one product, transposed", {.sum_count = 8, .product_count = 1, .transposed_row_count = 4}, DENSE_WAY_SIDE_BY_SIDE},
};

/** {@inheritdoc} */
int run_way_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(way_cases) / sizeof(way_cases[0]); i++) {
    enum dense_way way = dense_internal_choose_way(&way_cases[i].shape);
    failure_count += unit_test_report("the fastest way is chosen for", way == way_cases[i].way, way_cases[i].name);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
