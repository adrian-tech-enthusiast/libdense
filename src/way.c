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
 * @file way.c
 * @brief The choice between the ways to calculate sums of products, and the way for many of them.
 */

#include <stdbool.h>
#include <stddef.h>
#include <num.h>
#include "way.h"

/** {@inheritdoc} */
enum dense_way dense_internal_choose_way(const struct dense_sums_shape *shape) {
  bool is_transposed = (shape->transposed_row_count != 0);
  if (!is_transposed && shape->product_count == 1) {
    return DENSE_WAY_SINGLE_PRODUCTS;
  }
  if (shape->sum_count < DENSE_MIN_SUMS) {
    return DENSE_WAY_ONE_BY_ONE;
  }
  if (is_transposed && shape->transposed_row_count < DENSE_MIN_TRANSPOSED_ROWS) {
    return DENSE_WAY_ONE_BY_ONE;
  }
  return DENSE_WAY_SIDE_BY_SIDE;
}

/** {@inheritdoc} */
void dense_internal_add_side_by_side(const struct num_multiples *multiples, double *sums, size_t count) {
  num_add_multiples(multiples, sums, count);
}
