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
 * @file way.h
 * @brief How the passes calculate their sums of products, and the limits at which another way is
 *   faster.
 *
 * Each way adds the products of a sum in the same order, so all of them give the same bits. A pass
 * chooses once for all of its rows, and not for each one.
 *
 * Only the library itself sees it.
 */

#ifndef WAY_H
#define WAY_H

#include <stddef.h>
#include <num.h>

/**
 * The fewest sums that are calculated side by side. For fewer, one sum after the other is up to
 * four times as fast, as long as each has at most about 30 products, as in a small layer.
 *
 * The times beside the two limits come from gcc 15.2 with -O3, on an AMD Ryzen AI MAX+ 395.
 */
#define DENSE_MIN_SUMS 8

/**
 * The fewest rows of sums for which the values are transposed first, once for all rows. For a
 * single row, one sum after the other is up to twice as fast with up to 64 products each. For 2 or
 * 3 rows it takes up to a third less time with up to 16 products, and more time with many of them.
 */
#define DENSE_MIN_TRANSPOSED_ROWS 4

/**
 * A way to calculate a row of sums of products.
 */
enum dense_way {

  /**
   * Each sum has a single product, so there is nothing to add up. It is the usual way back of a
   * program that trains with one row at a time.
   */
  DENSE_WAY_SINGLE_PRODUCTS,

  /**
   * One sum after the other.
   */
  DENSE_WAY_ONE_BY_ONE,

  /**
   * Many sums at once, with dense_internal_add_side_by_side().
   */
  DENSE_WAY_SIDE_BY_SIDE,
};

/**
 * What the choice of a way depends on.
 */
struct dense_sums_shape {

  /**
   * The number of sums in a row, which can be calculated side by side.
   *
   * @var size_t sum_count.
   */
  size_t sum_count;

  /**
   * The number of products that each sum adds up.
   *
   * @var size_t product_count.
   */
  size_t product_count;

  /**
   * The number of rows of sums that use the same values, when these have to be transposed before
   * the sums can stand side by side. 0 when they stand as they are needed.
   *
   * @var size_t transposed_row_count.
   */
  size_t transposed_row_count;
};

/**
 * Choose the way that is the fastest for these sums.
 *
 * @param const struct dense_sums_shape *shape
 *   The numbers of the sums.
 *
 * @return enum dense_way
 *   The way. For values that have to be transposed it is never DENSE_WAY_SINGLE_PRODUCTS.
 */
enum dense_way dense_internal_choose_way(const struct dense_sums_shape *shape);

/**
 * Add products to many sums side by side, with num_add_multiples().
 *
 * That function is large, and the compiler copies it into each function that calls it. This is the
 * only call: inside the loops of the backward pass, a small layer that trains with one row at a
 * time would take up to twice as long, although it doesn't use it.
 *
 * @param const struct num_multiples *multiples
 *   The rows of values and their factors.
 * @param double *sums
 *   The sums.
 * @param size_t count
 *   How many sums there are.
 */
void dense_internal_add_side_by_side(const struct num_multiples *multiples, double *sums, size_t count);

#endif // WAY_H
