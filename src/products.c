/**
 * @file products.c
 * @brief The sums of products that the forward and the backward pass need.
 *
 * The passes call dense_internal_add_products(), which asks nothing. dense_add_products() asks
 * its questions first, for a program that has sums of its own.
 */

#include <limits.h>
#include <stddef.h>
#include <allocator.h>
#include <num.h>
#include "../include/dense.h"
#include "layer.h"
#include "products.h"

/**
 * The rows whose products add_pass() adds in one pass over the sums. More rows need
 * fewer loads and stores of the sums, but each sum then waits longer for its additions.
 */
#define ROWS_PER_PASS 4

/**
 * The sums that add_block() calculates side by side: a whole block, and half of one for the
 * sums that are left.
 */
#define SUMS_PER_BLOCK 16
#define SUMS_PER_HALF_BLOCK 8

/**
 * A number of values so small that the product of two of them, and one more, are below
 * DENSE_MOST_VALUES: 2^30 for a size_t of 64 bits.
 */
#define SMALL_COUNT ((size_t)1 << ((sizeof(size_t) * CHAR_BIT / 2) - 2))

/**
 * Give the part of some rows that begins at one row and at one column.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param size_t first_row
 *   The first row of the part.
 * @param size_t first_column
 *   The first column of the part.
 *
 * @return struct dense_products
 *   The part, down to the last row.
 */
static inline struct dense_products find_part(const struct dense_products *products, size_t first_row, size_t first_column) {
  struct dense_products part = *products;
  part.factors = &products->factors[first_row * products->factor_step];
  part.rows = &products->rows[(first_row * products->row_step) + first_column];
  part.count = products->count - first_row;
  return part;
}

/**
 * Add the products of the first ROWS_PER_PASS rows with their factors to some sums, in the
 * order of the rows.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param double *sums
 *   The sums.
 * @param size_t width
 *   The number of sums.
 */
static inline void add_pass(const struct dense_products *products, double *sums, size_t width) {
  const double *factors = products->factors;
  double factor_0 = factors[0];
  double factor_1 = factors[products->factor_step];
  double factor_2 = factors[2 * products->factor_step];
  double factor_3 = factors[3 * products->factor_step];
  const double *row_0 = products->rows;
  const double *row_1 = row_0 + products->row_step;
  const double *row_2 = row_1 + products->row_step;
  const double *row_3 = row_2 + products->row_step;
  for (size_t i = 0; i < width; i++) {
    double sum = sums[i];
    sum = sum + (factor_0 * row_0[i]);
    sum = sum + (factor_1 * row_1[i]);
    sum = sum + (factor_2 * row_2[i]);
    sum = sum + (factor_3 * row_3[i]);
    sums[i] = sum;
  }
}

/**
 * Add the products of the first row with its factor to some sums.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param double *sums
 *   The sums.
 * @param size_t width
 *   The number of sums.
 */
static inline void add_row(const struct dense_products *products, double *sums, size_t width) {
  num_add_multiple(products->factors[0], products->rows, sums, width);
}

/**
 * Add the products of all rows with their factors to at most SUMS_PER_BLOCK sums, in the
 * order of the rows. The sums are in an array of this function meanwhile: the compiler
 * knows that nothing overlaps with it, so it can calculate them side by side.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param size_t first_column
 *   The place of the first sum in the rows.
 * @param double *sums
 *   The sums.
 * @param size_t width
 *   The number of sums, at most SUMS_PER_BLOCK.
 */
static inline void add_block(const struct dense_products *products, size_t first_column, double *sums, size_t width) {
  double block[SUMS_PER_BLOCK];

  // A loop, and not num_copy(), which calls memmove(): that takes as long as all the sums
  // of a few rows.
  for (size_t i = 0; i < width; i++) {
    block[i] = sums[i];
  }
  size_t pass_rows = products->count - (products->count % ROWS_PER_PASS);
  for (size_t r = 0; r < pass_rows; r += ROWS_PER_PASS) {
    const struct dense_products pass = find_part(products, r, first_column);
    add_pass(&pass, block, width);
  }

  // The rows that are left, fewer than a pass.
  for (size_t r = pass_rows; r < products->count; r++) {
    const struct dense_products rest = find_part(products, r, first_column);
    add_row(&rest, block, width);
  }
  for (size_t i = 0; i < width; i++) {
    sums[i] = block[i];
  }
}

/** {@inheritdoc} */
void dense_internal_add_products(const struct dense_products *products, double *sums, size_t width) {
  // The whole blocks have a width that the compiler knows, which makes them faster.
  size_t done = 0;
  while ((width - done) >= SUMS_PER_BLOCK) {
    add_block(products, done, &sums[done], SUMS_PER_BLOCK);
    done += SUMS_PER_BLOCK;
  }
  if ((width - done) >= SUMS_PER_HALF_BLOCK) {
    add_block(products, done, &sums[done], SUMS_PER_HALF_BLOCK);
    done += SUMS_PER_HALF_BLOCK;
  }
  if (done < width) {
    add_block(products, done, &sums[done], width - done);
  }
}

/**
 * Tell whether a size_t can hold the size of some rows.
 *
 * @param size_t count
 *   The number of rows, at least 1.
 * @param size_t step
 *   The number of values from one row to the next, at least 1.
 * @param size_t width
 *   The number of values in a row.
 *
 * @return int
 *   1 when it can; otherwise 0.
 */
static int is_size_allowed(size_t count, size_t step, size_t width) {
  // For a few small rows, the division below takes longer than the sums.
  if (count < SMALL_COUNT && step < SMALL_COUNT && width < SMALL_COUNT) {
    return 1;
  }
  return width <= DENSE_MOST_VALUES && count - 1 <= (DENSE_MOST_VALUES - width) / step;
}

/**
 * Tell whether the rows and the factors can be read, and the sums written.
 *
 * @param const struct dense_products *products
 *   The rows and their factors. There is at least one row.
 * @param const double *sums
 *   The sums.
 * @param size_t width
 *   The number of sums.
 *
 * @return int
 *   1 when a size_t can hold each size, and the sums share no memory with the others;
 *   otherwise 0.
 */
static int are_arrays_allowed(const struct dense_products *products, const double *sums, size_t width) {
  if (!is_size_allowed(products->count, products->factor_step, 1)) {
    return 0;
  }
  if (!is_size_allowed(products->count, products->row_step, width)) {
    return 0;
  }
  size_t last_row = products->count - 1;
  size_t sums_size = width * sizeof(double);
  size_t factors_size = ((last_row * products->factor_step) + 1) * sizeof(double);
  if (allocator_blocks_overlap(sums, sums_size, products->factors, factors_size)) {
    return 0;
  }
  size_t rows_size = ((last_row * products->row_step) + width) * sizeof(double);
  return !allocator_blocks_overlap(sums, sums_size, products->rows, rows_size);
}

/** {@inheritdoc} */
int dense_add_products(const struct dense_products *products, double *sums, size_t width) {
  if (products == NULL || sums == NULL) {
    return 1;
  }
  if (products->factors == NULL || products->rows == NULL) {
    return 1;
  }
  if (products->factor_step == 0 || products->row_step == 0) {
    return 1;
  }
  if (products->count == 0) {
    return 0;
  }
  if (!are_arrays_allowed(products, sums, width)) {
    return 1;
  }
  dense_internal_add_products(products, sums, width);
  return 0;
}
