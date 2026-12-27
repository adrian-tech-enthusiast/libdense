/**
 * @file products.h
 * @brief The sums of products that the forward and the backward pass need: rows of values,
 *   each with its factor, added up column by column.
 *
 * These functions belong to the library alone: the caller has checked the pointers.
 */
#ifndef PRODUCTS_H
#define PRODUCTS_H

#include <stddef.h>
#include "../include/dense.h"

/**
 * The fewest sums side by side for which dense_products_add_unchecked() is faster than plain loops.
 * Narrower layers use the plain loops, with the same results.
 */
#define DENSE_MIN_SUMS 8

/**
 * Add the products of the rows with their factors to the sums, in the order of the rows:
 * dense_add_products() for a caller that has checked the pointers.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param double *sums
 *   The sums.
 * @param size_t width
 *   The number of sums.
 */
void dense_products_add_unchecked(const struct dense_products *products, double *sums, size_t width);

#endif // PRODUCTS_H
