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
 * @file backward.c
 * @brief The backward pass: the gradients of a layer, for one row of inputs and for many.
 *
 * The gradients of the weights and of the input are sums of products. way.c chooses how they are
 * calculated, and write_sums() does it.
 */

#include <stddef.h>
#include <allocator.h>
#include <num.h>
#include "../include/dense.h"
#include "layer.h"
#include "way.h"

/**
 * Tell whether a pass has all arrays that it needs. The gradient of the input may be left
 * out, and the one of a parameter not: a field that somebody forgot would be a layer that
 * never learns.
 *
 * @param const struct dense_backward_pass *pass
 *   The arrays of the pass.
 *
 * @return int
 *   1 when it has; otherwise 0.
 */
static int is_pass_complete(const struct dense_backward_pass *pass) {
  if (pass->input == NULL || pass->d_output == NULL) {
    return 0;
  }
  return pass->d_weight != NULL && pass->d_bias != NULL;
}

/**
 * Tell whether no gradient shares memory with what the pass reads, or with another gradient.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The arrays of the pass.
 * @param size_t rows
 *   The number of rows.
 *
 * @return int
 *   1 when none does; otherwise 0.
 */
static int are_gradients_apart(const struct dense_layer *layer, const struct dense_backward_pass *pass, size_t rows) {
  size_t input_size = (size_t)layer->in_features * sizeof(double);
  size_t output_size = (size_t)layer->out_features * sizeof(double);
  size_t weight_size = dense_internal_weight_count(layer) * sizeof(double);

  // A d_input that was left out is NULL, and shares nothing.
  const struct allocator_block blocks[] = {
    {.start = pass->input, .size = rows * input_size, .is_written = 0},
    {.start = pass->d_output, .size = rows * output_size, .is_written = 0},
    {.start = layer->weights, .size = weight_size, .is_written = 0},
    {.start = layer->bias, .size = output_size, .is_written = 0},
    {.start = pass->d_input, .size = rows * input_size, .is_written = 1},
    {.start = pass->d_weight, .size = weight_size, .is_written = 1},
    {.start = pass->d_bias, .size = output_size, .is_written = 1},
  };
  return allocator_blocks_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
}

/**
 * Write the products of a single row with its factor: the sums when there is nothing to add up.
 *
 * num_fill() and num_add_multiple() would do the same. But they write each sum twice, and take up
 * to twice the time.
 *
 * @param const struct num_multiples *multiples
 *   The row and its factor.
 * @param double *sums
 *   The place for the products.
 * @param size_t count
 *   The number of products.
 */
static inline void write_single_products(const struct num_multiples *multiples, double *sums, size_t count) {
  double factor = multiples->factors[0];
  for (size_t i = 0; i < count; i++) {
    // A sum starts at 0.0, so a product of -0.0 gives 0.0 here too.
    sums[i] = 0.0 + (factor * multiples->rows[i]);
  }
}

/**
 * Add up the products of one column, one after the other, from 0.0 on.
 *
 * @param const struct num_multiples *multiples
 *   The rows and their factors.
 * @param size_t column
 *   The place of the column in the rows.
 *
 * @return double
 *   The sum.
 */
static inline double sum_column(const struct num_multiples *multiples, size_t column) {
  double sum = 0.0;
  for (size_t r = 0; r < multiples->row_count; r++) {
    double factor = multiples->factors[r * multiples->factor_step];
    double value = multiples->rows[(r * multiples->row_step) + column];
    sum = sum + (factor * value);
  }
  return sum;
}

/**
 * Write the sums of the products of the rows with their factors. Each sum starts at 0.0 and
 * adds the rows in order, so the caller needn't set the sums to 0.
 *
 * @param enum dense_way way
 *   The way for this number of rows and of sums.
 * @param const struct num_multiples *multiples
 *   The rows and their factors.
 * @param double *sums
 *   The place for the sums.
 * @param size_t count
 *   The number of sums.
 */
static inline void write_sums(enum dense_way way, const struct num_multiples *multiples, double *sums, size_t count) {
  switch (way) {
    case DENSE_WAY_SINGLE_PRODUCTS:
      write_single_products(multiples, sums, count);
      break;
    case DENSE_WAY_SIDE_BY_SIDE:
      num_fill(0.0, sums, count);
      dense_internal_add_side_by_side(multiples, sums, count);
      break;
    case DENSE_WAY_ONE_BY_ONE:
    default:
      for (size_t i = 0; i < count; i++) {
        sums[i] = sum_column(multiples, i);
      }
      break;
  }
}

/**
 * Write the gradient of the weights: the sum over the rows of the outer product of the
 * output gradient with the input, row-major like the weights.
 *
 * Formula: d_weight[j * in_features + i] = sum_t d_output[t * out_features + j] * input[t *
 * in_features + i]
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The arrays of the pass.
 * @param size_t rows
 *   The number of rows.
 */
static void write_weight_gradient(const struct dense_layer *layer, const struct dense_backward_pass *pass, size_t rows) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  const struct dense_sums_shape shape = {.sum_count = in_features, .product_count = rows, .transposed_row_count = 0};
  enum dense_way way = dense_internal_choose_way(&shape);
  struct num_multiples multiples = {.factor_step = out_features, .rows = pass->input, .row_step = in_features, .row_count = rows};
  for (size_t j = 0; j < out_features; j++) {
    // The gradients of output j, one per row, are the factors of the input's rows.
    multiples.factors = &pass->d_output[j];
    write_sums(way, &multiples, &pass->d_weight[j * in_features], in_features);
  }
}

/**
 * Write the gradient of the bias: the sum over the rows of the output gradient. Each sum
 * starts at 0.0 and adds the rows in order.
 *
 * Formula: d_bias[j] = sum_t d_output[t * out_features + j]
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The arrays of the pass.
 * @param size_t rows
 *   The number of rows.
 */
static void write_bias_gradient(const struct dense_layer *layer, const struct dense_backward_pass *pass, size_t rows) {
  size_t out_features = (size_t)layer->out_features;
  num_fill(0.0, pass->d_bias, out_features);
  for (size_t t = 0; t < rows; t++) {
    num_add(pass->d_bias, &pass->d_output[t * out_features], pass->d_bias, out_features);
  }
}

/**
 * Write the input gradient of every row: each row's input gradient is the
 * weight's column for that input feature, dotted with the row's output
 * gradient.
 *
 * Formula: d_input[t * in_features + i] = sum_j W[j * in_features + i] * d_output[t * out_features
 * + j]
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The arrays of the pass.
 * @param size_t rows
 *   The number of rows.
 */
static void write_input_gradient(const struct dense_layer *layer, const struct dense_backward_pass *pass, size_t rows) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  const struct dense_sums_shape shape = {.sum_count = in_features, .product_count = out_features, .transposed_row_count = 0};
  enum dense_way way = dense_internal_choose_way(&shape);
  struct num_multiples multiples = {.factor_step = 1, .rows = layer->weights, .row_step = in_features, .row_count = out_features};
  for (size_t t = 0; t < rows; t++) {
    // The row's output gradients are the factors of the weights' rows, one per output.
    multiples.factors = &pass->d_output[t * out_features];
    write_sums(way, &multiples, &pass->d_input[t * in_features], in_features);
  }
}

/** {@inheritdoc} */
int dense_layer_backward_rows(const struct dense_layer *layer, const struct dense_backward_pass *pass, int rows) {
  if (layer == NULL || pass == NULL) {
    return 1;
  }
  if (!is_pass_complete(pass) || !dense_internal_can_take_rows(layer, rows)) {
    return 1;
  }
  if (!are_gradients_apart(layer, pass, (size_t)rows)) {
    return 1;
  }
  write_weight_gradient(layer, pass, (size_t)rows);
  write_bias_gradient(layer, pass, (size_t)rows);
  if (pass->d_input != NULL) {
    write_input_gradient(layer, pass, (size_t)rows);
  }
  return 0;
}

/** {@inheritdoc} */
int dense_layer_backward(const struct dense_layer *layer, const struct dense_backward_pass *pass) {
  return dense_layer_backward_rows(layer, pass, 1);
}
