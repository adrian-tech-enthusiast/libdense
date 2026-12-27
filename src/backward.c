/**
 * @file backward.c
 * @brief The backward pass: the gradients of a layer, for one row of inputs and for many.
 *
 * The gradients of the weights and of the input are sums of products. write_sums() chooses how
 * they are calculated, and each way gives the same bits.
 */

#include <stddef.h>
#include <allocator.h>
#include "../include/dense.h"
#include "layer.h"
#include "products.h"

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
 * @param const struct dense_products *products
 *   The row and its factor.
 * @param double *sums
 *   The place for the products.
 * @param size_t width
 *   The number of products.
 */
static inline void write_single_row(const struct dense_products *products, double *sums, size_t width) {
  double factor = products->factors[0];
  for (size_t i = 0; i < width; i++) {
    // A sum starts at 0.0, so a product of -0.0 gives 0.0 here too.
    sums[i] = 0.0 + (factor * products->rows[i]);
  }
}

/**
 * Add up the products of one column, one after the other, from 0.0 on.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param size_t column
 *   The place of the column in the rows.
 *
 * @return double
 *   The sum.
 */
static inline double sum_column(const struct dense_products *products, size_t column) {
  double sum = 0.0;
  for (size_t r = 0; r < products->count; r++) {
    double factor = products->factors[r * products->factor_step];
    double value = products->rows[(r * products->row_step) + column];
    sum = sum + (factor * value);
  }
  return sum;
}

/**
 * Write the sums of the products of the rows with their factors. Each sum starts at 0.0 and
 * adds the rows in order, so the caller needn't set the sums to 0.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param double *sums
 *   The place for the sums.
 * @param size_t width
 *   The number of sums.
 */
static inline void write_sums(const struct dense_products *products, double *sums, size_t width) {
  // The usual case of a program that trains with one row at a time. The way through the blocks
  // would take about twice the time for it.
  if (products->count == 1) {
    write_single_row(products, sums, width);
    return;
  }
  if (width < DENSE_MIN_SUMS) {
    for (size_t i = 0; i < width; i++) {
      sums[i] = sum_column(products, i);
    }
    return;
  }
  for (size_t i = 0; i < width; i++) {
    sums[i] = 0.0;
  }
  dense_internal_add_products(products, sums, width);
}

/**
 * Write the gradient of the weights: the sum over the rows of the outer product of the
 * output gradient with the input, row-major like the weights.
 *
 * Formula: d_weight[j * in_features + i] = sum_t d_output[t * out_features + j] * input[t * in_features + i]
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
  struct dense_products products = {.factor_step = out_features, .rows = pass->input, .row_step = in_features, .count = rows};
  for (size_t j = 0; j < out_features; j++) {
    // The gradients of output j, one per row, are the factors of the input's rows.
    products.factors = &pass->d_output[j];
    write_sums(&products, &pass->d_weight[j * in_features], in_features);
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
  for (size_t j = 0; j < out_features; j++) {
    pass->d_bias[j] = 0.0;
  }
  for (size_t t = 0; t < rows; t++) {
    const double *row = &pass->d_output[t * out_features];
    for (size_t j = 0; j < out_features; j++) {
      pass->d_bias[j] = pass->d_bias[j] + row[j];
    }
  }
}

/**
 * Write the input gradient of every row: each row's input gradient is the
 * weight's column for that input feature, dotted with the row's output
 * gradient.
 *
 * Formula: d_input[t * in_features + i] = sum_j W[j * in_features + i] * d_output[t * out_features + j]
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
  struct dense_products products = {.factor_step = 1, .rows = layer->weights, .row_step = in_features, .count = out_features};
  for (size_t t = 0; t < rows; t++) {
    // The row's output gradients are the factors of the weights' rows, one per output.
    products.factors = &pass->d_output[t * out_features];
    write_sums(&products, &pass->d_input[t * in_features], in_features);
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
