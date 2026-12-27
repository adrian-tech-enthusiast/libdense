/**
 * @file backward.c
 * @brief The backward pass: the gradients of a layer, for one row of inputs and for many.
 */

#include <stddef.h>
#include "../include/dense.h"
#include "products.h"

/**
 * Check whether the backward has a NULL pointer argument: the dense layer,
 * the input, the output gradient, the input gradient, the weight gradient or
 * the bias gradient.
 *
 * @param const struct dense_layer *layer
 *   The dense layer, or NULL.
 * @param const double *input
 *   The input, or NULL.
 * @param const double *d_output
 *   The output gradient, or NULL.
 * @param const double *d_input
 *   The input gradient out-parameter, or NULL.
 * @param const double *d_weight
 *   The weight gradient out-parameter, or NULL.
 * @param const double *d_bias
 *   The bias gradient out-parameter, or NULL.
 *
 * @return int
 *   Returns 0 when every pointer is non-NULL, 1 when any is NULL.
 */
static int dense_backward_has_null_pointer(const struct dense_layer *layer, const double *input, const double *d_output, const double *d_input, const double *d_weight, const double *d_bias) {
  if (layer == NULL || input == NULL || d_output == NULL || d_input == NULL || d_weight == NULL || d_bias == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
int dense_layer_backward(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias) {
  // Validate the pointers.
  if (dense_backward_has_null_pointer(layer, input, d_output, d_input, d_weight, d_bias)) {
    return 1;
  }

  // The bias gradient is the output gradient: the output depends on the bias
  // directly, one value per output feature.
  for (int j = 0; j < layer->out_features; j++) {
    d_bias[j] = d_output[j];
  }

  // The weight gradient is the outer product of the output gradient with the
  // input: d_weight[j][i] = d_output[j] * input[i]. Rumelhart, Hinton and
  // Williams, formula 6.
  for (int j = 0; j < layer->out_features; j++) {
    for (int i = 0; i < layer->in_features; i++) {
      size_t weight_index = (size_t)j * (size_t)layer->in_features + (size_t)i;
      double contribution = d_output[j] * input[i];
      d_weight[weight_index] = contribution;
    }
  }

  // The input gradient gathers the weight columns: d_input[i] is the sum
  // over the outputs of the weight from input i to that output, times the
  // output's gradient. Rumelhart, Hinton and Williams, formula 7.
  for (int i = 0; i < layer->in_features; i++) {
    double sum = 0.0;
    for (int j = 0; j < layer->out_features; j++) {
      size_t weight_index = (size_t)j * (size_t)layer->in_features + (size_t)i;
      double weight = layer->weights[weight_index];
      double contribution = weight * d_output[j];
      sum = sum + contribution;
    }
    d_input[i] = sum;
  }

  // The backward pass is done.
  return 0;
}

/**
 * Check whether the rows backward has a NULL pointer argument: the dense
 * layer, the rows' input, the rows' output gradient, the weight gradient or
 * the bias gradient. The input gradient is not checked: a NULL d_input is
 * allowed and skips the input gradient.
 *
 * @param const struct dense_layer *layer
 *   The dense layer, or NULL.
 * @param const double *input
 *   The rows' input, or NULL.
 * @param const double *d_output
 *   The rows' output gradient, or NULL.
 * @param const double *d_weight
 *   The weight gradient out-parameter, or NULL.
 * @param const double *d_bias
 *   The bias gradient out-parameter, or NULL.
 *
 * @return int
 *   Returns 0 when every pointer is non-NULL, 1 when any is NULL.
 */
static int dense_backward_rows_has_null_pointer(const struct dense_layer *layer, const double *input, const double *d_output, const double *d_weight, const double *d_bias) {
  if (layer == NULL || input == NULL || d_output == NULL || d_weight == NULL || d_bias == NULL) {
    return 1;
  }
  return 0;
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
  if (width < DENSE_MIN_SUMS) {
    for (size_t i = 0; i < width; i++) {
      sums[i] = sum_column(products, i);
    }
    return;
  }
  for (size_t i = 0; i < width; i++) {
    sums[i] = 0.0;
  }
  dense_products_add(products, sums, width);
}

/**
 * Write the gradient of the weights: the sum over the rows of the outer product of the
 * output gradient with the input, row-major like the weights.
 *
 * Formula: d_weight[j * in_features + i] = sum_t d_output[t * out_features + j] * input[t * in_features + i]
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input of the rows, rows x in_features, row-major.
 * @param const double *d_output
 *   The output gradient of the rows, rows x out_features, row-major.
 * @param double *d_weight
 *   The gradient buffer of the weights, out_features x in_features; overwritten.
 * @param int rows
 *   The number of rows; must be positive.
 */
static void write_weight_gradient(const struct dense_layer *layer, const double *input, const double *d_output, double *d_weight, int rows) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  struct dense_products products = {.factor_step = out_features, .rows = input, .row_step = in_features, .count = (size_t)rows};
  for (size_t j = 0; j < out_features; j++) {
    // The gradients of output j, one per row, are the factors of the input's rows.
    products.factors = &d_output[j];
    write_sums(&products, &d_weight[j * in_features], in_features);
  }
}

/**
 * Write the gradient of the bias: the sum over the rows of the output gradient. Each sum
 * starts at 0.0 and adds the rows in order.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *d_output
 *   The output gradient of the rows, rows x out_features, row-major.
 * @param double *d_bias
 *   The gradient buffer of the bias, out_features values; overwritten.
 * @param int rows
 *   The number of rows; must be positive.
 */
static void write_bias_gradient(const struct dense_layer *layer, const double *d_output, double *d_bias, int rows) {
  size_t out_features = (size_t)layer->out_features;
  for (size_t j = 0; j < out_features; j++) {
    d_bias[j] = 0.0;
  }
  for (size_t t = 0; t < (size_t)rows; t++) {
    const double *row = &d_output[t * out_features];
    for (size_t j = 0; j < out_features; j++) {
      d_bias[j] = d_bias[j] + row[j];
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
 * @param const double *d_output
 *   The output gradient of the rows, rows x out_features, row-major.
 * @param double *d_input
 *   The input gradient buffer, rows x in_features; overwritten.
 * @param int rows
 *   The number of rows; must be positive.
 */
static void write_input_gradient(const struct dense_layer *layer, const double *d_output, double *d_input, int rows) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  struct dense_products products = {.factor_step = 1, .rows = layer->weights, .row_step = in_features, .count = out_features};
  for (size_t t = 0; t < (size_t)rows; t++) {
    // The row's output gradients are the factors of the weights' rows, one per output.
    products.factors = &d_output[t * out_features];
    write_sums(&products, &d_input[t * in_features], in_features);
  }
}

/** {@inheritdoc} */
int dense_layer_backward_rows(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, int rows) {
  if (dense_backward_rows_has_null_pointer(layer, input, d_output, d_weight, d_bias)) {
    return 1;
  }
  if (rows < 1) {
    return 1;
  }
  write_weight_gradient(layer, input, d_output, d_weight, rows);
  write_bias_gradient(layer, d_output, d_bias, rows);
  // A layer whose input is the data needs no gradient of it.
  if (d_input != NULL) {
    write_input_gradient(layer, d_output, d_input, rows);
  }
  return 0;
}
