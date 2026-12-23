#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../include/dense.h"

/** {@inheritdoc} */
struct dense_layer *dense_layer_create(int in_features, int out_features) {
  // Validate the dimensions: a layer maps positive-size vectors.
  if (in_features <= 0 || out_features <= 0) {
    fprintf(stderr, "Error: dense layer dimensions must be positive, got in_features %d and out_features %d.\n", in_features, out_features);
    return NULL;
  }

  // The weights must fit the address space. The check runs before the
  // product: on a 32-bit size_t, the product could wrap before any check
  // sees it. Both dimensions are positive by now, so the division is safe.
  if ((size_t)in_features > SIZE_MAX / sizeof(double) / (size_t)out_features) {
    fprintf(stderr, "Error: the dense layer would need more memory than addressable.\n");
    return NULL;
  }

  // Allocate the layer object.
  struct dense_layer *layer = malloc(sizeof(struct dense_layer));
  if (layer == NULL) {
    fprintf(stderr, "Error: could not allocate the dense layer.\n");
    return NULL;
  }

  // The number of weight values, row-major.
  size_t weight_count = (size_t)out_features * (size_t)in_features;

  // Allocate the weights and the bias.
  layer->weights = malloc(weight_count * sizeof(double));
  layer->bias = malloc((size_t)out_features * sizeof(double));
  if (layer->weights == NULL || layer->bias == NULL) {
    fprintf(stderr, "Error: could not allocate the dense layer's weights or bias.\n");
    free(layer->weights);
    free(layer->bias);
    free(layer);
    return NULL;
  }

  // Init layer object properties: the dimensions, and the zero-filled
  // storage, so a layer created and not initialized computes nothing by
  // accident.
  layer->in_features = in_features;
  layer->out_features = out_features;
  for (size_t i = 0; i < weight_count; i++) {
    layer->weights[i] = 0.0;
  }
  for (int j = 0; j < out_features; j++) {
    layer->bias[j] = 0.0;
  }

  // The layer is ready.
  return layer;
}

/** {@inheritdoc} */
void dense_layer_destroy(struct dense_layer *layer) {
  // Nothing to free for a NULL pointer.
  if (layer == NULL) {
    return;
  }

  // Free the children first, then the struct itself.
  free(layer->weights);
  layer->weights = NULL;
  free(layer->bias);
  layer->bias = NULL;
  free(layer);
}

/** {@inheritdoc} */
int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state) {
  // Validate the layer and the caller's generator.
  if (layer == NULL) {
    fprintf(stderr, "Error: dense layer pointer is NULL in dense_layer_init().\n");
    return 1;
  }
  if (uniform == NULL) {
    fprintf(stderr, "Error: generator pointer is NULL in dense_layer_init().\n");
    return 1;
  }

  // The bound of the uniform draw: one over the square root of the fan-in,
  // the in_features.
  double bound = 1.0 / sqrt((double)layer->in_features);

  // Draw every weight uniform in [-bound, bound]: the draw u becomes
  // -bound + u * 2 * bound.
  size_t weight_count = (size_t)layer->out_features * (size_t)layer->in_features;
  for (size_t i = 0; i < weight_count; i++) {
    double draw = uniform(state);
    double weight = -bound + draw * 2.0 * bound;
    layer->weights[i] = weight;
  }

  // The bias starts at zero.
  for (int j = 0; j < layer->out_features; j++) {
    layer->bias[j] = 0.0;
  }

  // The parameters are initialized.
  return 0;
}

/**
 * Compute the output of one row. The caller has checked the pointers.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The row's input, one value per input feature.
 * @param double *output
 *   The row's output, one value per output feature.
 */
static void compute_output_row(const struct dense_layer *layer, const double *input, double *output) {
  // One output value per output feature: the bias, plus the row of weights
  // for that feature dotted with the input.
  for (int j = 0; j < layer->out_features; j++) {
    double sum = layer->bias[j];
    for (int i = 0; i < layer->in_features; i++) {
      // The weight from input i to output j, row-major.
      size_t weight_index = (size_t)j * (size_t)layer->in_features + (size_t)i;
      double weight = layer->weights[weight_index];
      double contribution = weight * input[i];
      sum = sum + contribution;
    }
    output[j] = sum;
  }
}

/** {@inheritdoc} */
int dense_layer_forward(struct dense_layer *layer, const double *input, double *output) {
  // Validate the pointers.
  if (layer == NULL || input == NULL || output == NULL) {
    fprintf(stderr, "Error: a pointer is NULL in dense_layer_forward().\n");
    return 1;
  }

  compute_output_row(layer, input, output);

  // The forward pass is done.
  return 0;
}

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
int dense_layer_backward(struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias) {
  // Validate the pointers.
  if (dense_backward_has_null_pointer(layer, input, d_output, d_input, d_weight, d_bias)) {
    fprintf(stderr, "Error: a pointer is NULL in dense_layer_backward().\n");
    return 1;
  }

  // The bias gradient is the output gradient: the output depends on the bias
  // directly, one value per output feature.
  for (int j = 0; j < layer->out_features; j++) {
    d_bias[j] = d_output[j];
  }

  // The weight gradient is the outer product of the output gradient with the
  // input: d_weight[j][i] = d_output[j] * input[i].
  for (int j = 0; j < layer->out_features; j++) {
    for (int i = 0; i < layer->in_features; i++) {
      size_t weight_index = (size_t)j * (size_t)layer->in_features + (size_t)i;
      double contribution = d_output[j] * input[i];
      d_weight[weight_index] = contribution;
    }
  }

  // The input gradient gathers the weight columns: d_input[i] is the sum
  // over the outputs of the weight from input i to that output, times the
  // output's gradient.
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

/** {@inheritdoc} */
int dense_layer_forward_rows(struct dense_layer *layer, const double *input, double *output, int rows) {
  // Validate the pointers and the row count.
  if (layer == NULL || input == NULL || output == NULL) {
    fprintf(stderr, "Error: a pointer is NULL in dense_layer_forward_rows().\n");
    return 1;
  }
  if (rows < 1) {
    fprintf(stderr, "Error: the block must hold a positive number of rows, got %d, in dense_layer_forward_rows().\n", rows);
    return 1;
  }

  // One row at a time: the layer maps one row's features.
  for (int t = 0; t < rows; t++) {
    size_t input_offset = (size_t)t * (size_t)layer->in_features;
    size_t output_offset = (size_t)t * (size_t)layer->out_features;
    compute_output_row(layer, &input[input_offset], &output[output_offset]);
  }

  // The forward pass is done.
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
 * Write the input gradient of every row: each row's input gradient is the
 * weight's column for that input feature, dotted with the row's output
 * gradient.
 *
 * Formula: d_input[t * in_features + i] = sum_j W[j * in_features + i] * d_output[t * out_features + j]
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *d_output
 *   The output gradient of the rows, rows x out_features, row-major.
 * @param double *d_input
 *   The input gradient buffer, rows x in_features; overwritten.
 * @param int rows
 *   The number of rows; must be positive.
 */
static void dense_backward_rows_write_input_gradient(struct dense_layer *layer, const double *d_output, double *d_input, int rows) {
  for (int t = 0; t < rows; t++) {
    size_t output_row = (size_t)t * (size_t)layer->out_features;
    size_t input_row = (size_t)t * (size_t)layer->in_features;
    for (int i = 0; i < layer->in_features; i++) {
      double sum = 0.0;
      for (int j = 0; j < layer->out_features; j++) {
        // The weight from the input feature i to the output feature j, times
        // that output feature's gradient.
        double weight = layer->weights[(size_t)j * (size_t)layer->in_features + (size_t)i];
        double gradient = d_output[output_row + (size_t)j];
        double product = weight * gradient;
        sum = sum + product;
      }
      d_input[input_row + (size_t)i] = sum;
    }
  }
}

/** {@inheritdoc} */
int dense_layer_backward_rows(struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, int rows) {
  // Validate the pointers and the row count.
  if (dense_backward_rows_has_null_pointer(layer, input, d_output, d_weight, d_bias)) {
    fprintf(stderr, "Error: a pointer is NULL in dense_layer_backward_rows().\n");
    return 1;
  }
  if (rows < 1) {
    fprintf(stderr, "Error: the block must hold a positive number of rows, got %d, in dense_layer_backward_rows().\n", rows);
    return 1;
  }

  // The weight gradient: the sum over the rows of the outer product of the
  // output gradient with the input, row-major like the weight itself. Each
  // sum starts at 0.0 and adds the rows in order, so the caller needn't
  // zero the buffer.
  for (int j = 0; j < layer->out_features; j++) {
    for (int i = 0; i < layer->in_features; i++) {
      double sum = 0.0;
      for (int t = 0; t < rows; t++) {
        size_t output_row = (size_t)t * (size_t)layer->out_features;
        size_t input_row = (size_t)t * (size_t)layer->in_features;
        double gradient = d_output[output_row + (size_t)j];
        double input_value = input[input_row + (size_t)i];
        double product = gradient * input_value;
        sum = sum + product;
      }
      d_weight[(size_t)j * (size_t)layer->in_features + (size_t)i] = sum;
    }
  }

  // The bias gradient: the sum over the rows of the output gradient, each
  // sum starting at 0.0 and adding the rows in order.
  for (int j = 0; j < layer->out_features; j++) {
    double sum = 0.0;
    for (int t = 0; t < rows; t++) {
      double gradient = d_output[(size_t)t * (size_t)layer->out_features + (size_t)j];
      sum = sum + gradient;
    }
    d_bias[j] = sum;
  }

  // The input gradient: the weight's columns, one row at a time. A NULL
  // d_input skips it: a layer whose input is the data needs none.
  if (d_input != NULL) {
    dense_backward_rows_write_input_gradient(layer, d_output, d_input, rows);
  }

  // The backward pass is done.
  return 0;
}

/** {@inheritdoc} */
double *dense_layer_weights(struct dense_layer *layer) {
  // Return the storage only for a real layer.
  if (layer == NULL) {
    fprintf(stderr, "Error: dense layer pointer is NULL in dense_layer_weights().\n");
    return NULL;
  }
  return layer->weights;
}

/** {@inheritdoc} */
double *dense_layer_bias(struct dense_layer *layer) {
  // Return the storage only for a real layer.
  if (layer == NULL) {
    fprintf(stderr, "Error: dense layer pointer is NULL in dense_layer_bias().\n");
    return NULL;
  }
  return layer->bias;
}
