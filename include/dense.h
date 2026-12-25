/**
 * @file dense.h
 * @brief The fully connected layer of neural networks: its output, and the
 * gradients for training.
 *
 * The range of the first weights is formula 1 of Glorot and Bengio. The output
 * and the gradients are formulas 1, 6 and 7 of Rumelhart, Hinton and Williams.
 * Each function names its own.
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot, X. and Bengio, Y. (2010). Understanding the difficulty of training
 *   deep feedforward neural networks. Proceedings of Machine Learning Research,
 *   9, 249-256.
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, D. E., Hinton, G. E. and Williams, R. J. (1986). Learning
 *   representations by back-propagating errors. Nature, 323, 533-536.
 */

#ifndef DENSE_H
#define DENSE_H

#include <stddef.h>

/**
 * Dense (fully connected) layer structure definition.
 *
 * A dense layer maps a vector of in_features values to a vector of
 * out_features values:
 *
 * Formula: y = W * x + b
 *
 * where W is the out_features x in_features weight matrix stored row-major
 * (weights[j * in_features + i] is the weight from input i to output j), x is
 * the input vector, b the bias vector and y the output vector.
 *
 * The layer owns its weights and bias; dense_layer_destroy releases
 * both. Dependents read and write the parameter values through the
 * dense_layer_weights and dense_layer_bias accessors, never
 * through the fields below, so the storage can change without breaking them.
 */
struct dense_layer {

  /**
   * The number of input features (the input vector's length).
   *
   * @var int in_features.
   */
  int in_features;

  /**
   * The number of output features (the output vector's length).
   *
   * @var int out_features.
   */
  int out_features;

  /**
   * The weights, out_features x in_features, row-major.
   *
   * @var double *weights.
   */
  double *weights;

  /**
   * The bias, one value per output feature.
   *
   * @var double *bias.
   */
  double *bias;
};

/**
 * Create a new dense layer with the given shape.
 *
 * The weights and the bias are zero-filled; dense_layer_init draws
 * the initial values from a generator.
 *
 * @param int in_features
 *   The number of input features.
 * @param int out_features
 *   The number of output features.
 *
 * @return struct dense_layer*
 *   The new dense layer, which dense_layer_destroy() frees. NULL when one of the
 *   dimensions is below 1, when a size_t can't hold the size of the weights, or
 *   when the memory is missing.
 *
 * @see dense_layer_init
 */
struct dense_layer *dense_layer_create(int in_features, int out_features);

/**
 * Free the memory associated to a dense layer.
 *
 * NULL-safe: destroying a NULL pointer does nothing.
 *
 * @param struct dense_layer *layer
 *   The dense layer to free; NULL is allowed.
 */
void dense_layer_destroy(struct dense_layer *layer);

/**
 * Initialize the layer's parameters, drawing from the caller's generator.
 *
 * The weights are drawn uniform in [-1/sqrt(fan_in), 1/sqrt(fan_in)], with
 * fan_in the in_features: each draw u of the generator's uniform function
 * (a value in [0, 1)) becomes -bound + u * 2 * bound. The bias is set to
 * zero. Call it again to redraw the weights and reset the bias.
 *
 * This is formula 1 of Glorot and Bengio, which they call a commonly used
 * heuristic. It is not the initialization that they propose, formula 16.
 *
 * The generator is the caller's: double (*uniform)(void *state) returns a
 * value in [0, 1), and state is passed back to it unchanged (NULL allowed).
 * The library keeps no global state.
 *
 * @param struct dense_layer *layer
 *   The dense layer to initialize.
 * @param double (*uniform)(void *state)
 *   The caller's generator: a value in [0, 1).
 * @param void *state
 *   The caller's generator state, passed back unchanged.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL layer or generator).
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot and Bengio, 2010, formula 1.
 */
int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state);

/**
 * Forward pass: y = W * x + b.
 *
 * Formula: y_j = b_j + sum_i W[j * in_features + i] * x_i
 *
 * This is formula 1 of Rumelhart, Hinton and Williams. The bias is there the
 * weight of an extra input that is always 1. Their formula 2, which each output
 * then goes through, is not part of this layer.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector, in_features values.
 * @param double *output
 *   The output buffer, out_features values; overwritten.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument).
 *
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, Hinton and Williams, 1986, formula 1.
 */
int dense_layer_forward(const struct dense_layer *layer, const double *input, double *output);

/**
 * Backward pass: the gradients of y = W * x + b.
 *
 * Given the gradient of the loss L with respect to the output, d_output,
 * this call's gradient contributions are:
 *
 * Formula: d_bias_j = d_output_j
 * Formula: d_weight[j * in_features + i] = d_output_j * input_i
 * Formula: d_input_i = sum_j W[j * in_features + i] * d_output_j
 *
 * The weights' gradient is formula 6 of Rumelhart, Hinton and Williams, and the
 * input's is formula 7. The bias has formula 6 with an input of 1.
 *
 * The gradients are written into the caller-provided buffers (the weight
 * gradient row-major, like the weights themselves); the caller accumulates
 * them across calls. The buffers hold in_features, out_features * in_features
 * and out_features values, and input holds the same input vector the forward
 * pass used.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector of the forward pass, in_features values.
 * @param const double *d_output
 *   The gradient of the loss with respect to the output, out_features values.
 * @param double *d_input
 *   The gradient buffer for the input, in_features values; overwritten.
 * @param double *d_weight
 *   The gradient buffer for the weights, out_features * in_features values;
 *   overwritten.
 * @param double *d_bias
 *   The gradient buffer for the bias, out_features values; overwritten.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument).
 *
 * @see dense_layer_forward
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, Hinton and Williams, 1986, formulas 6 and 7.
 */
int dense_layer_backward(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias);

/**
 * Some rows of values and a factor for each of them: what dense_add_products() adds up.
 *
 * The rows and the factors can be parts of larger blocks, so each has its own step.
 */
struct dense_products {
  /**
   * The factors, one per row.
   *
   * @var const double *factors.
   */
  const double *factors;

  /**
   * The number of values from one factor to the next: 1 when they stand side by side.
   *
   * @var size_t factor_step.
   */
  size_t factor_step;

  /**
   * The first value of the first row.
   *
   * @var const double *rows.
   */
  const double *rows;

  /**
   * The number of values from the start of one row to the start of the next.
   *
   * @var size_t row_step.
   */
  size_t row_step;

  /**
   * The number of rows. With 0 the sums stay as they are.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Add the products of the rows with their factors to a row of sums.
 *
 * Formula: sums[i] = sums[i] + sum_r factors[r * factor_step] * rows[r * row_step + i]
 *
 * Each sum adds its products one at a time, in the order of the rows. So the result is the
 * same, bit for bit, as that of a loop over the rows for one sum after the other. This
 * function calculates the sums side by side, which is several times faster.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param double *sums
 *   The sums, width values. They must not overlap with the rows or the factors.
 * @param size_t width
 *   The number of sums.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument, or a NULL pointer in the struct).
 */
int dense_add_products(const struct dense_products *products, double *sums, size_t width);

/**
 * Forward pass over the rows: the layer applied to every row of a block.
 *
 * The block holds rows rows; each row's input vector goes through the layer
 * like dense_layer_forward:
 *
 * Formula: output[t * out_features + j] = b_j + sum_i W[j * in_features + i] * input[t * in_features + i]
 *
 * The input block is rows x in_features and the output block is
 * rows x out_features, both row-major, the layer's dimensions.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input block of the rows, rows x in_features, row-major.
 * @param double *output
 *   The output block, rows x out_features, row-major; overwritten.
 * @param int rows
 *   The number of rows; must be positive.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument, or a row count
 *   below 1).
 *
 * @see dense_layer_forward
 */
int dense_layer_forward_rows(const struct dense_layer *layer, const double *input, double *output, int rows);

/**
 * Backward pass over the rows: the gradients of a layer applied to every
 * row, like dense_layer_backward summed over the rows.
 *
 * Formula: d_bias_j = sum_t d_output[t * out_features + j]
 * Formula: d_weight[j * in_features + i] = sum_t d_output[t * out_features + j] * input[t * in_features + i]
 * Formula: d_input[t * in_features + i] = sum_j W[j * in_features + i] * d_output[t * out_features + j]
 *
 * The weight and bias gradients overwrite their buffers with the sums over
 * the rows: each sum starts at 0.0 and adds the rows in order, so the caller
 * needn't zero the buffers. The input gradient of each row is written into
 * d_input; a NULL d_input skips the input gradient, for a layer whose input
 * is the data and needs none. The buffers hold rows * in_features,
 * out_features * in_features and out_features values, and input holds the
 * same input block the rows' forward used.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input block of the rows' forward pass, rows x in_features,
 *   row-major.
 * @param const double *d_output
 *   The gradient of the loss with respect to the rows' output, rows x
 *   out_features, row-major.
 * @param double *d_input
 *   The gradient buffer for the input, rows x in_features; overwritten.
 *   NULL skips the input gradient.
 * @param double *d_weight
 *   The gradient buffer for the weights, out_features * in_features values;
 *   overwritten.
 * @param double *d_bias
 *   The gradient buffer for the bias, out_features values; overwritten.
 * @param int rows
 *   The number of rows; must be positive.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument other than d_input,
 *   or a row count below 1).
 *
 * @see dense_layer_backward
 */
int dense_layer_backward_rows(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, int rows);

/**
 * Accessor to the layer's weights.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 *
 * @return double*
 *   The pointer to the out_features x in_features row-major weights;
 *   otherwise NULL.
 */
double *dense_layer_weights(struct dense_layer *layer);

/**
 * Accessor to the layer's bias.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 *
 * @return double*
 *   The pointer to the out_features bias values; otherwise NULL.
 */
double *dense_layer_bias(struct dense_layer *layer);

#endif // DENSE_H
