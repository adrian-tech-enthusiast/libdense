/**
 * @file dense.h
 * @brief The fully connected layer of neural networks: its output, and the
 * gradients for training.
 *
 * A program creates a layer, gives it its first weights, and lets rows of values go through it:
 * forward for the output, and backward for the gradients. It changes the weights by them itself.
 *
 * The range of the first weights is formula 1 of Glorot and Bengio. The output
 * and the gradients are formulas 1, 6 and 7 of Rumelhart, Hinton and Williams.
 * Each function names its own.
 *
 * A function that returns a status gives 0 when it did its work, and 1 when it refuses the
 * call: a pointer is NULL where one is needed, a number of rows is below 1 or so large that a
 * size_t can't hold the size of an array, or an array that the call writes shares memory with
 * another array of the call or with the layer. It writes nothing then. Two functions differ:
 * dense_layer_init() writes zeros when it refuses its generator, and for dense_add_products()
 * a count of 0 is no mistake, but no work, and a step of 0 is refused.
 *
 * Several threads can use one layer at the same time, each with its own arrays, as long as
 * nobody calls dense_layer_init() or writes a weight: the passes only read the layer.
 * dense_add_products() keeps nothing.
 *
 * NaN and the infinities go through the passes by the rules of the numbers, and the status is
 * 0. A weight of 0 and an input of infinity give NaN. So a program that has to notice them
 * looks at the results.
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
 * A dense (fully connected) layer.
 *
 * It maps a vector of in_features values to a vector of out_features values:
 *
 * Formula: y = W * x + b
 *
 * where W is the out_features x in_features weight matrix stored row-major
 * (weights[j * in_features + i] is the weight from input i to output j), x is
 * the input vector, b the bias vector and y the output vector.
 *
 * The layer owns its weights and its bias, and dense_layer_destroy() frees both.
 * dense_layer_weights() and dense_layer_bias() give the way to their values, and
 * dense_layer_in_features() and dense_layer_out_features() the shape. What else a layer
 * holds is the library's own.
 */
struct dense_layer;

/**
 * A generator of random numbers, for dense_layer_init(): each call gives the next number, in [0, 1).
 *
 * @param void *state
 *   The state of the generator, which the program owns.
 *
 * @return double
 *   The number.
 */
typedef double (*dense_uniform_function)(void *state);

/**
 * Create a new dense layer with the given shape.
 *
 * The weights and the bias are zero-filled; dense_layer_init() draws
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
 * @see dense_layer_init()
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
 * The generator is the caller's: uniform gives a value in [0, 1), and state is
 * passed back to it unchanged (NULL allowed).
 * The library keeps no global state.
 *
 * Another number, such as 1 or NaN, would give weights outside of the range. The call is
 * refused then, and the weights and the bias are all 0, as dense_layer_create() made them.
 *
 * @param struct dense_layer *layer
 *   The dense layer to initialize.
 * @param dense_uniform_function uniform
 *   The caller's generator: a value in [0, 1).
 * @param void *state
 *   The caller's generator state, passed back unchanged.
 *
 * @return int
 *   0 on success; 1 for a NULL layer or generator, and for a number of the generator that
 *   isn't in [0, 1).
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot and Bengio, 2010, formula 1.
 */
int dense_layer_init(struct dense_layer *layer, dense_uniform_function uniform, void *state);

/**
 * Do the forward pass for one row: y = W * x + b.
 *
 * Formula: y_j = b_j + sum_i W[j * in_features + i] * x_i
 *
 * This is formula 1 of Rumelhart, Hinton and Williams. The bias is there the
 * weight of an extra input that is always 1. Their formula 2, which each output
 * then goes through, is not part of this layer.
 *
 * For several rows, one call of dense_layer_forward_rows() is faster than a call for each.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector, in_features values.
 * @param double *output
 *   The output buffer, out_features values; overwritten. It isn't the input's array.
 *
 * @return int
 *   0 on success; 1 when the call is refused, for a reason at the top of this file.
 *
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, Hinton and Williams, 1986, formula 1.
 */
int dense_layer_forward(const struct dense_layer *layer, const double *input, double *output);

/**
 * The arrays of a backward pass over some rows, each of them row-major. None that is written
 * shares memory with another one.
 *
 * - **What goes in:** input and d_output.
 * - **What comes out:** d_input, d_weight and d_bias. The pass overwrites them, so nobody
 *   needs to set them to 0. The caller adds them up across calls.
 */
struct dense_backward_pass {

  /**
   * In: the input that the forward pass had, rows x in_features.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * In: the gradient of the loss with respect to the output, rows x out_features.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * Out: the gradient of the input, rows x in_features. NULL skips it: the first layer of a
   * network has nobody who needs it.
   *
   * @var double *d_input.
   */
  double *d_input;

  /**
   * Out: the gradient of the weights, out_features x in_features. NULL is refused, because
   * a layer whose gradient was forgotten would never learn.
   *
   * @var double *d_weight.
   */
  double *d_weight;

  /**
   * Out: the gradient of the bias, out_features values. NULL is refused for the same reason.
   *
   * @var double *d_bias.
   */
  double *d_bias;
};

/**
 * Do the backward pass for one row: give the gradients of y = W * x + b.
 *
 * Given the gradient of the loss L with respect to the output, d_output, it writes:
 *
 * Formula: d_bias_j = d_output_j
 * Formula: d_weight[j * in_features + i] = d_output_j * input_i
 * Formula: d_input_i = sum_j W[j * in_features + i] * d_output_j
 *
 * The weights' gradient is formula 6 of Rumelhart, Hinton and Williams, and the
 * input's is formula 7. The bias has formula 6 with an input of 1.
 *
 * It is dense_layer_backward_rows() for one row, with the same results: each gradient is a
 * sum that starts at 0.0, so none is -0.0. For several rows, one call of
 * dense_layer_backward_rows() is faster than a call for each, and it adds the gradients up.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The arrays, for one row.
 *
 * @return int
 *   0 on success; 1 when the call is refused, for a reason at the top of this file.
 *
 * @see dense_layer_forward()
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, Hinton and Williams, 1986, formulas 6 and 7.
 */
int dense_layer_backward(const struct dense_layer *layer, const struct dense_backward_pass *pass);

/**
 * Do the forward pass for every row of a block.
 *
 * Each row's input vector goes through the layer as in dense_layer_forward(), with the same
 * results:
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
 *   The output block, rows x out_features, row-major; overwritten. It shares no memory with
 *   the input.
 * @param int rows
 *   The number of rows; must be positive.
 *
 * @return int
 *   0 on success; 1 when the call is refused, for a reason at the top of this file.
 *
 * @see dense_layer_forward()
 */
int dense_layer_forward_rows(const struct dense_layer *layer, const double *input, double *output, int rows);

/**
 * Do the backward pass for every row of a block. The gradients of the weights and of the bias
 * are the sums over the rows, and each row has its own gradient of the input.
 *
 * Formula: d_bias_j = sum_t d_output[t * out_features + j]
 * Formula: d_weight[j * in_features + i] = sum_t d_output[t * out_features + j] * input[t * in_features + i]
 * Formula: d_input[t * in_features + i] = sum_j W[j * in_features + i] * d_output[t * out_features + j]
 *
 * Each sum starts at 0.0 and adds its products one at a time, in the order of the rows or of
 * the outputs.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The arrays, for all rows.
 * @param int rows
 *   The number of rows; must be positive.
 *
 * @return int
 *   0 on success; 1 when the call is refused, for a reason at the top of this file.
 *
 * @see dense_layer_backward()
 */
int dense_layer_backward_rows(const struct dense_layer *layer, const struct dense_backward_pass *pass, int rows);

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
   * The number of values from one factor to the next: 1 when they stand side by side. 0 is
   * refused: a step that was left out would take the first factor for every row.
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
   * The number of values from the start of one row to the start of the next. 0 is refused.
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
 * Without rows, or without sums, there is nothing to add: the call gives 0, and writes nothing.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param double *sums
 *   The sums, width values. They share no memory with the rows or the factors. All the memory
 *   from the first value of the first row to the last value of the last row counts, also what
 *   stands between two rows. The same is true for the factors.
 * @param size_t width
 *   The number of sums.
 *
 * @return int
 *   0 on success; 1 for a NULL argument or a NULL pointer in the struct, for a step of 0, for
 *   more values than a size_t can hold the size of, and for sums that share memory with the
 *   rows or the factors. The sums stay as they are then.
 */
int dense_add_products(const struct dense_products *products, double *sums, size_t width);

/**
 * Give the number of input features of a layer.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 *
 * @return int
 *   The number, at least 1; 0 for a NULL layer.
 */
int dense_layer_in_features(const struct dense_layer *layer);

/**
 * Give the number of output features of a layer.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 *
 * @return int
 *   The number, at least 1; 0 for a NULL layer.
 */
int dense_layer_out_features(const struct dense_layer *layer);

/**
 * Give the weights of a layer, to read and to write them.
 *
 * @param const struct dense_layer *layer
 *   The dense layer. It may be const: the values belong to it, and can be changed all the same.
 *
 * @return double*
 *   The out_features x in_features weights, row-major. They belong to the layer. NULL for a
 *   NULL layer.
 */
double *dense_layer_weights(const struct dense_layer *layer);

/**
 * Give the bias of a layer, to read and to write it.
 *
 * @param const struct dense_layer *layer
 *   The dense layer. It may be const, as for dense_layer_weights().
 *
 * @return double*
 *   The out_features values. They belong to the layer. NULL for a NULL layer.
 */
double *dense_layer_bias(const struct dense_layer *layer);

#endif // DENSE_H
