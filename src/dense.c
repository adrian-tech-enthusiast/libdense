#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator.h>
#include "../include/dense.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libdense needs an int of 32 bits: it counts the features and the rows");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdense needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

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
 * The fewest sums side by side for which add_products() is faster than plain loops. Narrower
 * layers use the plain loops, with the same results.
 */
#define MIN_SUMS SUMS_PER_HALF_BLOCK

/**
 * The size of a block of weights in add_weight_block(): the block is turned, so that the
 * weights of one input stand side by side. It is on the stack, 4 KB.
 */
#define BLOCK_INPUTS 32
#define BLOCK_OUTPUTS SUMS_PER_BLOCK

/**
 * The fewest rows for which add_weight_block() is faster than one row after the other: it
 * turns the weights once for all rows.
 */
#define MIN_BLOCK_ROWS 4

/** {@inheritdoc} */
struct dense_layer *dense_layer_create(int in_features, int out_features) {
  // Validate the dimensions: a layer maps positive-size vectors.
  if (in_features <= 0 || out_features <= 0) {
    return NULL;
  }

  // The weights must fit the address space. The check runs before the
  // product: on a 32-bit size_t, the product could wrap before any check
  // sees it. Both dimensions are positive by now, so the division is safe.
  if ((size_t)in_features > SIZE_MAX / sizeof(double) / (size_t)out_features) {
    return NULL;
  }

  // Allocate the layer object.
  struct dense_layer *layer = allocator_allocate(1, sizeof(*layer));
  if (layer == NULL) {
    return NULL;
  }

  // The number of weight values, row-major.
  size_t weight_count = (size_t)out_features * (size_t)in_features;

  // Allocate the weights and the bias.
  layer->weights = allocator_allocate(weight_count, sizeof(double));
  layer->bias = allocator_allocate((size_t)out_features, sizeof(double));
  if (layer->weights == NULL || layer->bias == NULL) {
    dense_layer_destroy(layer);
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
  allocator_free(layer->weights);
  layer->weights = NULL;
  allocator_free(layer->bias);
  layer->bias = NULL;
  allocator_free(layer);
}

/** {@inheritdoc} */
int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state) {
  // Validate the layer and the caller's generator.
  if (layer == NULL) {
    return 1;
  }
  if (uniform == NULL) {
    return 1;
  }

  // The bound of the uniform draw: one over the square root of the fan-in,
  // the in_features. Glorot and Bengio, formula 1.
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
  // for that feature dotted with the input. Rumelhart, Hinton and Williams,
  // formula 1.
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
int dense_layer_forward(const struct dense_layer *layer, const double *input, double *output) {
  // Validate the pointers.
  if (layer == NULL || input == NULL || output == NULL) {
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
 * Add the products of ROWS_PER_PASS rows with their factors to some sums, in the order of
 * the rows. The caller has checked the pointers.
 *
 * @param const struct dense_products *products
 *   The rows and their factors.
 * @param size_t first_row
 *   The first of the rows.
 * @param size_t first_column
 *   The place of the first sum in the rows.
 * @param double *sums
 *   The sums.
 * @param size_t width
 *   The number of sums.
 */
static inline void add_pass(const struct dense_products *products, size_t first_row, size_t first_column, double *sums, size_t width) {
  const double *factors = &products->factors[first_row * products->factor_step];
  double factor_0 = factors[0];
  double factor_1 = factors[products->factor_step];
  double factor_2 = factors[2 * products->factor_step];
  double factor_3 = factors[3 * products->factor_step];
  const double *row_0 = &products->rows[(first_row * products->row_step) + first_column];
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
  for (size_t i = 0; i < width; i++) {
    block[i] = sums[i];
  }
  size_t pass_rows = products->count - (products->count % ROWS_PER_PASS);
  for (size_t r = 0; r < pass_rows; r += ROWS_PER_PASS) {
    add_pass(products, r, first_column, block, width);
  }

  // The rows that are left, fewer than a pass.
  for (size_t r = pass_rows; r < products->count; r++) {
    double factor = products->factors[r * products->factor_step];
    const double *row = &products->rows[(r * products->row_step) + first_column];
    for (size_t i = 0; i < width; i++) {
      block[i] = block[i] + (factor * row[i]);
    }
  }
  for (size_t i = 0; i < width; i++) {
    sums[i] = block[i];
  }
}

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
static void add_products(const struct dense_products *products, double *sums, size_t width) {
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

/** {@inheritdoc} */
int dense_add_products(const struct dense_products *products, double *sums, size_t width) {
  // Validate the pointers.
  if (products == NULL || sums == NULL) {
    return 1;
  }
  if (products->factors == NULL || products->rows == NULL) {
    return 1;
  }
  add_products(products, sums, width);
  return 0;
}

/**
 * Add one block of the weights to the output of every row. The block is turned first: the
 * weights of one input to all outputs of the block then stand side by side, as
 * add_products() needs them.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input of the rows, rows x in_features.
 * @param double *output
 *   The output of the rows, rows x out_features: the sums so far.
 * @param size_t rows
 *   The number of rows.
 * @param size_t first_input
 *   The block's first input.
 * @param size_t first_output
 *   The block's first output.
 */
static void add_weight_block(const struct dense_layer *layer, const double *input, double *output, size_t rows, size_t first_input, size_t first_output) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  size_t inputs_left = in_features - first_input;
  size_t outputs_left = out_features - first_output;
  size_t input_count = (inputs_left < BLOCK_INPUTS) ? inputs_left : BLOCK_INPUTS;
  size_t output_count = (outputs_left < BLOCK_OUTPUTS) ? outputs_left : BLOCK_OUTPUTS;

  // The turned block, one row per input.
  double block[BLOCK_INPUTS * BLOCK_OUTPUTS];
  for (size_t j = 0; j < output_count; j++) {
    const double *weights = &layer->weights[((first_output + j) * in_features) + first_input];
    for (size_t i = 0; i < input_count; i++) {
      block[(i * output_count) + j] = weights[i];
    }
  }

  // Each row's inputs are the factors of the block's rows.
  for (size_t t = 0; t < rows; t++) {
    const struct dense_products products = {.factors = &input[(t * in_features) + first_input], .factor_step = 1, .rows = block, .row_step = output_count, .count = input_count};
    add_products(&products, &output[(t * out_features) + first_output], output_count);
  }
}

/** {@inheritdoc} */
int dense_layer_forward_rows(const struct dense_layer *layer, const double *input, double *output, int rows) {
  // Validate the pointers and the row count.
  if (layer == NULL || input == NULL || output == NULL) {
    return 1;
  }
  if (rows < 1) {
    return 1;
  }

  // For a few rows or outputs, one row at a time.
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  if ((rows < MIN_BLOCK_ROWS) || (out_features < MIN_SUMS)) {
    for (size_t t = 0; t < (size_t)rows; t++) {
      compute_output_row(layer, &input[t * in_features], &output[t * out_features]);
    }
    return 0;
  }

  // Every sum starts with the bias, and adds the products in the order of the inputs: the
  // blocks of an output come in this order too.
  for (size_t t = 0; t < (size_t)rows; t++) {
    for (size_t j = 0; j < out_features; j++) {
      output[(t * out_features) + j] = layer->bias[j];
    }
  }
  for (size_t j = 0; j < out_features; j += BLOCK_OUTPUTS) {
    for (size_t i = 0; i < in_features; i += BLOCK_INPUTS) {
      add_weight_block(layer, input, output, (size_t)rows, i, j);
    }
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
 * Add up the products of two series of values, one after the other, from 0.0 on.
 *
 * @param const double *first
 *   The first value of the first series.
 * @param size_t first_step
 *   The number of values from one value of the first series to the next.
 * @param const double *second
 *   The first value of the second series.
 * @param size_t second_step
 *   The number of values from one value of the second series to the next.
 * @param size_t count
 *   The number of products.
 *
 * @return double
 *   The sum.
 */
static inline double sum_products(const double *first, size_t first_step, const double *second, size_t second_step, size_t count) {
  double sum = 0.0;
  for (size_t k = 0; k < count; k++) {
    double product = first[k * first_step] * second[k * second_step];
    sum = sum + product;
  }
  return sum;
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
static void dense_backward_rows_write_input_gradient(const struct dense_layer *layer, const double *d_output, double *d_input, int rows) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  if (in_features < MIN_SUMS) {
    for (size_t t = 0; t < (size_t)rows; t++) {
      for (size_t i = 0; i < in_features; i++) {
        d_input[(t * in_features) + i] = sum_products(&layer->weights[i], in_features, &d_output[t * out_features], 1, out_features);
      }
    }
    return;
  }

  // Otherwise all sums of a row side by side.
  for (size_t t = 0; t < (size_t)rows; t++) {
    double *sums = &d_input[t * in_features];
    for (size_t i = 0; i < in_features; i++) {
      sums[i] = 0.0;
    }

    // The row's output gradients are the factors of the weights' rows, one per output.
    const struct dense_products products = {.factors = &d_output[t * out_features], .factor_step = 1, .rows = layer->weights, .row_step = in_features, .count = out_features};
    add_products(&products, sums, in_features);
  }
}

/**
 * Write the gradient of the weights: the sum over the rows of the outer product of the
 * output gradient with the input, row-major like the weights. Each sum starts at 0.0 and
 * adds the rows in order, so the caller needn't zero the buffer.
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
static void dense_backward_rows_write_weight_gradient(const struct dense_layer *layer, const double *input, const double *d_output, double *d_weight, int rows) {
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  if (in_features < MIN_SUMS) {
    for (size_t j = 0; j < out_features; j++) {
      for (size_t i = 0; i < in_features; i++) {
        d_weight[(j * in_features) + i] = sum_products(&d_output[j], out_features, &input[i], in_features, (size_t)rows);
      }
    }
    return;
  }

  // Otherwise all sums of an output side by side.
  for (size_t j = 0; j < out_features; j++) {
    double *sums = &d_weight[j * in_features];
    for (size_t i = 0; i < in_features; i++) {
      sums[i] = 0.0;
    }

    // The gradients of output j, one per row, are the factors of the input's rows.
    const struct dense_products products = {.factors = &d_output[j], .factor_step = out_features, .rows = input, .row_step = in_features, .count = (size_t)rows};
    add_products(&products, sums, in_features);
  }
}

/** {@inheritdoc} */
int dense_layer_backward_rows(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, int rows) {
  // Validate the pointers and the row count.
  if (dense_backward_rows_has_null_pointer(layer, input, d_output, d_weight, d_bias)) {
    return 1;
  }
  if (rows < 1) {
    return 1;
  }

  // The weight gradient.
  dense_backward_rows_write_weight_gradient(layer, input, d_output, d_weight, rows);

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
    return NULL;
  }
  return layer->weights;
}

/** {@inheritdoc} */
double *dense_layer_bias(struct dense_layer *layer) {
  // Return the storage only for a real layer.
  if (layer == NULL) {
    return NULL;
  }
  return layer->bias;
}
