/**
 * @file layer.c
 * @brief A layer: its memory, its first weights, and the access to its parameters.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <allocator.h>
#include "../include/dense.h"
#include "blocks.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libdense needs an int of 32 bits: it counts the features and the rows");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdense needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * Tell whether a layer can have this shape: both numbers are positive, and a size_t can hold
 * the size of the weights.
 *
 * @param int in_features
 *   The number of input features.
 * @param int out_features
 *   The number of output features.
 *
 * @return int
 *   1 when it can; otherwise 0.
 */
static int is_shape_allowed(int in_features, int out_features) {
  if (in_features <= 0 || out_features <= 0) {
    return 0;
  }
  // It divides, because with a size_t of 32 bits the product could wrap around.
  return (size_t)in_features <= DENSE_MOST_VALUES / (size_t)out_features;
}

/** {@inheritdoc} */
size_t dense_layer_weight_count(const struct dense_layer *layer) {
  return (size_t)layer->out_features * (size_t)layer->in_features;
}

/** {@inheritdoc} */
struct dense_layer *dense_layer_create(int in_features, int out_features) {
  if (!is_shape_allowed(in_features, out_features)) {
    return NULL;
  }
  struct dense_layer *layer = allocator_allocate(1, sizeof(*layer));
  if (layer == NULL) {
    return NULL;
  }
  layer->in_features = in_features;
  layer->out_features = out_features;
  int longest_row = (in_features > out_features) ? in_features : out_features;
  layer->most_rows = DENSE_MOST_VALUES / (size_t)longest_row;
  size_t weight_count = dense_layer_weight_count(layer);
  // The parameters are 0, so a layer that nobody initialized computes nothing by accident.
  layer->weights = allocator_allocate_zeroed(weight_count, sizeof(double));
  layer->bias = allocator_allocate_zeroed((size_t)out_features, sizeof(double));
  if (layer->weights == NULL || layer->bias == NULL) {
    dense_layer_destroy(layer);
    return NULL;
  }
  return layer;
}

/** {@inheritdoc} */
void dense_layer_destroy(struct dense_layer *layer) {
  if (layer == NULL) {
    return;
  }
  allocator_free(layer->weights);
  allocator_free(layer->bias);
  allocator_free(layer);
}

/**
 * Draw every weight uniform in [-bound, bound], where bound is one over the square root of
 * the fan-in, the number of input features: Glorot and Bengio, formula 1.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param double (*uniform)(void *state)
 *   The caller's generator, with numbers in [0, 1).
 * @param void *state
 *   What the generator gets.
 *
 * @return int
 *   0 when every weight is drawn; 1 when the generator gives another number. The weights
 *   before it are drawn then.
 */
static int draw_weights(struct dense_layer *layer, double (*uniform)(void *state), void *state) {
  double bound = 1.0 / sqrt((double)layer->in_features);
  size_t weight_count = dense_layer_weight_count(layer);
  for (size_t i = 0; i < weight_count; i++) {
    double draw = uniform(state);
    // It asks what is right, so NaN is refused too.
    int is_draw_allowed = draw >= 0.0 && draw < 1.0;
    if (is_draw_allowed == 0) {
      return 1;
    }
    layer->weights[i] = -bound + draw * 2.0 * bound;
  }
  return 0;
}

/**
 * Set some values to 0.
 *
 * @param double *values
 *   The values.
 * @param size_t count
 *   The number of values.
 */
static void set_to_zero(double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] = 0.0;
  }
}

/** {@inheritdoc} */
int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state) {
  if (layer == NULL || uniform == NULL) {
    return 1;
  }
  set_to_zero(layer->bias, (size_t)layer->out_features);
  int status = draw_weights(layer, uniform, state);
  if (status != 0) {
    // No layer is left with a part of its weights drawn.
    size_t weight_count = dense_layer_weight_count(layer);
    set_to_zero(layer->weights, weight_count);
  }
  return status;
}

/** {@inheritdoc} */
int dense_layer_in_features(const struct dense_layer *layer) {
  return (layer == NULL) ? 0 : layer->in_features;
}

/** {@inheritdoc} */
int dense_layer_out_features(const struct dense_layer *layer) {
  return (layer == NULL) ? 0 : layer->out_features;
}

/** {@inheritdoc} */
double *dense_layer_weights(struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->weights;
}

/** {@inheritdoc} */
double *dense_layer_bias(struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->bias;
}

/** {@inheritdoc} */
int dense_layer_takes_rows(const struct dense_layer *layer, int rows) {
  return rows >= 1 && (size_t)rows <= layer->most_rows;
}
