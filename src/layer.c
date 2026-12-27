/**
 * @file layer.c
 * @brief A layer: its memory, its first weights, and the access to its parameters.
 */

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
 * Tell whether a layer can have this shape: both numbers are positive, and the weights fit
 * the address space.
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
  size_t most_weights = SIZE_MAX / sizeof(double);
  return (size_t)in_features <= most_weights / (size_t)out_features;
}

/**
 * Count the weights of a layer.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 *
 * @return size_t
 *   One weight for each pair of an input and an output.
 */
static size_t count_weights(const struct dense_layer *layer) {
  return (size_t)layer->out_features * (size_t)layer->in_features;
}

/**
 * Allocate an array of zeros.
 *
 * @param size_t count
 *   The number of values.
 *
 * @return double*
 *   The array; NULL when there is no memory for it.
 */
static double *allocate_zeros(size_t count) {
  double *values = allocator_allocate(count, sizeof(double));
  if (values == NULL) {
    return NULL;
  }
  for (size_t i = 0; i < count; i++) {
    values[i] = 0.0;
  }
  return values;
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
  size_t weight_count = count_weights(layer);
  // The parameters are 0, so a layer that nobody initialized computes nothing by accident.
  layer->weights = allocate_zeros(weight_count);
  layer->bias = allocate_zeros((size_t)out_features);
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
 */
static void draw_weights(struct dense_layer *layer, double (*uniform)(void *state), void *state) {
  double bound = 1.0 / sqrt((double)layer->in_features);
  size_t weight_count = count_weights(layer);
  for (size_t i = 0; i < weight_count; i++) {
    double draw = uniform(state);
    layer->weights[i] = -bound + draw * 2.0 * bound;
  }
}

/** {@inheritdoc} */
int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state) {
  if (layer == NULL || uniform == NULL) {
    return 1;
  }
  draw_weights(layer, uniform, state);
  for (int j = 0; j < layer->out_features; j++) {
    layer->bias[j] = 0.0;
  }
  return 0;
}

/** {@inheritdoc} */
double *dense_layer_weights(struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->weights;
}

/** {@inheritdoc} */
double *dense_layer_bias(struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->bias;
}
