/**
 * @file shared_memory_unit_tests.c
 * @brief The tests of calls whose arrays share memory.
 *
 * An array that a call writes may not share a value with another one: a result would be
 * written over a number that is still needed. All arrays stand in one room here, those of
 * the layer too, so each one can begin inside each other one.
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "shared_memory_unit_tests.h"

/**
 * The shape of the layer, and the number of rows. All are different, so that no size is
 * right by accident.
 */
#define INPUTS 2
#define OUTPUTS 3
#define ROWS 4

/**
 * The most arrays of one call.
 */
#define MOST_ARRAYS 7

/**
 * The values between the starts of two arrays in the room: more than two arrays need when one
 * begins at the last value of the other.
 */
#define PLACE_SIZE 32

/**
 * The number of values in the room.
 */
#define ROOM_SIZE (MOST_ARRAYS * PLACE_SIZE)

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * An array of a call.
 */
struct call_array {

  /**
   * What it is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of its values.
   *
   * @var size_t size.
   */
  size_t size;
};

/**
 * A function, and the arrays of a call.
 */
struct array_call {

  /**
   * The name of the function.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Call the function with its arrays at these places.
   *
   * @var int (*run)(double *const *places).
   */
  int (*run)(double *const *places);

  /**
   * The arrays, first those that the function only reads.
   *
   * @var struct call_array arrays[MOST_ARRAYS].
   */
  struct call_array arrays[MOST_ARRAYS];

  /**
   * The number of arrays.
   *
   * @var size_t array_count.
   */
  size_t array_count;

  /**
   * The first array that the function writes.
   *
   * @var size_t first_written.
   */
  size_t first_written;
};

/**
 * Give a layer whose parameters stand in the room.
 *
 * @param double *weights
 *   The place of the weights.
 * @param double *bias
 *   The place of the bias.
 *
 * @return struct dense_layer
 *   The layer.
 */
static struct dense_layer layer_of(double *weights, double *bias) {
  return (struct dense_layer){.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = ROWS, .weights = weights, .bias = bias};
}

/**
 * Give the arrays of a backward pass.
 *
 * @param double *const *places
 *   The places, in the order of backward_arrays.
 *
 * @return struct dense_backward_pass
 *   The arrays.
 */
static struct dense_backward_pass pass_of(double *const *places) {
  return (struct dense_backward_pass){.input = places[0], .d_output = places[1], .d_input = places[4], .d_weight = places[5], .d_bias = places[6]};
}

/**
 * Run the forward pass for one row.
 *
 * @param double *const *places
 *   The places of the input, the weights, the bias and the output.
 *
 * @return int
 *   What the function returned.
 */
static int run_forward(double *const *places) {
  struct dense_layer layer = layer_of(places[1], places[2]);
  return dense_layer_forward(&layer, places[0], places[3]);
}

/**
 * Run the forward pass for several rows.
 *
 * @param double *const *places
 *   The places of the input, the weights, the bias and the output.
 *
 * @return int
 *   What the function returned.
 */
static int run_forward_rows(double *const *places) {
  struct dense_layer layer = layer_of(places[1], places[2]);
  return dense_layer_forward_rows(&layer, places[0], places[3], ROWS);
}

/**
 * Run the backward pass for one row.
 *
 * @param double *const *places
 *   The places of the input, the output's gradient, the weights, the bias, and the three
 *   gradients.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(double *const *places) {
  struct dense_layer layer = layer_of(places[2], places[3]);
  struct dense_backward_pass pass = pass_of(places);
  return dense_layer_backward(&layer, &pass);
}

/**
 * Run the backward pass for several rows.
 *
 * @param double *const *places
 *   The places of the input, the output's gradient, the weights, the bias, and the three
 *   gradients.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward_rows(double *const *places) {
  struct dense_layer layer = layer_of(places[2], places[3]);
  struct dense_backward_pass pass = pass_of(places);
  return dense_layer_backward_rows(&layer, &pass, ROWS);
}

/**
 * Add the products of 3 rows with 5 values from one to the next, and with 2 from one factor
 * to the next, to 4 sums.
 *
 * @param double *const *places
 *   The places of the factors, the rows and the sums.
 *
 * @return int
 *   What the function returned.
 */
static int run_add_products(double *const *places) {
  const struct dense_products products = {.factors = places[0], .factor_step = 2, .rows = places[1], .row_step = 5, .count = 3};
  return dense_add_products(&products, places[2], 4);
}

/**
 * The calls. The last row and the last factor of dense_add_products() end where their last
 * value stands, and not a whole step behind their start.
 */
static const struct array_call calls[] = {
  {"dense_layer_forward()", run_forward, {{"the input", INPUTS}, {"the weights", OUTPUTS * INPUTS}, {"the bias", OUTPUTS}, {"the output", OUTPUTS}}, 4, 3},
  {"dense_layer_forward_rows()", run_forward_rows, {{"the input", ROWS * INPUTS}, {"the weights", OUTPUTS * INPUTS}, {"the bias", OUTPUTS}, {"the output", ROWS * OUTPUTS}}, 4, 3},
  {"dense_layer_backward()", run_backward, {{"the input", INPUTS}, {"d_output", OUTPUTS}, {"the weights", OUTPUTS * INPUTS}, {"the bias", OUTPUTS}, {"d_input", INPUTS}, {"d_weight", OUTPUTS * INPUTS}, {"d_bias", OUTPUTS}}, 7, 4},
  {"dense_layer_backward_rows()", run_backward_rows, {{"the input", ROWS * INPUTS}, {"d_output", ROWS * OUTPUTS}, {"the weights", OUTPUTS * INPUTS}, {"the bias", OUTPUTS}, {"d_input", ROWS * INPUTS}, {"d_weight", OUTPUTS * INPUTS}, {"d_bias", OUTPUTS}}, 7, 4},
  {"dense_add_products()", run_add_products, {{"the factors", 5}, {"the rows", 14}, {"the sums", 4}}, 3, 2},
};

/**
 * Give each array a place of its own, far from the others, and fill the room.
 *
 * @param double *room
 *   The room, ROOM_SIZE values.
 * @param double **places
 *   The places, MOST_ARRAYS of them.
 */
static void place_apart(double *room, double **places) {
  for (int i = 0; i < ROOM_SIZE; i++) {
    room[i] = 1.0 + (0.25 * i);
  }
  for (size_t i = 0; i < MOST_ARRAYS; i++) {
    places[i] = &room[i * PLACE_SIZE];
  }
}

/**
 * Tell whether a call is refused, and leaves every value as it is.
 *
 * @param const struct array_call *call
 *   The call.
 * @param const double *room
 *   The room, with all arrays.
 * @param double *const *places
 *   The places of the arrays.
 *
 * @return int
 *   1 when it does; otherwise 0.
 */
static int is_refused(const struct array_call *call, const double *room, double *const *places) {
  double before[ROOM_SIZE];
  memcpy(before, room, sizeof(before));
  int status = call->run(places);
  int change_count = 0;
  for (int i = 0; i < ROOM_SIZE; i++) {
    change_count += room[i] != before[i];
  }
  return status == 1 && change_count == 0;
}

/**
 * Check that two arrays of a call can't share memory: with the same start, with the first one
 * at the last value of the second one, and the other way around.
 *
 * @param const struct array_call *call
 *   The call.
 * @param size_t written
 *   An array that the call writes.
 * @param size_t other
 *   An array before it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_pair(const struct array_call *call, size_t written, size_t other) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  place_apart(room, places);
  places[written] = places[other];
  int refused_count = is_refused(call, room, places);
  place_apart(room, places);
  places[written] = &places[other][call->arrays[other].size - 1];
  refused_count += is_refused(call, room, places);
  place_apart(room, places);
  places[other] = &places[written][call->arrays[written].size - 1];
  refused_count += is_refused(call, room, places);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "refuses %s and %s in one place, and with one value in common", call->arrays[written].name, call->arrays[other].name);  // The room is enough for each name.
  return unit_test_report(call->name, refused_count == 3, name);
}

/**
 * Check that two arrays of a call can stand side by side, in both orders.
 *
 * @param const struct array_call *call
 *   The call.
 * @param size_t written
 *   An array that the call writes.
 * @param size_t other
 *   An array before it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_neighbours(const struct array_call *call, size_t written, size_t other) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  place_apart(room, places);
  places[written] = &places[other][call->arrays[other].size];
  int status_behind = call->run(places);
  place_apart(room, places);
  places[other] = &places[written][call->arrays[written].size];
  int status_before = call->run(places);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "takes %s and %s side by side", call->arrays[written].name, call->arrays[other].name);  // The room is enough for each name.
  return unit_test_report(call->name, status_behind == 0 && status_before == 0, name);
}

/**
 * Check a call that reads two arrays at one place: nothing is written there.
 *
 * @param const struct array_call *call
 *   The call.
 *
 * @return int
 *   How many checks failed.
 */
static int check_shared_reading(const struct array_call *call) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  place_apart(room, places);
  places[1] = places[0];
  int status = call->run(places);
  return unit_test_report(call->name, status == 0, "takes one place for two arrays that it only reads");
}

/**
 * Check that dense_add_products() refuses sums between two rows or between two factors: it asks
 * for all the memory from the first value to the last one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_gaps(void) {
  double factors[11];
  double rows[14];
  for (int i = 0; i < 11; i++) {
    factors[i] = 2.0;
  }
  for (int i = 0; i < 14; i++) {
    rows[i] = 3.0;
  }
  const struct dense_products products = {.factors = factors, .factor_step = 10, .rows = rows, .row_step = 10, .count = 2};
  int status = dense_add_products(&products, &rows[4], 4);
  int failure_count = unit_test_report("dense_add_products()", status == 1 && rows[4] == 3.0, "refuses sums that stand between two rows");
  status = dense_add_products(&products, &factors[1], 4);
  return failure_count + unit_test_report("dense_add_products()", status == 1 && factors[1] == 2.0, "refuses sums that stand between two factors");
}

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  int failure_count = check_gaps();
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    const struct array_call *call = &calls[i];
    for (size_t written = call->first_written; written < call->array_count; written++) {
      for (size_t other = 0; other < written; other++) {
        failure_count += check_pair(call, written, other);
        failure_count += check_neighbours(call, written, other);
      }
    }
    failure_count += check_shared_reading(call);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
