#include "unit_test_generators.h"

/**
 * {@inheritdoc}
 */
void unit_test_generator_init(struct unit_test_generator *generator, const double *values, int value_count) {
  // Store the sequence and start counting from zero.
  generator->values = values;
  generator->value_count = value_count;
  generator->draw_count = 0;
}

/**
 * {@inheritdoc}
 */
double unit_test_stub_uniform(void *state) {
  // Recover the generator the caller passed as state.
  struct unit_test_generator *generator = (struct unit_test_generator *)state;

  // Take the next value of the fixed sequence, wrapping around when it runs
  // out, and count the draw.
  double value = generator->values[generator->draw_count % generator->value_count];
  generator->draw_count = generator->draw_count + 1;
  return value;
}
