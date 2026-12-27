/**
 * @file test_memory.c
 * @brief The counter behind all memory of the test program.
 */

#include "test_memory.h"

/** {@inheritdoc} */
struct allocator_counter *test_memory_counter(void) {
  static struct allocator_counter counter;
  return &counter;
}

/** {@inheritdoc} */
size_t test_memory_blocks(const void *context) {
  return allocator_counter_blocks(context);
}
