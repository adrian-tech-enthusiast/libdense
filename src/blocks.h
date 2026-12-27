/**
 * @file blocks.h
 * @brief The question whether the arrays of a call share memory.
 */
#ifndef BLOCKS_H
#define BLOCKS_H

#include <stddef.h>
#include <stdint.h>

/**
 * The largest number of values that an array can have: a size_t holds its size.
 */
#define DENSE_MOST_VALUES (SIZE_MAX / sizeof(double))

/**
 * An array of a call.
 */
struct dense_block {

  /**
   * The first value. NULL stands for an array that the caller left out: it shares nothing.
   *
   * @var const double *values.
   */
  const double *values;

  /**
   * The number of values. A size_t can hold their size.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * 1 when the call writes the array, and 0 when it only reads it.
   *
   * @var int is_written.
   */
  int is_written;
};

/**
 * Tell whether no array that a call writes shares memory with another one of its arrays. A
 * result would be written over a value that is still needed, or over another result.
 *
 * @param const struct dense_block *blocks
 *   The arrays, first those that the call only reads: each one that it writes is compared
 *   with the ones before it.
 * @param size_t block_count
 *   The number of arrays.
 *
 * @return int
 *   1 when none does; otherwise 0.
 */
int dense_blocks_are_apart(const struct dense_block *blocks, size_t block_count);

#endif // BLOCKS_H
