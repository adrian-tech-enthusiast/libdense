/**
 * @file blocks.c
 * @brief The question whether the arrays of a call share memory.
 */

#include <stddef.h>
#include <allocator.h>
#include "blocks.h"

/** {@inheritdoc} */
int dense_blocks_are_apart(const struct dense_block *blocks, size_t block_count) {
  for (size_t i = 0; i < block_count; i++) {
    if (blocks[i].is_written == 0) {
      continue;
    }
    size_t size = blocks[i].count * sizeof(double);
    for (size_t k = 0; k < i; k++) {
      size_t earlier_size = blocks[k].count * sizeof(double);
      if (allocator_blocks_overlap(blocks[i].values, size, blocks[k].values, earlier_size)) {
        return 0;
      }
    }
  }
  return 1;
}
