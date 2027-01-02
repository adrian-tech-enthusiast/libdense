/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file status_codes.c
 * @brief The sentence for each answer.
 */

#include "../include/dense_status_codes.h"

/** {@inheritdoc} */
const char* dense_status_text(enum dense_status status) {
  switch (status) {
    case DENSE_OK:
      return "It worked.";
    case DENSE_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, a count is 0, or two arrays share memory.";
    case DENSE_NO_MEMORY:
      return "There is not enough memory.";
    case DENSE_TOO_LARGE:
      return "A count is too large: no array can have so many numbers.";
    case DENSE_CALLBACK_FAILED:
      return "The generator gave a number that isn't 0 or more and less than 1.";
    default:
      return "This number is no status of libdense.";
  }
}
