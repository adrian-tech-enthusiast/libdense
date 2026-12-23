#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "unit_test_callbacks.h"

/** {@inheritdoc} */
int unit_test_value(const char *name, double actual, double expected, double tolerance) {
  printf("%s:\n", name);
  printf("  Expected: %.12f\n", expected);
  printf("  Got:      %.12f\n", actual);
  // Use the caller's tolerance for the floating-point comparison.
  if (fabs(actual - expected) < tolerance) {
    printf("  Result:   Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("  Result:   Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/** {@inheritdoc} */
int unit_test_array(const char *name, const double *actual, const double *expected, int count, double tolerance) {
  // Walk the pairs in order; the first disagreement fails the check.
  for (int i = 0; i < count; i++) {
    double difference = fabs(actual[i] - expected[i]);
    // A difference that is "not a number" isn't below the tolerance either.
    if (!(difference < tolerance)) {
      printf("%s:\n", name);
      printf("  First disagreement at index %d\n", i);
      printf("  Expected: %.12f\n", expected[i]);
      printf("  Got:      %.12f\n", actual[i]);
      printf("  Result:   Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("%s: all %d values within %.1e of expected\n", name, count, tolerance);
  printf("  Result:   Test Passed\n\n");
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int unit_test_identical(const char *name, const double *first, const double *second, int count) {
  // Walk the pairs in order; the first pair that differs fails the check.
  for (int i = 0; i < count; i++) {
    // The bytes are compared: 0.0 == -0.0, although their bytes differ.
    if (memcmp(&first[i], &second[i], sizeof(double)) != 0) {
      printf("%s:\n", name);
      printf("  First difference at index %d\n", i);
      printf("  First:  %.17g\n", first[i]);
      printf("  Second: %.17g\n", second[i]);
      printf("  Result:   Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("%s: all %d values bit-identical\n", name, count);
  printf("  Result:   Test Passed\n\n");
  return EXIT_SUCCESS;
}
