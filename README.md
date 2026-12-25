# libdense

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libdense/actions/workflows/unit-tests.yml) |

A C library with the fully connected layer of neural networks: the output `y = W x + b` from its
weights and bias, and the gradients of the input, the weights and the bias for training. The
gradients follow the paper on back-propagation by
[Rumelhart, Hinton and Williams (1986)](https://doi.org/10.1038/323533a0).

## Features

- **Known answers and gradient checks:** the tests compare the forward pass with values computed by
  hand, and the backward pass with finite differences.
- **Your own random numbers:** `dense_layer_init()` draws the weights from a function you pass, so
  the library holds no global state, and the same numbers give the same weights.
- **Many rows at once:** `dense_layer_forward_rows()` and `dense_layer_backward_rows()` run the
  layer over each row of a block. The gradients of the weights and the bias are summed over the
  rows, and a NULL input gradient is skipped. Both calculate several sums at once, and each sum still
  adds its products in the order of the formula, so the results don't depend on it.
- **Double precision** throughout.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Xavier Glorot and Yoshua Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (AISTATS, 2010), formula 1 | the range of the first weights, and the bias that starts at 0 | `dense_layer_init()` |
| David E. Rumelhart, Geoffrey E. Hinton and Ronald J. Williams, [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0) (Nature, 1986), formula 1 | the output | `dense_layer_forward()` |
| the same paper, formulas 6 and 7 | the gradients of the weights and of the input | `dense_layer_backward()` |

What is different:

- **The first weights:** Glorot and Bengio call formula 1 a commonly used heuristic. The range that
  they propose instead is formula 16, which other libraries call Glorot or Xavier initialization.
  This library has formula 1.
- **The bias:** in the paper of 1986 it is the weight of an extra input that is always 1. Here it has
  its own place, with the same results.
- **No activation function:** the paper sends each output through one (formula 2). This layer ends
  before that.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v1.0.0) or later | gives the memory, and lets your program replace where it comes from |

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libdense/releases). These commands
install version 2.0.0:

1. Download the library and its header:

   ```bash
   VERSION=v2.0.0
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libdense/releases/download/$VERSION/libdense.so -o /usr/local/lib/libdense.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libdense/$VERSION/include/dense.h -o /usr/local/include/dense.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libdense.so
   ```

To put the library into your program instead, link `libdense.a` from the same release, and
`liballocator.a` after it. To build both yourself, clone the repository and run
`.github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`.

## Usage

### Example

It makes a layer, fills its weights, and runs one row through it:

```c
#include <dense.h>
#include <stdio.h>
#include <stdlib.h>

// The example's uniform source: a small deterministic generator, so the
// example prints the same numbers on every machine.
struct example_state {
  unsigned long long state;
};

/** Give the next number in [0, 1); the same seed gives the same numbers. */
static double example_uniform(void *user_state) {
  struct example_state *state = user_state;
  state->state = state->state * 6364136223846793005ULL + 1442695040888963407ULL;
  double mantissa = (double)(state->state >> 11);
  return mantissa / 9007199254740992.0;
}

int main(void) {
  // A layer with two inputs and two outputs.
  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Failed to create the dense layer.\n");
    return EXIT_FAILURE;
  }

  // Initialize its weights from the example's generator; the bias starts
  // at zero.
  struct example_state state;
  state.state = 42;
  if (dense_layer_init(layer, example_uniform, &state) != 0) {
    fprintf(stderr, "Failed to initialize the dense layer.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // Run one row through the layer: y = W x + b.
  const double input[] = {1.0, 2.0};
  double output[2];
  if (dense_layer_forward(layer, input, output) != 0) {
    fprintf(stderr, "Failed to run the forward pass.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }
  printf("output: %.6f %.6f\n", output[0], output[1]);

  // The layer is no longer needed.
  dense_layer_destroy(layer);
  return EXIT_SUCCESS;
}
```

It prints:

```text
output: -0.680014 0.245556
```

### Compiling

Save an example as `my_program.c`, and link it with both libraries:

```bash
gcc -o my_program my_program.c -ldense -lallocator -lm
```

## API

Each function is described in [`include/dense.h`](include/dense.h).

| Function | What it does |
|---|---|
| `struct dense_layer *dense_layer_create(int in_features, int out_features)` | Creates a layer with the given shape, weights and bias zero-filled; NULL when a dimension is below 1, when the weights are larger than a `size_t` can say, or when the memory is missing. |
| `void dense_layer_destroy(struct dense_layer *layer)` | Frees a layer; NULL does nothing. |
| `int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state)` | Draws the weights uniform in `[-1/sqrt(in_features), 1/sqrt(in_features)]` from the caller's generator and zeroes the bias; 0 on success, 1 on a NULL layer or generator. |
| `int dense_layer_forward(const struct dense_layer *layer, const double *input, double *output)` | The forward pass `y = W x + b`; 0 on success, 1 on a NULL argument. |
| `int dense_layer_backward(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias)` | The gradients of the input, the weights and the bias; 0 on success, 1 on a NULL argument. |
| `int dense_layer_forward_rows(const struct dense_layer *layer, const double *input, double *output, int rows)` | The forward pass over each of the `rows` rows of a row-major block; 0 on success, 1 on a NULL argument or on `rows` below 1. |
| `int dense_layer_backward_rows(const struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, int rows)` | The gradients summed over the rows, each sum starting at 0.0; a NULL `d_input` skips the input gradient; 0 on success, 1 on another NULL argument or on `rows` below 1. |
| `int dense_add_products(const struct dense_products *products, double *sums, size_t width)` | Adds the products of some rows with their factors to a row of `width` sums, in the order of the rows. The struct names the rows, the factors, their steps and their count. 0 on success, 1 on a NULL argument or a NULL pointer in the struct. |
| `double *dense_layer_weights(struct dense_layer *layer)` | The `out_features x in_features` row-major weights; NULL for a NULL layer. |
| `double *dense_layer_bias(struct dense_layer *layer)` | The `out_features` bias values; NULL for a NULL layer. |

The layer's shape and parameters are public: `struct dense_layer` holds `in_features`,
`out_features`, the `out_features x in_features` row-major `weights` and the `bias`. Dependents read
and write the parameter values through the accessors above.

## License

All rights are reserved: nobody may use, copy, change, merge, publish or distribute this library, or
a part of it, without a separate written agreement with the copyright holder. See
[LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
