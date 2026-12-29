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
  rows. Both calculate several sums at once, and each sum still adds its products in the order of
  the formula. So a row gives the same bits alone and beside others.
- **Several threads** can use one layer at the same time, each with its own arrays, as long as
  nobody changes its weights.
- **Wrong calls are refused:** a call whose result would be written over a value that is still
  needed returns 1 and writes nothing. When the generator of the first weights leaves its range,
  the call returns 1 and all parameters are 0.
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
- **The bias:** in the paper of 1986 it is the weight of an extra input that is always 1. Here it
  has its own place, with the same results.
- **No activation function:** the paper sends each output through one (formula 2). This layer ends
  before that.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [3.2.1](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v3.2.1) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libdense doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.8.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.8.0) or later | has the loops over arrays of numbers, and adds up the products of many rows |

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libdense/releases). These commands
install version 3.1.2:

1. Download the library and its header:

   ```bash
   VERSION=v3.1.2
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libdense/releases/download/$VERSION/libdense.so -o /usr/local/lib/libdense.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libdense/$VERSION/include/dense.h -o /usr/local/include/dense.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libdense.so
   ```

To put the library into your program instead, link `libdense.a` from the same release, and
`liballocator.a` after it:

```bash
gcc -o my_program my_program.c libdense.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. It
compiles with `-ffp-contract=off`, so one row and many rows give the same bits with every
instruction set of a 64-bit x86 machine. Without this option, the last digits can differ.

## Usage

### Example

It makes a layer, draws its weights, and runs one row through it:

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <dense.h>

/**
 * Give the next number in [0, 1). The same start gives the same numbers on every machine.
 */
static double draw_uniform(void *state) {
  uint64_t *place = state;
  *place = (*place * 6364136223846793005U) + 1442695040888963407U;
  uint64_t high_bits = *place >> 11;
  return (double)high_bits / 9007199254740992.0;
}

int main(void) {
  // Two inputs and two outputs.
  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: there is no memory for the layer.\n");
    return EXIT_FAILURE;
  }
  uint64_t state = 42;
  const double input[] = {1.0, 2.0};
  double output[2];
  if (dense_layer_init(layer, draw_uniform, &state) != 0) {
    fprintf(stderr, "Error: the generator gave a number outside of [0, 1).\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }
  if (dense_layer_forward(layer, input, output) != 0) {
    fprintf(stderr, "Error: the layer refused the forward pass.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }
  printf("output: %.6f %.6f\n", output[0], output[1]);
  dense_layer_destroy(layer);
  return EXIT_SUCCESS;
}
```

It prints:

```text
output: -0.680014 0.245556
```

### Training a layer

The layer learns `y = 2 * x0 - x1 + 0.5` from four rows. For each round, the forward pass gives the
outputs, and the backward pass the gradients of the loss, which is half of the squared errors. Each
weight then goes a small step against its gradient. The input is the data, so nobody needs its
gradient: `d_input` is left out, and the backward pass skips it.

```c
#include <stdio.h>
#include <stdlib.h>
#include <dense.h>

/**
 * Do one round with four rows.
 *
 * @param struct dense_layer *layer
 *   The layer, whose weights and bias change.
 * @param const double *input
 *   The input, two values for each row.
 * @param const double *target
 *   The output that each row should give.
 *
 * @return int
 *   0 on success; 1 when the layer refuses a pass.
 */
static int train_once(struct dense_layer *layer, const double *input, const double *target) {
  double output[4];
  double d_output[4];
  double d_weight[2];
  double d_bias[1];
  if (dense_layer_forward_rows(layer, input, output, 4) != 0) {
    return 1;
  }
  for (int i = 0; i < 4; i++) {
    d_output[i] = output[i] - target[i];
  }
  const struct dense_backward_pass pass = {
    .input = input,
    .d_output = d_output,
    .d_weight = d_weight,
    .d_bias = d_bias,
  };
  if (dense_layer_backward_rows(layer, &pass, 4) != 0) {
    return 1;
  }
  double *weights = dense_layer_weights(layer);
  double *bias = dense_layer_bias(layer);
  weights[0] -= 0.1 * d_weight[0];
  weights[1] -= 0.1 * d_weight[1];
  bias[0] -= 0.1 * d_bias[0];
  return 0;
}

int main(void) {
  const double input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
  const double target[] = {0.5, -0.5, 2.5, 1.5};
  struct dense_layer *layer = dense_layer_create(2, 1);
  if (layer == NULL) {
    fprintf(stderr, "Error: there is no memory for the layer.\n");
    return EXIT_FAILURE;
  }
  int status = 0;
  for (int round = 0; round < 500; round++) {
    status += train_once(layer, input, target);
  }
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  printf("y = %.4f * x0 + %.4f * x1 + %.4f\n", weights[0], weights[1], bias[0]);
  dense_layer_destroy(layer);
  return (status == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

It prints:

```text
y = 2.0000 * x0 + -1.0000 * x1 + 0.5000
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
| `struct dense_layer* dense_layer_create(int in_features, int out_features)` | Creates a layer with the given shape, weights and bias zero-filled; NULL when a dimension is below 1, when the weights are larger than a `size_t` can say, or when the memory is missing. |
| `void dense_layer_destroy(struct dense_layer *layer)` | Frees a layer; NULL does nothing. |
| `int dense_layer_init(struct dense_layer *layer, dense_uniform_function uniform, void *state)` | Draws the weights uniform in `[-1/sqrt(in_features), 1/sqrt(in_features)]` from the caller's generator, and sets the bias to 0. It refuses a generator that gives a number outside of `[0, 1)`; all parameters are 0 then. |
| `int dense_layer_forward(const struct dense_layer *layer, const double *input, double *output)` | The forward pass `y = W x + b` for one row. |
| `int dense_layer_forward_rows(const struct dense_layer *layer, const double *input, double *output, int rows)` | The same for each of the `rows` rows of a row-major block. |
| `int dense_layer_backward(const struct dense_layer *layer, const struct dense_backward_pass *pass)` | The gradients of the input, the weights and the bias for one row. |
| `int dense_layer_backward_rows(const struct dense_layer *layer, const struct dense_backward_pass *pass, int rows)` | The same for `rows` rows: the gradients of the weights and the bias are the sums over the rows. |
| `int dense_layer_in_features(const struct dense_layer *layer)`, `int dense_layer_out_features(const struct dense_layer *layer)` | The shape of the layer; 0 for a NULL layer. |
| `double* dense_layer_weights(struct dense_layer *layer)` | The `out_features x in_features` row-major weights, to read and to write; NULL for a NULL layer. |
| `double* dense_layer_bias(struct dense_layer *layer)` | The `out_features` bias values, to read and to write; NULL for a NULL layer. |

A function that returns an `int` status gives 0 when it did its work. It gives 1 and writes
nothing when a pointer is NULL where one is needed, when the number of rows is below 1 or so large
that a `size_t` can't hold the size of an array, or when an array that it writes shares memory
with another array of the call or with the layer. Only `dense_layer_init()` differs: it sets all
parameters to 0 when it refuses a number of the generator.

`struct dense_backward_pass` names the arrays of a backward pass:

| Field | What it is |
|---|---|
| `input`, `d_output` | what goes in: the input of the forward pass, and the gradient of the loss with respect to the output |
| `d_input`, `d_weight`, `d_bias` | what comes out: the gradients of the input, the weights and the bias. Only `d_input` may be `NULL`, and is skipped then |

## How it is built

The library has five parts, one file each in `src/`. Each file calls only those above it in this
table:

| File | Its part |
|---|---|
| `layer.c` | the memory of a layer, and the way to its shape, its weights and its bias |
| `layer_init.c` | the first weights, from the numbers of your generator |
| `way.c` | the choice between the ways to calculate sums of products, for both passes, and the way for many sums side by side. The limits stand in `way.h`, each with its reason |
| `forward.c` | the forward pass: the output |
| `backward.c` | the backward pass: the gradients of the input, the weights and the bias |

This is the way of `dense_layer_forward_rows()`:

1. It asks `layer.c` whether the arrays of so many rows are possible, and liballocator whether the
   output shares memory with the input or the layer.
2. `way.c` chooses. For fewer than 4 rows, or fewer than 8 outputs, it is one output after the
   other, which is mostly faster then.
3. For more, it writes the bias to each row. Then it transposes one block of the weights after the
   other, and `num_add_multiples()` of libnum adds the products of each block to every row.

The backward pass has its values where it needs them, so it transposes nothing. It calculates 8 or
more sums side by side, and fewer one after the other. For a single row there is nothing to add up:
each gradient is one product.

## From version 3 to version 4

The compiler reports both changes. No result has changed.

| Version 3 | Version 4 |
|---|---|
| `dense_add_products(&products, sums, width)`, with `struct dense_products` | `num_add_multiples(&multiples, sums, width)` from libnum 1.8.0, with `struct num_multiples`. It has the same fields, and `row_count` in place of `count` |
| `dense_layer_weights()` and `dense_layer_bias()` take a `const` layer | they take a layer that isn't `const`, because a program can change its weights through the result |

`num_add_multiples()` doesn't check its arguments. What `dense_add_products()` refused is now up to
the program: a missing array, sums that share memory with the rows or the factors, a distance of 0
that somebody forgot to set, and more rows than a `size_t` can hold the size of.

## From version 2 to version 3

The compiler reports each use of a name that is gone, and each call with other arguments.

| Version 2 | Version 3 |
|---|---|
| `dense_layer_backward(layer, input, d_output, d_input, d_weight, d_bias)` | `dense_layer_backward(layer, &pass)`, with `struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};` |
| `dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, rows)` | `dense_layer_backward_rows(layer, &pass, rows)`, with the same struct |
| `layer->in_features`, `layer->out_features` | `dense_layer_in_features(layer)`, `dense_layer_out_features(layer)` |
| `layer->weights`, `layer->bias` | `dense_layer_weights(layer)`, `dense_layer_bias(layer)` |

These calls compile as before, and answer otherwise:

| Call | Version 2 | Version 3 |
|---|---|---|
| a pass, or `dense_add_products()`, that writes an array which shares memory with another one | returned 0, mostly with wrong numbers | returns 1, and writes nothing |
| `dense_add_products()` with sums that stand between two rows or between two factors | returned 0, with the right sums | returns 1, and writes nothing |
| `dense_add_products()` with a step of 0 | took the first row or the first factor again and again | returns 1, and writes nothing |
| `dense_layer_init()` with a generator that gives 1, NaN, or another number outside of `[0, 1)` | wrote what came of it | returns 1, and all parameters are 0 |
| `dense_layer_backward()` with `NULL` for `d_input` | returned 1 | skips this gradient, as `dense_layer_backward_rows()` does |
| `dense_layer_backward()` where a gradient was `-0.0` | gave `-0.0` | gives `0.0`. All other results have the same bits |

**One row at a time takes longer in a small layer,** because each call looks at its arrays first.
Give many rows to one call of `dense_layer_forward_rows()` or `dense_layer_backward_rows()`.

Version 3 needs liballocator 3.2.1 or later.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

This library is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
