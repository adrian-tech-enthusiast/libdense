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
- **Your own random numbers:** `dense_layer_create_drawn()` draws the weights from a function you
  pass, so the library holds no global state, and the same numbers give the same weights.
- **Many rows at once:** each pass takes a block of rows, and a single one is a block of 1. The
  gradients of the weights and the bias are summed over the rows. Both passes calculate several sums
  at once, and each sum still adds its products in the order of the formula. So a row gives the same
  bits alone and beside others.
- **A batch in several calls:** `dense_layer_add_backward()` adds its rows to the gradient that is
  there. The sums have the same bits as in one call.
- **One list for a training:** the layer has the gradient of its weights and of its bias itself, and
  `dense_layer_list_parameters()` lists each array with its name, its gradient and its size. An
  optimizer needs nothing else of the layer.
- **Names in place of an order:** the sizes of a layer and the arrays of a pass stand in structs, so
  no two of them change places without a word.
- **Several threads** can send rows forward through one layer at the same time, each with its own
  arrays. A thread that trains needs a layer of its own, because the backward pass writes the
  gradient into the layer.
- **Wrong calls are refused:** a call whose result would be written over a value that is still
  needed writes nothing, and its status says what is wrong. When the generator of the first weights
  leaves its range, all parameters are 0.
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

You need a C compiler, such as `gcc` or `clang`. These libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.2.2](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.2.2) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |
| [libparameter](https://github.com/adrian-tech-enthusiast/libparameter#installation) | [1.0.1](https://github.com/adrian-tech-enthusiast/libparameter/releases/tag/v1.0.1) or later | makes the list of the parameters, and has the functions for it |
| [libprng](https://github.com/adrian-tech-enthusiast/libprng#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/libprng/releases/tag/v4.0.0) or later | draws the first weights between two limits from the numbers of your generator |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libdense doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.2.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.2.0) or later | has the loops over arrays of numbers, and adds up the products of many rows |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libdense/releases). These commands
install version 5.1.1:

1. Download the library and its two headers:

   ```bash
   VERSION=v5.1.1
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libdense/releases/download/$VERSION/libdense.so.5 -o /usr/local/lib/libdense.so.5
   sudo ln -sf libdense.so.5 /usr/local/lib/libdense.so
   for header in dense dense_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libdense/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libdense.so
   ```

To put the library into your program instead, link `libdense.a` from the same release, and the
libraries that it needs after it:

```bash
gcc -o my_program my_program.c libdense.a libparameter.a libprng.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. It
compiles with `-ffp-contract=off`, so one row and many rows give the same bits with every
instruction set of a 64-bit x86 machine. Without this option, the last digits can differ.

## Usage

### Example

It makes a layer with its first weights, and runs one row through it:

```c
#include <stdio.h>
#include <stdlib.h>
#include <dense.h>
#include <prng.h>

int main(void) {
  const struct dense_shape shape = {.in_features = 2, .out_features = 2};
  struct dense_layer *layer = NULL;
  struct prng prng = prng_start(42);
  enum dense_status status = dense_layer_create_drawn(&shape, prng_uniform, &prng, &layer);
  const double input[] = {1.0, 2.0};
  double output[2];
  const struct dense_forward_pass pass = {.input = input, .output = output, .row_count = 1};
  if (status == DENSE_OK) {
    status = dense_layer_forward(layer, &pass);
  }
  dense_layer_destroy(&layer);
  if (status != DENSE_OK) {
    const char *reason = dense_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  printf("output: %.6f %.6f\n", output[0], output[1]);
  return EXIT_SUCCESS;
}
```

It prints:

```text
output: -0.930802 1.455833
```

### Training a layer

The layer learns `y = 2 * x0 - x1 + 0.5` from four rows. For each round, the forward pass gives the
outputs, and the backward pass the gradients of the loss, which is half of the squared errors. Each
parameter then goes a small step against its gradient: the list of the layer has both, for the
weights and for the bias. The input is the data, so nobody needs its gradient: `d_input` is left
out, and the backward pass skips it.

```c
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <dense.h>
#include <parameter.h>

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
 * @return enum dense_status
 *   DENSE_OK, or what the layer says when it refuses a pass.
 */
static enum dense_status train_once(struct dense_layer *layer, const double *input, const double *target) {
  double output[4];
  const struct dense_forward_pass forward = {.input = input, .output = output, .row_count = 4};
  enum dense_status status = dense_layer_forward(layer, &forward);
  if (status != DENSE_OK) {
    return status;
  }
  double d_output[4];
  for (size_t i = 0; i < 4; i++) {
    d_output[i] = output[i] - target[i];
  }
  const struct dense_backward_pass backward = {.input = input, .d_output = d_output, .row_count = 4};
  status = dense_layer_backward(layer, &backward);
  struct parameter_block blocks[2];
  size_t block_count = dense_layer_list_parameters(layer, blocks, 2);
  for (size_t i = 0; i < block_count; i++) {
    for (size_t j = 0; j < blocks[i].count; j++) {
      blocks[i].values[j] -= 0.1 * blocks[i].gradient[j];
    }
  }
  return status;
}

int main(void) {
  const double input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
  const double target[] = {0.5, -0.5, 2.5, 1.5};
  const struct dense_shape shape = {.in_features = 2, .out_features = 1};
  struct dense_layer *layer = NULL;
  enum dense_status status = dense_layer_create(&shape, &layer);
  for (int round = 0; round < 500 && status == DENSE_OK; round++) {
    status = train_once(layer, input, target);
  }
  if (status != DENSE_OK) {
    const char *reason = dense_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    dense_layer_destroy(&layer);
    return EXIT_FAILURE;
  }
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  printf("y = %.4f * x0 + %.4f * x1 + %.4f\n", weights[0], weights[1], bias[0]);
  dense_layer_destroy(&layer);
  return EXIT_SUCCESS;
}
```

It prints:

```text
y = 2.0000 * x0 + -1.0000 * x1 + 0.5000
```

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -ldense -lparameter -lprng -lallocator -lm
```

### A batch in several calls

`dense_layer_backward()` writes a new gradient, so nobody has to clear the old one. When a batch
comes in several calls, the first rows go through it too. `dense_layer_add_backward()` takes each of
the later ones, and adds them to the gradient. The step against the gradient comes after the last
call.

A program that doesn't know which call is the first lets `dense_layer_add_backward()` take all of
them. Before the batch, it sets the gradient to 0 with `parameter_clear_gradient()` of libparameter,
which takes the list of the layer. Without that, the gradient of the batch before is still there.
The gradient of a new layer is 0 already.

## API

Each function is described in [`include/dense.h`](include/dense.h).

| Function | What it does |
|---|---|
| `enum dense_status dense_layer_create_drawn(const struct dense_shape *shape, prng_uniform_function uniform, void *context, struct dense_layer **layer_out)` | creates a layer with its first weights, which `dense_layer_init()` draws |
| `enum dense_status dense_layer_create(const struct dense_shape *shape, struct dense_layer **layer_out)` | creates a layer whose weights, bias and gradient are 0, for weights that come from somewhere else |
| `void dense_layer_destroy(struct dense_layer **layer)` | frees a layer, and sets your pointer to `NULL` |
| `enum dense_status dense_layer_init(struct dense_layer *layer, prng_uniform_function uniform, void *context)` | draws the weights uniform in `[-1/sqrt(in_features), 1/sqrt(in_features))` from your generator, and sets the bias and the gradient to 0 |
| `enum dense_status dense_layer_reset(struct dense_layer *layer)` | sets the weights, the bias and the gradient to 0, as in a new layer |
| `enum dense_status dense_layer_forward(const struct dense_layer *layer, const struct dense_forward_pass *pass)` | the forward pass `y = W x + b` for each row |
| `enum dense_status dense_layer_backward(struct dense_layer *layer, const struct dense_backward_pass *pass)` | the gradient of the input for each row, and the gradients of the weights and the bias, summed over the rows, which the layer keeps |
| `enum dense_status dense_layer_add_backward(struct dense_layer *layer, const struct dense_backward_pass *pass)` | the same, but the gradients of the weights and the bias are added to those of the calls before |
| `size_t dense_layer_list_parameters(struct dense_layer *layer, struct parameter_block *blocks_out, size_t room)` | lists the two blocks of a layer, `weight` and `bias`, each with its gradient. This is the way to change them |
| `struct dense_shape dense_layer_shape(const struct dense_layer *layer)` | the shape of a layer |
| `const double* dense_layer_weights(const struct dense_layer *layer)` | the weights, to read them: `out_features` rows of `in_features` |
| `const double* dense_layer_bias(const struct dense_layer *layer)` | the bias, to read it: `out_features` values |

The structs give each thing its name:

| Struct | Its fields |
|---|---|
| `struct dense_shape` | `in_features` and `out_features` |
| `struct dense_forward_pass` | `input`, `output` and `row_count` |
| `struct dense_backward_pass` | `input`, `d_output` and `row_count`, and `d_input` for the gradient of the input. Without it, this gradient is skipped |

[`include/dense_status_codes.h`](include/dense_status_codes.h) has every status, and
`dense_status_text()`, which gives the sentence for one:

| Status | When |
|---|---|
| `DENSE_OK` | it is done |
| `DENSE_BAD_ARGUMENT` | a pointer is `NULL`, a count is 0, or an array that is written shares memory with another one of the call or of the layer |
| `DENSE_NO_MEMORY` | there is no memory for a new layer |
| `DENSE_TOO_LARGE` | a count is too large, such as one that went below 0: no array can have so many numbers |
| `DENSE_CALLBACK_FAILED` | the generator gave a number outside of `[0, 1)`; all parameters are 0 then |

## How it is built

The library has five parts, one file each in `src/`. Each file calls only those above it in this
table:

| File | Its part |
|---|---|
| `status_codes.c` | the sentence for each status |
| `layer.c` | the memory of a layer, its first weights from the numbers of your generator, the list of its parameters, and the way to its shape, its weights and its bias |
| `way.c` | the choice between the ways to calculate sums of products, for both passes, and the way for many sums side by side. The limits stand in `way.h`, each with its reason |
| `forward.c` | the forward pass: the output |
| `backward.c` | the backward pass: the gradients of the input, the weights and the bias |

This is the way of `dense_layer_forward()`:

1. It asks `layer.c` whether the arrays of so many rows are possible, and liballocator whether the
   output shares memory with the input or the layer.
2. `way.c` chooses. For fewer than 4 rows, or fewer than 8 outputs, it is one output after the
   other, which is mostly faster then.
3. For more, it writes the bias to each row. Then it transposes one block of the weights after the
   other, and `num_add_multiples()` of libnum adds the products of each block to every row.

The backward pass has its values where it needs them, so it transposes nothing. It calculates 8 or
more sums side by side, and fewer one after the other. For a single row there is nothing to add up:
each gradient is one product. `dense_layer_add_backward()` adds every number of rows side by side.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 4.1.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> libdense by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/libdense

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
