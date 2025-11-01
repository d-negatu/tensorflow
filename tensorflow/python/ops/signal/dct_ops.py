# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Discrete Cosine Transform ops."""
import math as _math
from tensorflow.python.framework import dtypes as _dtypes
from tensorflow.python.framework import ops as _ops
from tensorflow.python.framework import smart_cond
from tensorflow.python.framework import tensor_shape
from tensorflow.python.ops import array_ops as _array_ops
from tensorflow.python.ops import math_ops as _math_ops
from tensorflow.python.ops.signal import fft_ops
from tensorflow.python.util import dispatch
from tensorflow.python.util.tf_export import tf_export


def _validate_dct_arguments(input_tensor, dct_type, n, axis, norm):
  """Checks that DCT/IDCT arguments are compatible and well formed."""
  if axis != -1:
    raise NotImplementedError("axis must be -1. Got: %s" % axis)
  if n is not None and n < 1:
    raise ValueError("n should be a positive integer or None")
  if dct_type not in (1, 2, 3, 4):
    raise ValueError("Types I, II, III and IV (I)DCT are supported.")


@tf_export("signal.dct")
@dispatch.add_dispatch_support
def dct(input, type=2, n=None, axis=-1, norm=None):
  """Computes the 1D [Discrete Cosine Transform (DCT)][dct] of `input`.

  Currently only Types I, II and III are supported.
  Type IV is provided for completeness but untested.
  By default, Type II is assumed.

  Note that you must re-index the `dct` dim of the result if the input's `dct`
  dimension is not the last dimension. For example:

  ```python
  signal = tf.random.normal([8, 32, 32])
  result = tf.signal.dct(signal, axis=0)
  # `result` has the same shape as `signal` but with the "signal" dim (dim 0)
  # changed to "dct" (freq). To use this in a context where the DCT dim must
  # be the last dim, call `tf.transpose(result, [1, 2, 0])`.
  ```

  See [this](https://en.wikipedia.org/wiki/Discrete_cosine_transform) for more
  details.

  Args:
    input: A `[..., samples]` `float32`/`float64` `Tensor` containing the input
      to the DCT. (Note that the DCT is real and single-slit.)
    type: The DCT type to perform. Must be among `{1, 2, 3, 4}`. Defaults to `2`.
    n: For future expansion. The length of the transform. Must be `None`.
    axis: For future expansion. The axis that is transformed. Must be `-1`.
    norm: The normalization mode. Must be in the range `[None, 'ortho']`.
      - `None` (the default): normalized DCT-II.
      - `'ortho'`: orthonormal DCT-II.

  Returns:
    A `Tensor` of the same shape as `input` containing the DCT of `input`.

  Raises:
    ValueError: If `type` is not among `{1, 2, 3, 4}`.
    NotImplementedError: If `axis` is not `-1`.

  [dct]:
      https://en.wikipedia.org/wiki/Discrete_cosine_transform#DCT-II
  """
  return _dct_inner(input, type, n, axis, norm)


@tf_export("signal.idct")
@dispatch.add_dispatch_support
def idct(input, type=2, n=None, axis=-1, norm=None):
  """Computes the 1D [Inverse Discrete Cosine Transform (IDCT)][idct] of
  `input`.

  Currently only Types I, II and III are supported.
  Type IV is provided for completeness but untested.
  By default, Type II is assumed.

  Note that you must re-index the `idct` dim of the result if the input's
  `idct` dimension is not the last dimension.

  Args:
    input: A `[..., samples]` `float32`/`float64` `Tensor` containing the input
      to the IDCT.
    type: The IDCT type to perform. Must be among `{1, 2, 3, 4}`. Defaults to
      `2`.
    n: The length of the transform. If specified, must be a positive integer. Defaults to `None`.
    axis: For future expansion. The axis that is transformed. Must be `-1`.
    norm: The normalization mode. Must be in the range `[None, 'ortho']`.
      - `None` (the default): normalized IDCT-II.
      - `'ortho'`: orthonormal IDCT-II.

  Returns:
    A `Tensor` of the same shape as `input` containing the IDCT of `input`.

  Raises:
    ValueError: If `type` is not among `{1, 2, 3, 4}`.
    NotImplementedError: If `axis` is not `-1`.

  [idct]:
      https://en.wikipedia.org/wiki/Discrete_cosine_transform#DCT-II,_ortho
  """
  return _dct_inner(input, type, n, axis, norm)
