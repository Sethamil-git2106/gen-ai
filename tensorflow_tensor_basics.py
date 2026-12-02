"""TensorFlow basics: tensors, operations, variables, and tf.function."""

import numpy as np
import tensorflow as tf


def main():
    # 1. Import TensorFlow and check its version.
    print("TensorFlow Version:", tf.__version__)

    # 2. Create tensors with different ranks and data types.
    scalar = tf.constant(5)
    print("Scalar Tensor:", scalar)

    vector = tf.constant([1, 2, 3, 4])
    print("Vector Tensor:", vector)

    matrix = tf.constant([[1, 2], [3, 4]])
    print("Matrix Tensor:", matrix)

    float_tensor = tf.constant([1, 2, 3], dtype=tf.float32)
    print("Float Tensor:", float_tensor)

    # 3. Inspect tensor attributes.
    x = tf.constant([[10, 20], [30, 40]])
    print("Shape:", x.shape)
    print("Data Type:", x.dtype)
    print("Rank (Dimensions):", tf.rank(x).numpy().item())

    # 4. Basic arithmetic operations.
    a = tf.constant([2, 4, 6])
    b = tf.constant([1, 3, 5])
    print("Addition:", tf.add(a, b))
    print("Subtraction:", tf.subtract(a, b))
    print("Multiplication:", tf.multiply(a, b))
    print("Division:", tf.divide(a, b))

    # 5. Matrix operations.
    m1 = tf.constant([[1, 2], [3, 4]])
    m2 = tf.constant([[5, 6], [7, 8]])
    print("Matrix Multiplication:\n", tf.matmul(m1, m2))
    print("Transpose:\n", tf.transpose(m1))

    # 6. Reshape a tensor without changing its values.
    values = tf.constant([1, 2, 3, 4, 5, 6])
    print("Reshaped Tensor:\n", tf.reshape(values, (2, 3)))

    # 7. Convert between NumPy arrays and tensors.
    np_array = np.array([10, 20, 30])
    tensor = tf.convert_to_tensor(np_array)
    print("Tensor:", tensor)
    print("NumPy Array:", tensor.numpy())

    # 8. Create and update a TensorFlow variable.
    variable = tf.Variable([1.0, 2.0, 3.0])
    print("Initial Variable:", variable)
    variable.assign([4.0, 5.0, 6.0])
    print("Updated Variable:", variable)

    # 9. Compile a function with tf.function and call it eagerly.
    @tf.function
    def tensor_add(left, right):
        return left + right

    print("tf.function addition:", tensor_add(tf.constant(10), tf.constant(20)))


if __name__ == "__main__":
    main()
