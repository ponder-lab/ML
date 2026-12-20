package com.ibm.wala.cast.python.ml.types;

import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;

/** Types found in the {@code tf_sparse} library, as modeled in {@code tf_sparse.xml}. */
public class TfSparseTypes extends PythonTypes {

  /** The instance type of {@code tf_sparse.SparseMatrix}, at its run-time module path. */
  public static final TypeReference SPARSE_MATRIX_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltf_sparse/sparse_matrix/SparseMatrix"));

  /** The {@code tf_sparse.SparseMatrix} class object, whose call constructs a matrix. */
  public static final TypeReference SPARSE_MATRIX_CONSTRUCTOR = type("Ltf_sparse/SparseMatrix");

  /** {@code tf_sparse.eye}, an identity matrix. */
  public static final TypeReference EYE = type("Ltf_sparse/eye");

  /** {@code tf_sparse.diags}, a diagonal matrix. */
  public static final TypeReference DIAGS = type("Ltf_sparse/diags");

  /** {@code tf_sparse.concat}, the matrix of its items joined along an axis. */
  public static final TypeReference CONCAT = type("Ltf_sparse/concat");

  /** {@code SparseMatrix.dropout}, a matrix of its receiver's shape. */
  public static final TypeReference DROPOUT = type("Ltf_sparse/sparse_matrix/SparseMatrix/dropout");

  /** {@code SparseMatrix.transpose}, its receiver's transpose (wala/ML#1418). */
  public static final TypeReference TRANSPOSE =
      type("Ltf_sparse/sparse_matrix/SparseMatrix/transpose");

  /** {@code SparseMatrix.to_dense}, the dense tensor of its receiver (wala/ML#1418). */
  public static final TypeReference TO_DENSE =
      type("Ltf_sparse/sparse_matrix/SparseMatrix/to_dense");

  /**
   * {@code SparseMatrix.matmul}, the dense product of a sparse matrix and a dense tensor
   * (wala/ML#1418).
   */
  public static final MethodReference SPARSE_MATRIX_MATMUL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              pythonLoader,
              TypeName.string2TypeName("Ltf_sparse/sparse_matrix/SparseMatrix/matmul")),
          AstMethodReference.fnSelector);

  /**
   * The type of the given name in the Python loader.
   *
   * @param name The type's name.
   * @return The type.
   */
  private static TypeReference type(String name) {
    return TypeReference.findOrCreate(pythonLoader, TypeName.string2TypeName(name));
  }
}
