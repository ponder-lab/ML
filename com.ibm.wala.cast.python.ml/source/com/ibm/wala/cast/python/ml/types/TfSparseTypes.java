package com.ibm.wala.cast.python.ml.types;

import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;

/** Types found in the {@code tf_sparse} library, as modeled in {@code tf_sparse.xml}. */
public class TfSparseTypes extends PythonTypes {

  /** The instance type of {@code tf_sparse.SparseMatrix}, at its run-time module path. */
  public static final TypeReference SPARSE_MATRIX_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltf_sparse/sparse_matrix/SparseMatrix"));
}
