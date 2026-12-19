package com.ibm.wala.cast.python.ir;

import com.ibm.wala.cast.tree.impl.CAstOperator;

/** The operators of Python that the common {@link CAstOperator}s have no counterpart for. */
public class PythonCAstOperator extends CAstOperator {

  /**
   * The matrix multiplication operator, {@code @} (PEP 465), which calls {@code __matmul__} and is
   * no elementwise {@code *} (wala/ML#1418).
   */
  public static final PythonCAstOperator OP_MATMUL = new PythonCAstOperator("@");

  /**
   * An operator.
   *
   * @param op Its source spelling.
   */
  protected PythonCAstOperator(String op) {
    super(op);
  }
}
