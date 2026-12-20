package com.ibm.wala.cast.python.ir;

import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;

/** The binary operators of Python's IR that {@link IBinaryOpInstruction.Operator} has none of. */
public enum PythonBinaryOp implements IBinaryOpInstruction.IOperator {

  /** {@code @}, matrix multiplication (wala/ML#1418); see {@link PythonCAstOperator#OP_MATMUL}. */
  MATMUL;

  @Override
  public String toString() {
    return "matmul";
  }
}
