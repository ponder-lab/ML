package com.ibm.wala.cast.python.ipa.callgraph;

import com.ibm.wala.shrike.shrikeBT.IUnaryOpInstruction;

/**
 * The unary operator an application of a layer's {@code call} through {@code __call__} applies to
 * the input it passes (<a href="https://github.com/wala/ML/issues/1428">wala/ML#1428</a>). The
 * builder reads its result as the input converted by the client's conversion table; see {@link
 * PythonSSAPropagationCallGraphBuilder#setCallInputConversions}.
 */
public enum CallInputOp implements IUnaryOpInstruction.IOperator {
  CONVERT;

  @Override
  public String toString() {
    return "call_input";
  }
}
