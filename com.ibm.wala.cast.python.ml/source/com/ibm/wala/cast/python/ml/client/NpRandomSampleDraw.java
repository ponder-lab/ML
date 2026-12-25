package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * Generator for {@code np.random.random(size)} and its older name {@code
 * np.random.random_sample(size)}, uniform draws over [0, 1). The draw is the one {@link
 * NpRandomSizedDraw} describes, without the two distribution parameters: {@code size} is the only
 * parameter, so it is read at position 0. Omitting it, or passing {@code None}, gives a single
 * Python {@code float}, as for the other sized draws.
 *
 * @see <a href="https://numpy.org/doc/stable/reference/random/generated/numpy.random.random.html">
 *     numpy.random.random()</a>.
 * @see <a href="https://github.com/wala/ML/issues/1561">wala/ML#1561</a>.
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class NpRandomSampleDraw extends NpRandomSizedDraw {

  protected NpRandomSampleDraw(PointsToSetVariable source) {
    super(source);
  }

  protected NpRandomSampleDraw(CGNode node) {
    super(node);
  }

  @Override
  protected int getShapeParameterPosition() {
    return 0;
  }
}
