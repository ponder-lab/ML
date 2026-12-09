package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The waveform {@code librosa.load} reads from an audio file (<a
 * href="https://github.com/wala/ML/issues/1434">wala/ML#1434</a>). Its extents are fixed by the
 * file, so each axis is unresolved.
 */
public class TestLibrosaLoad extends AbstractTensorTest {

  /** By default, a {@code float32} waveform of rank 1. */
  @Test
  public void testDefault() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_default.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)))));
  }

  /** A given {@code dtype} is the waveform's. */
  @Test
  public void testDType() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_dtype.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, List.of(UnresolvedDim.INSTANCE)))));
  }

  /** With {@code mono} false, the waveform is of rank 2, channels by samples. */
  @Test
  public void testChannels() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_channels.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }
}
