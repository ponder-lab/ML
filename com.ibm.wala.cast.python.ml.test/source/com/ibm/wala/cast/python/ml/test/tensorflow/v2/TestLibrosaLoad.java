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

  /**
   * With {@code mono} false, a file of several channels gives a waveform of rank 2, channels by
   * samples, and a single-channel file one of rank 1, so both ranks are read.
   */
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
                new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * With {@code mono} false, a single-channel file still gives a waveform of rank 1, which the
   * reading must hold.
   */
  @Test
  public void testMonoFile() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_mono_file.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /** A {@code mono} of zero is false, so both ranks are read. */
  @Test
  public void testMonoZero() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_mono_zero.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /** A {@code mono} given as true mixes several channels down, so only rank 1 is read. */
  @Test
  public void testMonoTrue() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_mono_true.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)))));
  }

  /**
   * A {@code mono} that is an object rather than a constant may be false, so both ranks are read.
   */
  @Test
  public void testMonoObject() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_mono_object.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /** A {@code mono} computed at run time may be false, so both ranks are read. */
  @Test
  public void testMonoComputed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_mono_computed.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * Keywords spread from a dict may supply {@code mono}, so both ranks are read; the {@code dtype}
   * they supply is read through the spread.
   */
  @Test
  public void testSpread() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_spread.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_64, List.of(UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_64, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /** A {@code mono} of one is true, so only rank 1 is read. */
  @Test
  public void testMonoOne() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_librosa_load_mono_one.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE)))));
  }
}
