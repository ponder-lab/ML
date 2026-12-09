package com.ibm.wala.cast.python.ml.types;

import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;

/** Types found in the {@code librosa} library, as modeled in {@code librosa.xml}. */
public class LibrosaTypes extends PythonTypes {

  /**
   * The waveform slot of {@code librosa.load}'s result (wala/ML#1434).
   *
   * @see <a href="https://librosa.org/doc/0.10.1/generated/librosa.load.html">librosa.load</a>
   */
  public static final MethodReference WAVEFORM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(pythonLoader, TypeName.string2TypeName("Llibrosa/waveform")),
          AstMethodReference.fnSelector);
}
