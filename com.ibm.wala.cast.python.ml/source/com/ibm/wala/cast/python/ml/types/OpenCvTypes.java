package com.ibm.wala.cast.python.ml.types;

import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;

/** Types found in OpenCV's {@code cv2} module, as modeled in {@code opencv.xml}. */
public class OpenCvTypes extends PythonTypes {

  /**
   * The function {@code cv2.imread}, which reads an image (wala/ML#1478).
   *
   * @see <a href="https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html">imread</a>
   */
  public static final TypeReference IMREAD =
      TypeReference.findOrCreate(pythonLoader, TypeName.string2TypeName("Lcv2/functions/imread"));

  /**
   * The function {@code cv2.cvtColor}, which converts an image's color space (wala/ML#1478).
   *
   * @see <a href="https://docs.opencv.org/4.x/d8/d01/group__imgproc__color__conversions.html">
   *     cvtColor</a>
   */
  public static final TypeReference CVT_COLOR =
      TypeReference.findOrCreate(pythonLoader, TypeName.string2TypeName("Lcv2/functions/cvtColor"));

  /**
   * The function {@code cv2.resize}, which resizes an image (wala/ML#1478).
   *
   * @see <a href="https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html">resize</a>
   */
  public static final TypeReference RESIZE =
      TypeReference.findOrCreate(pythonLoader, TypeName.string2TypeName("Lcv2/functions/resize"));
}
