package com.ibm.wala.cast.python.ml.test;

import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ml.driver.Ariadne;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.Test;

/**
 * Tests the CLI file-mode regression in <a
 * href="https://github.com/wala/ML/issues/975">wala/ML#975</a>.
 */
public class TestAriadneCli {

  /** Checks that analyzing a Python file reports the expected reshape diagnostic. */
  @Test
  public void testFileMode() throws Exception {
    Path input = Files.createTempFile("ariadne-cli-", ".py");
    try {
      Files.writeString(
          input,
          "import tensorflow as tf\n\n"
              + "tensor = tf.ones([2, 3])\n"
              + "result = tf.reshape(tensor, [4, 2])\n");

      ByteArrayOutputStream output = new ByteArrayOutputStream();
      PrintStream originalOut = System.out;
      try (PrintStream capturedOut = new PrintStream(output, true, StandardCharsets.UTF_8)) {
        System.setOut(capturedOut);
        try {
          Ariadne.main(
              new String[] {"--format", "pretty", "--related", "0", "--", input.toString()});
        } finally {
          System.setOut(originalOut);
        }
      }

      assertTrue(
          "Expected a reshape diagnostic, got: " + output,
          output
              .toString(StandardCharsets.UTF_8)
              .contains("Cannot reshape float32[2][3] to float32[4][2]"));
    } finally {
      Files.deleteIfExists(input);
    }
  }
}
