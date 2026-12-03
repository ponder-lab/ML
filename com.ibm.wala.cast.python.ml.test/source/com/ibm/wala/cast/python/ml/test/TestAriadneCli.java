package com.ibm.wala.cast.python.ml.test;

import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ml.driver.Ariadne;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.Test;

public class TestAriadneCli {

  @Test
  public void reportsDiagnosticForInputFile() throws Exception {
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
          output.toString(StandardCharsets.UTF_8).contains("Cannot reshape"));
    } finally {
      Files.deleteIfExists(input);
    }
  }
}
