package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_5_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.UNKNOWN;
import static com.ibm.wala.cast.python.util.Util.addPytestEntrypoints;
import static java.util.Arrays.asList;
import static org.junit.Assert.assertEquals;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.test.categories.WholeProjectFixtures;
import com.ibm.wala.cast.python.ml.types.NoneType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import org.junit.Test;
import org.junit.experimental.categories.Category;

/**
 * Whole-project corpus-fixture tests (the vendored NLPGNN, gpt-2, MusicTransformer, BiLSTM, and
 * TextCNN subjects), carved as one unit from the {@code TestTensorflow2Model} monolith
 * (wala/ML#635). Kept together deliberately: these are the suite's long pole (the wala/ML#755
 * parallel-split candidate), and their loop-carried expectations are sensitive to JVM test ordering
 * (wala/ML#753). The assertions are verbatim.
 */
@Category(WholeProjectFixtures.class)
public class TestCorpusFixtures extends AbstractTensorTest {

  /**
   * Regression guard for wala/ML#655, the full symptom-A chain in one fixture: the NLPGNN {@code
   * BilstmAttention} model (whose {@code predict} forwards to {@code self(inputs, training)} and
   * whose {@code call} delegates to a user-defined child {@code BiLSTM} layer built from unmodeled
   * sublayers) fed from the {@code TFLoader} {@code FixedLenFeature}/{@code TFRecordDataset}
   * source. The child {@code BiLSTM.call}'s {@code inputs} parameter types to {@code (128,)} int64,
   * flowing the parsed {@code input_ids} field through {@code model.predict(X)} → {@code __call__}
   * → {@code call} → {@code self.bilstm(inputs, training)}. This demonstrates that the symptom-A
   * cases are unit-reproducible via the source pipeline (not the affected file, which carries no
   * call site or source) and that the cause was the source typing, not the {@code __call__}
   * forwarding the issue title hypothesized. Before the {@code FixedLenFeature} fix, {@code inputs}
   * came back non-tensor. Modeling {@code Bidirectional} (wala/ML#840) types the {@code
   * self.bilstm(embed, ...)} result as well, which is what moved the local count from two to three.
   */
  @Test
  public void testBilstmLoaderE2e()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_bilstm_loader_e2e.py",
        "BiLSTM.call",
        1,
        3,
        Map.of(3, Set.of(TensorType.of(INT_64, 128))));
  }

  /**
   * Pins the <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a> {@code BiLSTM.call}
   * row on the vendored subject: the {@code BiLSTM} layer is vendored verbatim from {@code
   * kyzhouhzau/NLPGNN} ({@code nlpgnn/layers/bilstm.py}); only the driver is bespoke. The {@code
   * inputs} parameter (an integer token-ID tensor feeding a Keras {@code Embedding}) recovers
   * {@code (2, 5)} int32 exactly, flowing from the driver's {@code layer(tokens, training=False)}
   * call site through {@code tf.keras.layers.Layer.__call__} dispatch.
   *
   * <p>Modeling {@code Bidirectional} (wala/ML#840) types the {@code self.bilstm(embed, ...)}
   * result as well, which is what moved the local count from two to three. Its member used to lack
   * the temporal axis, reading {@code (2, 8)} where the driver's own runtime assertion pins {@code
   * (2, 5, 8)}: the wrapped {@code LSTM} receives {@code return_sequences} from {@code
   * BiLSTM.__init__}'s default, and the front end bound defaults one slot to the right for a {@code
   * **kwargs}-declaring function (<a href="https://github.com/wala/ML/issues/843">wala/ML#843</a>),
   * so the flag read as its neighbor's {@code False} where the source says {@code True}. With that
   * fixed the member carries the temporal axis. The harness asserts parameter types and a local
   * count rather than a local's type, so the member itself is not pinned here; the mechanism is
   * pinned directly by the {@code testKwargsDefaults*} probes.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBilstmCallVendored()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "bilstm_proj/nlpgnn/__init__.py",
          "bilstm_proj/nlpgnn/layers/__init__.py",
          "bilstm_proj/nlpgnn/layers/bilstm.py",
          "bilstm_proj/tf2_test_bilstm_call.py"
        },
        "nlpgnn/layers/bilstm.py",
        "BiLSTM.call",
        "bilstm_proj",
        1,
        3,
        Map.of(3, Set.of(TENSOR_2_5_INT32)));
  }

  /**
   * Pins the <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a> {@code
   * TextCNN.predict} row on the vendored subject ({@code kyzhouhzau/NLPGNN}, {@code
   * nlpgnn/models/TextCNN.py}, same vendoring as {@link #testTextcnnCall()}): {@code predict}
   * forwards {@code inputs} to the model through {@code self(inputs, training)}. The {@code inputs}
   * parameter recovers {@code (2, 5)} int32 exactly; the second tracked local is the forward
   * result, float32 with ⊤ shape (the chained-layer body, wala/ML#358/wala/ML#530).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTextcnnPredict()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "textcnn_proj/nlpgnn/__init__.py",
          "textcnn_proj/nlpgnn/models/__init__.py",
          "textcnn_proj/nlpgnn/models/TextCNN.py",
          "textcnn_proj/tf2_test_textcnn_predict.py"
        },
        "nlpgnn/models/TextCNN.py",
        "TextCNN.predict",
        "textcnn_proj",
        1,
        2,
        Map.of(3, Set.of(TENSOR_2_5_INT32)));
  }

  /**
   * Whole-project-layout probe for <a href="https://github.com/wala/ML/issues/678">wala/ML#678</a>:
   * the subject's structure in miniature — nested entry scripts ({@code tests/TG/EN/}) each
   * defining a same-named {@code GenGPT2} over a root-level {@code nlpgnn} package (inner {@code
   * gpt2.GPT2} model, shared closure-dispatching {@code samples.sample_sequence}) — the layout the
   * fixture-scale reproductions lacked. Both siblings keep their call-graph nodes and type — the
   * layout is excluded as the wala/ML#678 trigger — with the wala/ML#685 cross-sibling closure
   * union as the pinned imprecision.
   *
   * <p>TODO: https://github.com/wala/ML/issues/685; expect each sibling's own shape once it keys
   * closure callees on the dispatched function object.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnSliceGeneration()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "nlpgnn_slice_proj/nlpgnn/__init__.py",
          "nlpgnn_slice_proj/nlpgnn/callbacks.py",
          "nlpgnn_slice_proj/nlpgnn/models/__init__.py",
          "nlpgnn_slice_proj/nlpgnn/models/gpt2.py",
          "nlpgnn_slice_proj/nlpgnn/sample/__init__.py",
          "nlpgnn_slice_proj/nlpgnn/sample/samples.py",
          "nlpgnn_slice_proj/tests/__init__.py",
          "nlpgnn_slice_proj/tests/TG/__init__.py",
          "nlpgnn_slice_proj/tests/TG/EN/__init__.py",
          "nlpgnn_slice_proj/tests/TG/EN/generation.py",
          "nlpgnn_slice_proj/tests/TG/EN/interactive.py"
        },
        "tests/TG/EN/generation.py",
        "GenGPT2.predict",
        "nlpgnn_slice_proj",
        1,
        2,
        Map.of(3, Set.of(TENSOR_2_2_FLOAT32, TENSOR_3_3_FLOAT32)));
  }

  /**
   * Sibling half of {@link #testNlpgnnSliceGeneration()} (wala/ML#678) — the {@code interactive}
   * entry script, the one degraded in the whole-project consumer runs.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnSliceInteractive()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "nlpgnn_slice_proj/nlpgnn/__init__.py",
          "nlpgnn_slice_proj/nlpgnn/callbacks.py",
          "nlpgnn_slice_proj/nlpgnn/models/__init__.py",
          "nlpgnn_slice_proj/nlpgnn/models/gpt2.py",
          "nlpgnn_slice_proj/nlpgnn/sample/__init__.py",
          "nlpgnn_slice_proj/nlpgnn/sample/samples.py",
          "nlpgnn_slice_proj/tests/__init__.py",
          "nlpgnn_slice_proj/tests/TG/__init__.py",
          "nlpgnn_slice_proj/tests/TG/EN/__init__.py",
          "nlpgnn_slice_proj/tests/TG/EN/generation.py",
          "nlpgnn_slice_proj/tests/TG/EN/interactive.py"
        },
        "tests/TG/EN/interactive.py",
        "GenGPT2.predict",
        "nlpgnn_slice_proj",
        1,
        2,
        Map.of(3, Set.of(TENSOR_2_2_FLOAT32, TENSOR_3_3_FLOAT32)));
  }

  /**
   * The complete NLPGNN subject vendored verbatim under {@code nlpgnn_full_proj} (wala/ML#690);
   * shared by {@link #testNlpgnnFullGeneration()} and {@link #testNlpgnnFullInteractive()} so the
   * two sibling guards cannot diverge as the fixture changes. Package-visible so {@link
   * TestNlpgnnTransformer} analyzes the same vendored project without duplicating the file list.
   */
  static final String[] NLPGNN_FULL_PROJECT_FILES = {
    "nlpgnn_full_proj/nlpgnn/__init__.py",
    "nlpgnn_full_proj/nlpgnn/abandoned/GCNConvv0.py",
    "nlpgnn_full_proj/nlpgnn/abandoned/__init__.py",
    "nlpgnn_full_proj/nlpgnn/abandoned/scatter.py",
    "nlpgnn_full_proj/nlpgnn/bpemd/bpe.py",
    "nlpgnn_full_proj/nlpgnn/callbacks.py",
    "nlpgnn_full_proj/nlpgnn/datas/__init__.py",
    "nlpgnn_full_proj/nlpgnn/datas/checkpoint.py",
    "nlpgnn_full_proj/nlpgnn/datas/dataloader.py",
    "nlpgnn_full_proj/nlpgnn/datas/graphloader.py",
    "nlpgnn_full_proj/nlpgnn/datas/word2vec.py",
    "nlpgnn_full_proj/nlpgnn/gnn/GAAEConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/GATConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/GCNConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/GINConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/GSConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/RGCNConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/TGCNConv.py",
    "nlpgnn_full_proj/nlpgnn/gnn/__init__.py",
    "nlpgnn_full_proj/nlpgnn/gnn/glob.py",
    "nlpgnn_full_proj/nlpgnn/gnn/messagepassing.py",
    "nlpgnn_full_proj/nlpgnn/gnn/utils.py",
    "nlpgnn_full_proj/nlpgnn/layers/__init__.py",
    "nlpgnn_full_proj/nlpgnn/layers/albert_transformer.py",
    "nlpgnn_full_proj/nlpgnn/layers/attention.py",
    "nlpgnn_full_proj/nlpgnn/layers/bilstm.py",
    "nlpgnn_full_proj/nlpgnn/layers/decoder.py",
    "nlpgnn_full_proj/nlpgnn/layers/dense.py",
    "nlpgnn_full_proj/nlpgnn/layers/embedding.py",
    "nlpgnn_full_proj/nlpgnn/layers/gpt2_transformer.py",
    "nlpgnn_full_proj/nlpgnn/layers/normalization.py",
    "nlpgnn_full_proj/nlpgnn/layers/transformer.py",
    "nlpgnn_full_proj/nlpgnn/metrics/Losess.py",
    "nlpgnn_full_proj/nlpgnn/metrics/Metric.py",
    "nlpgnn_full_proj/nlpgnn/metrics/__init__.py",
    "nlpgnn_full_proj/nlpgnn/metrics/crf.py",
    "nlpgnn_full_proj/nlpgnn/metrics/type.py",
    "nlpgnn_full_proj/nlpgnn/models/GAAE.py",
    "nlpgnn_full_proj/nlpgnn/models/GAT.py",
    "nlpgnn_full_proj/nlpgnn/models/GCN.py",
    "nlpgnn_full_proj/nlpgnn/models/GIN.py",
    "nlpgnn_full_proj/nlpgnn/models/GraphSage.py",
    "nlpgnn_full_proj/nlpgnn/models/PCNN.py",
    "nlpgnn_full_proj/nlpgnn/models/RGCN.py",
    "nlpgnn_full_proj/nlpgnn/models/TextCNN.py",
    "nlpgnn_full_proj/nlpgnn/models/TextGCN2019.py",
    "nlpgnn_full_proj/nlpgnn/models/__init__.py",
    "nlpgnn_full_proj/nlpgnn/models/albert.py",
    "nlpgnn_full_proj/nlpgnn/models/bert.py",
    "nlpgnn_full_proj/nlpgnn/models/gpt2.py",
    "nlpgnn_full_proj/nlpgnn/models/tucker.py",
    "nlpgnn_full_proj/nlpgnn/optimizers/__init__.py",
    "nlpgnn_full_proj/nlpgnn/optimizers/optim.py",
    "nlpgnn_full_proj/nlpgnn/sample/__init__.py",
    "nlpgnn_full_proj/nlpgnn/sample/samples.py",
    "nlpgnn_full_proj/nlpgnn/savers.py",
    "nlpgnn_full_proj/nlpgnn/tokenizers/__init__.py",
    "nlpgnn_full_proj/nlpgnn/tokenizers/gpt2_tokenization.py",
    "nlpgnn_full_proj/nlpgnn/tokenizers/tokenization.py",
    "nlpgnn_full_proj/nlpgnn/tools.py",
    "nlpgnn_full_proj/setup.py",
    "nlpgnn_full_proj/tests/CLS/ALBERT/albert_cls_test.py",
    "nlpgnn_full_proj/tests/CLS/ALBERT/albert_cls_train.py",
    "nlpgnn_full_proj/tests/CLS/BERT/bert_classification_test.py",
    "nlpgnn_full_proj/tests/CLS/BERT/bert_classification_train.py",
    "nlpgnn_full_proj/tests/CLS/BilstmAttention/bilstm_attention_test.py",
    "nlpgnn_full_proj/tests/CLS/BilstmAttention/bilstm_attention_train.py",
    "nlpgnn_full_proj/tests/CLS/TextCNN/text_cnn_test.py",
    "nlpgnn_full_proj/tests/CLS/TextCNN/text_cnn_train.py",
    "nlpgnn_full_proj/tests/GNN/BERT-TextGCN/attention.py",
    "nlpgnn_full_proj/tests/GNN/BERT-TextGCN/bert.py",
    "nlpgnn_full_proj/tests/GNN/BERT-TextGCN/build_graph.py",
    "nlpgnn_full_proj/tests/GNN/BERT-TextGCN/train_text_gcn.py",
    "nlpgnn_full_proj/tests/GNN/BERT-TextGCN/transformer.py",
    "nlpgnn_full_proj/tests/GNN/auto_encoder/GAAE.py",
    "nlpgnn_full_proj/tests/GNN/gnn_for_nlp/text_gcn.py",
    "nlpgnn_full_proj/tests/GNN/gnn_for_nlp/text_sage.py",
    "nlpgnn_full_proj/tests/GNN/nodes_graph_classfication/train_gan.py",
    "nlpgnn_full_proj/tests/GNN/nodes_graph_classfication/train_gcn.py",
    "nlpgnn_full_proj/tests/GNN/nodes_graph_classfication/train_gin.py",
    "nlpgnn_full_proj/tests/GNN/nodes_graph_classfication/train_graphsage.py",
    "nlpgnn_full_proj/tests/KG2E/run_tucker.py",
    "nlpgnn_full_proj/tests/NER/NER_EN/albert_ner_test.py",
    "nlpgnn_full_proj/tests/NER/NER_EN/albert_ner_train.py",
    "nlpgnn_full_proj/tests/NER/NER_EN/bert_ner_test.py",
    "nlpgnn_full_proj/tests/NER/NER_EN/bert_ner_train.py",
    "nlpgnn_full_proj/tests/NER/NER_EN/data_processing.py",
    "nlpgnn_full_proj/tests/NER/NER_ZH/bert_ner_crf_test.py",
    "nlpgnn_full_proj/tests/NER/NER_ZH/bert_ner_crf_train.py",
    "nlpgnn_full_proj/tests/NER/NER_ZH/bert_ner_test.py",
    "nlpgnn_full_proj/tests/NER/NER_ZH/bert_ner_train.py",
    "nlpgnn_full_proj/tests/NER/NER_ZH/ner_data_preprocess.py",
    "nlpgnn_full_proj/tests/TG/EN/generation.py",
    "nlpgnn_full_proj/tests/TG/EN/interactive.py"
  };

  /**
   * The complete MusicTransformer-tensorflow2.0 subject vendored verbatim under {@code
   * musictransformer_proj} (wala/ML#683, wala/ML#684), so its whole-project guards analyze the
   * subject shape rather than a distilled fixture.
   */
  private static final String[] MUSICTRANSFORMER_PROJECT_FILES = {
    "musictransformer_proj/custom/callback.py",
    "musictransformer_proj/custom/layers.py",
    "musictransformer_proj/data.py",
    "musictransformer_proj/deprecated/seq_test.py",
    "musictransformer_proj/deprecated/sequence.py",
    "musictransformer_proj/deprecated/train.py",
    "musictransformer_proj/dist_train.py",
    "musictransformer_proj/generate.py",
    "musictransformer_proj/model.py",
    "musictransformer_proj/params.py",
    "musictransformer_proj/preprocess.py",
    "musictransformer_proj/train.py",
    "musictransformer_proj/utils.py"
  };

  /**
   * Verbatim whole-project guard for <a
   * href="https://github.com/wala/ML/issues/690">wala/ML#690</a>: the full NLPGNN subject vendored
   * as-is (all 94 {@code .py} files, matching the consumer's whole-project run; no added {@code
   * __init__.py}s under {@code tests/}). Before the fix, whichever same-named {@code GenGPT2}
   * sibling's closure reached the shared {@code sample_sequence.step} node second lost its lexical
   * {@code model} wiring (WALA's one-shot {@code visitLexical} snapshot), so its {@code
   * predict}/{@code call} never dispatched and its method nodes vanished at whole-project scale.
   * This pins the generation sibling's {@code predict} node and its parameter type, which must be
   * symmetric with {@link #testNlpgnnFullInteractive()}. The sampler's loop body calls {@code
   * predict} with its loop variables, so {@code past} reads the rank-6 float32 cache the body
   * reshapes and {@code inputs} the int32 samples beside the context (wala/ML#942). The sampler's
   * first {@code body(None, context, context)} call forwards {@code None} as {@code past}, so
   * {@code past} also has {@code None} among its types (wala/ML#1040). The sampler's loop runs
   * eagerly, as the script calls it, so its {@code shape_invariants} don't apply: the samples keep
   * {@code (batch, 1)}, and {@code past} grows on its fifth axis by the body's concatenation, which
   * reads {@code Unresolved} beside the reshape's {@code ?} (wala/ML#1379).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullGeneration()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    runNlpgnnFullGeneration();
  }

  /**
   * Runs the NLPGNN whole-project generation analysis with its call-graph and type assertions.
   * Package-visible so {@link DiagnosticLoggingVolumeTest} can rerun the analysis under {@code
   * FINEST} without invoking another class's {@code @Test} method.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  public void runNlpgnnFullGeneration()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "tests/TG/EN/generation.py",
        "GenGPT2.predict",
        "nlpgnn_full_proj",
        2,
        2,
        Map.of(
            3,
            Set.of(
                new TensorType(UNKNOWN, asList(UnresolvedDim.INSTANCE, new NumericDim(1))),
                new TensorType(INT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(1))),
                // `sample_sequence`'s `batch_size` default, `None`, beside the configuration's
                // unseen value (wala/ML#1339).
                new TensorType(UNKNOWN, asList(DynamicDim.INSTANCE, new NumericDim(1))),
                new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(1))),
                // The batches the program writes to the configuration (wala/ML#1500): the loader's
                // `gpt_param.batch_size = 1` and the generation script's `param.batch_size = 10`.
                new TensorType(UNKNOWN, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(INT_32, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(UNKNOWN, asList(new NumericDim(10), new NumericDim(1))),
                new TensorType(INT_32, asList(new NumericDim(10), new NumericDim(1))),
                // `samples.py`'s `__main__` block calls `top_p_logits` on three rows, which joins
                // the loop's call through the one analysis of that function.
                new TensorType(INT_32, asList(new NumericDim(3), new NumericDim(1)))),
            4,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                // The same `None` batch default (wala/ML#1339).
                new TensorType(
                    FLOAT_32,
                    asList(
                        DynamicDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        DynamicDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                // The configuration's written batches, 1 and 10 (wala/ML#1500).
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(10),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(10),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                NoneType.INSTANCE)));
  }

  /**
   * The vendored NLPGNN {@code einsum_via_matmul} helper is unreachable: every {@code DenseLayer3d}
   * and {@code DenseLayer3dProj} is constructed with {@code use_einsum=True} (the default at every
   * construction site, and no site passes {@code False}), so the {@code else} arm that calls the
   * helper never runs in any context, and the helper is not in the call graph (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). Before, the arm was cut only
   * from the tensor analysis (wala/ML#968), and the helper's twelve locals were the values it
   * builds from its own constants; before that, the dead arm fed it every caller's input and weight
   * (wala/ML#704). The runtime captures never reach the helper's callers, so its absence is checked
   * against the program text, not a signature.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullEinsumViaMatmul()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testUnreached(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/layers/dense.py",
        "einsum_via_matmul",
        "nlpgnn_full_proj");
  }

  /**
   * In-vivo anchor for wala/ML#736 at its measurement point: the vendored NLPGNN {@code
   * DenseLayer3d.call}'s {@code input_tensor}, formerly carrying an {@code unknown}-dtype member
   * alongside its {@code float32} ones (the heterogeneous union the issue reported). The dtype feed
   * replaces pure-⊤ generator seeds with synthetic edges from their dtype-source operands, so the
   * attention path's element-wise and pass-through results take the converged {@code float32}
   * instead of seeding {@code unknown}, and the union is dtype-homogeneous in every context. The
   * {@code (8, 100)}/{@code (8, 10)} leading pairs are the entry contracts (wala/ML#717); the ranks
   * are the einsum operand refinement's (wala/ML#704).
   *
   * <p>The former rank-4 {@code (8, 100, ?, ?)}/{@code (8, 10, ?, ?)} members and the rank-2/3
   * dead-arm artifacts are gone (wala/ML#763): with the {@code use_einsum} guard folding
   * (wala/ML#761, wala/ML#762), the dead {@code einsum_via_matmul} sites no longer contribute, to
   * either the caller walks or the dataflow φs. The rank-4 {@code (8, ?, ?, ?)} member is gone too:
   * this layer's live arm is the rank-3 {@code "BFH"} einsum term, which cannot take a rank-4
   * input, and the φ that carried it now decides its dead arm across the several blocks that arm
   * spans (wala/ML#970).
   *
   * <p>The rank-2 {@code (8, D)} member this input formerly carried &mdash; the embedding guard-φ's
   * pre-{@code expand_dims} phantom, reaching here downstream of the token embedding &mdash; is
   * gone with wala/ML#900, which resolves the {@code get_shape_list} parameter through its caller
   * argument so the φ feasibility prunes the arm the raw points-to union retained as an allocation.
   * This input is a manifestation of that shared origin, not wala/ML#900's named subject (the
   * {@code bert_ner_crf} sequence output). A reappearance of {@code (8, D)} here is a wala/ML#900
   * regression.
   *
   * <p>The {@code (Dynamic, U, U)} member arrived with wala/ML#1020, which folds {@code len(...)}
   * rank guards: {@code einsum_via_matmul}'s {@code len(w_shape) > 2} and {@code len(outer_dims) >
   * 1} now decide per weight rank (measured folding to 3, 2 and 1 on this project), so a projection
   * output is read from its live arm alone, the matmul for a rank-1 {@code outer_dims}, instead of
   * the undecided arms' union; for the ALBERT pipeline, whose batch axis is dynamic, that output is
   * {@code (Dynamic, U, U)}, and it reaches this input beside the fully unresolved member the union
   * contributed before. The sequence axis is unresolved because the loop-carried input it is read
   * from is degraded on that pipeline, a residual this pin keeps visible. The signature is
   * unchanged: Dynamic and Unresolved both read as {@code None} per axis.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullDense3dInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/layers/dense.py",
        "DenseLayer3d.call",
        "nlpgnn_full_proj",
        1,
        // The `else` arm's `einsum_via_matmul` result is no local: `use_einsum` is `True` at every
        // construction, so the arm never runs (wala/ML#1256).
        8,
        Map.of(
            3,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(8), new NumericDim(100), UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(8), new NumericDim(10), UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(DynamicDim.INSTANCE, UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
                // ALBERT's `hidden_size` default beside the configuration's unseen value
                // (wala/ML#1339).
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(4096))),
                new TensorType(
                    FLOAT_32,
                    asList(DynamicDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(4096))))));
  }

  /**
   * The CRF loss's input in the vendored NLPGNN subject ({@code CrfLogLikelihood.call} in {@code
   * nlpgnn/metrics/crf.py}, the wala/ML#1021 witness): a dense over the BERT model's stored
   * sequence output, reshaped to {@code (batch, seq, -1)}, for the two entry pipelines reaching it,
   * {@code (8, 10)} and {@code (16, 100)} with {@code 46} tags. The tag count the loss reads from
   * this input's last axis is the quantity the pin protects.
   *
   * <p>Before wala/ML#1021 the union also carried a {@code (8, 10, ?)} member per pipeline: the
   * sequence output reaches the dense through {@code self.sequence_output} and a getter, and the
   * dense read its input from the argument's points-to union, which held the previous layer's
   * pre-reshape matrix delivered by {@code reshape_from_matrix}'s dead {@code return output_tensor}
   * arm (the arm wala/ML#1020 prunes on the value reads, not on a generator's argument read). The
   * dense output then had rank-2 and rank-3 degraded members beside the exact one, and the reshape
   * could not infer its {@code -1} for them. The dense input now resolves through its callers when
   * its union is rank-heterogeneous, an attribute read with such a union resolves through the
   * field's writers on the read's receiver instances, and a call result whose callees' returns are
   * still converging defers instead of standing as its union's members; the {@code ?} member is
   * gone. The tag indices (value number 4) and sequence lengths (value number 5) are the loader's
   * {@code int64} labels per pipeline, unchanged.
   *
   * <p>A {@code (batch, seq, ?)} member per pipeline is back, for another reason: {@code
   * SegPosEmbedding.call} reshapes its position embeddings by {@code position_broadcast_shape}, a
   * list it builds from {@code []} by {@code append} in a loop and an {@code extend}. The list's
   * length, the reshape's rank, is not known (wala/ML#1404), so the embedded output that reaches
   * here has an unknown rank where the list formerly read as a rank-0 shape, which broadcast
   * without changing it. The reshape cannot infer its {@code -1} for the members that reach it from
   * that output.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1245; once a list built by {@code append} in a loop
   * over a range, and extended, has a length, the {@code (batch, seq, ?)} members go again.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullCrfLogLikelihoodInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/metrics/crf.py",
        "CrfLogLikelihood.call",
        "nlpgnn_full_proj",
        3,
        11,
        Map.of(
            3,
            Set.of(
                TensorType.of(FLOAT_32, 8, 10, 46),
                TensorType.of(FLOAT_32, 16, 100, 46),
                new TensorType(
                    FLOAT_32, asList(new NumericDim(8), new NumericDim(10), new SymbolicDim("?"))),
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(16), new NumericDim(100), new SymbolicDim("?")))),
            4,
            Set.of(TensorType.of(INT_64, 8, 10), TensorType.of(INT_64, 16, 100)),
            5,
            Set.of(TensorType.of(INT_64, 8), TensorType.of(INT_64, 16))));
  }

  /**
   * Regression guard for wala/ML#893: {@code NpArray} must not emit a confident dtype for an {@code
   * np.array} whose content is a partial union &mdash; an unresolvable tensor leaf sitting beside a
   * resolved sibling. In the vendored NLPGNN subject, {@code merge_batch_graph} ({@code
   * nlpgnn/gnn/utils.py}) builds {@code edge_index} from {@code [np.array(item) for item in
   * edge_index]}, where one member of {@code item} is a comprehension-object leaf the producer
   * cannot type. Before the fix, {@code NpArray}'s primary leaf walk correctly floored to ⊤, but
   * its SSA-chain fallback recovered a single {@code INT32} by dropping that member and {@code
   * NpArray} trusted it &mdash; a confident {@code INT32} the element-wise {@code w + strips[i]}
   * then propagated into {@code edge_index} and onward to {@code GraphSAGE.call} via {@code
   * model(x, edge_index, batch)} in {@code train_graphsage.py}. The fix makes {@code NpArray}
   * decline the recovery that contradicts its own primary path, so the {@code np.array} result
   * carries ⊤ rather than a confident {@code INT32}.
   *
   * <p>Asserts an INTERNAL value, not a parameter: this pins the {@code np.array} result inside
   * {@code merge_batch_graph}'s {@code edge_index} comprehension ({@code comprehension13}, value
   * number 3), because no function parameter cleanly carries the flip. The affected value does
   * reach {@code GraphSAGE.call}'s {@code edge_indexs}, but there it unions with other callers'
   * feeds and already carries ⊤ for unrelated reasons, so a parameter assertion there does not fail
   * without the fix (verified) and would not guard it. The internal value flips cleanly: ⊤ present
   * with the fix, a confident {@code INT32} without it. It is therefore a mechanism pin, not an
   * emission guarantee about what any consumer ultimately sees. Only the dtype axis is checked; the
   * value's shape and its resolved {@code INT32} member are incidental. The wider representational
   * hole &mdash; that a short dtype union reads as complete &mdash; is wala/ML#862 and is not
   * closed by this guard.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullMergeBatchGraphEdgeIndexPartialUnion()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    assertValueDTypeContainsUnknown(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/gnn/utils.py",
        "merge_batch_graph.comprehension13",
        "nlpgnn_full_proj",
        3);
  }

  /**
   * In-vivo anchor for the wala/ML#766 GNN entry feed: the vendored NLPGNN {@code GCNLayer.call}'s
   * {@code node_embeddings}, whose only runtime feed is the {@code Planetoid} loader's
   * row-normalized features. With {@code norm=True} constant at every {@code Planetoid} site, the
   * wala/ML#763 φ-arm suppression correctly cuts the un-normalized {@code np.array} arm, so the
   * parameter's type must arrive through the normalization itself: {@code
   * sp.diags(r_inv).dot(features)}, typed by the SciPy sparse modeling ({@code scipy.xml} plus
   * {@code SparseMatrixDot} and {@code SparseDensify}) as {@code (Unresolved, Unresolved) of
   * float32}: dtype from the dense operand, rank 2 through the densification chain ({@code
   * vstack}/{@code tolil}/{@code todense}, wala/ML#768; a SciPy sparse matrix is two-dimensional by
   * construction), and both extents pickle-loaded data the analysis cannot compute.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullGcnCallInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/models/GCN.py",
        "GCNLayer.call",
        "nlpgnn_full_proj",
        1,
        7,
        Map.of(
            3,
            Set.of(
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * The GAT sibling of {@link #testNlpgnnFullGcnCallInput()}: the vendored NLPGNN {@code
   * GATLayer.call}'s {@code node_embeddings}, fed by the same {@code Planetoid} loader
   * normalization through {@code train_gan.py}. One of the eight wala/ML#766 inferences and their
   * in-suite regression guard.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullGatCallInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/models/GAT.py",
        "GATLayer.call",
        "nlpgnn_full_proj",
        1,
        5,
        Map.of(
            3,
            Set.of(
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * The GAAE sibling of {@link #testNlpgnnFullGcnCallInput()}: the vendored NLPGNN {@code
   * GAAELayer.call}'s {@code node_embeddings}, fed by the same {@code Planetoid} loader
   * normalization through the auto-encoder driver ({@code tests/GNN/auto_encoder/GAAE.py}). One of
   * the eight wala/ML#766 inferences and their in-suite regression guard.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullGaaeCallInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/models/GAAE.py",
        "GAAELayer.call",
        "nlpgnn_full_proj",
        1,
        3,
        Map.of(
            3,
            Set.of(
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * In-vivo anchor for the wala/ML#704 einsum-operand refinement at its reopen measurement point:
   * the vendored NLPGNN {@code DenseLayer3dProj.call}'s {@code input_tensor}, formerly {@code ? of
   * float32} (shape ⊤) in every context. The {@code use_einsum} arm's {@code
   * einsum("BFND,NDH->BFH", input_tensor, w)} proves the input rank 4; the shared {@code N}/{@code
   * D} extents stay {@link UnresolvedDim} in vivo because {@code w}'s dimensions are config-derived
   * (contrast {@link #testDense3dProj()}, where the weight's static extents transfer). The input is
   * {@code ALBERTAttention.call}'s context, whose members arrive through the attention scores, a
   * value with several definitions that is read from all of them (wala/ML#1009): one definition is
   * a user call typed across its calling contexts, including a dataset-fed one whose batch axis
   * TensorFlow reports as {@code None}.
   *
   * <p>No member has a batch of 8, although the ALBERT drivers batch 8. The scores, {@code
   * matmul(q, k, transpose_b=True)}, are {@code (B, N, F, T)}, and they meet the mask's adder in
   * {@code logits += adder}. The adder's batch-8 members come only from the mask's un-reshaped
   * {@code (B, T)} arm, which reaches that matmul through the phi of the two {@code if
   * attention_mask is not None} blocks although it is taken only when the mask is {@code None}:
   * transposed, it gives {@code (8, 1, F, 8)}, which doesn't broadcast against the scores, so those
   * pairs drop (wala/ML#1152). The reshaped arm's batch and length read as dynamic, so its members
   * survive with a dynamic batch. Before matmul read {@code transpose_b}, the scores were {@code
   * (B, N, F, H)} with {@code H} unresolved, which broadcast against anything, and the arm read
   * untransposed gave {@code (8, 1, F, T)}: batch-8 members from a pairing whose contracted axes,
   * {@code 1} and {@code 8}, would raise at run time.
   *
   * <p>The members with an unresolved second extent arrive with the loaders' typed loop components
   * (wala/ML#1010), joined with the contract members in the contexts the entry scripts share. The
   * members with a sequence length of {@code 10} or {@code 100} are gone: {@code
   * SegPosEmbedding.call} reshapes its position embeddings by {@code position_broadcast_shape}, a
   * list it builds from {@code []} by {@code append} in a loop and an {@code extend}. The list's
   * length, the reshape's rank, is not known (wala/ML#1404), so the embedded output that reaches
   * here has an unknown rank where the list formerly read as a rank-0 shape, which broadcast
   * without changing it.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1245; once a list built by {@code append} in a loop
   * over a range, and extended, has a length, this union again holds {@code (B, 10, U, U)} and
   * {@code (B, 100, U, U)}, with {@code B} dynamic or unresolved.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullDenseProjInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/layers/dense.py",
        "DenseLayer3dProj.call",
        "nlpgnn_full_proj",
        1,
        // As in `testNlpgnnFullDense3dInput`, the dead `else` arm's result is no local
        // (wala/ML#1256).
        7,
        Map.of(
            3,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    Arrays.<Dimension<?>>asList(
                        DynamicDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                // The per-head width the defaults give beside the configuration's unseen value
                // (wala/ML#1339).
                new TensorType(
                    FLOAT_32,
                    Arrays.<Dimension<?>>asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(64),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    Arrays.<Dimension<?>>asList(
                        DynamicDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(64),
                        UnresolvedDim.INSTANCE)))));
  }

  /**
   * In-vivo anchor for the wala/ML#716 exactness mode and the wala/ML#717 contract seed: the
   * vendored NLPGNN {@code WDEmbedding.call}'s {@code input_ids} parameter resolves to each entry
   * script's declared {@code model.build(input_shape=(3, batch_size, maxlen))} contract, delivered
   * through the {@code tf.split}/{@code tf.squeeze}/{@code tf.cast} chain of the wrapper's {@code
   * call}. The expected set is the union across the vendored entry scripts' contracts (the helper
   * unions per value number across calling contexts), each contract's leading stack dimension
   * divided out by the split and squeezed away, leaving the per-entry {@code (batch_size, maxlen)}
   * pairs; all are {@code int32} after the cast.
   *
   * <p>The loop over the loader's dataset types the CRF entry scripts' label component under two
   * feature descriptions ({@code (batch, maxlen)} by one, scalar by the other, chosen by a {@code
   * self.task.lower()} the analysis cannot fold), and those scripts pack the label with the ids in
   * the model's input list, {@code model([X, token_type_id, input_mask, Y])}, which the CRF model
   * splits as one tensor. A packing needs one shape every element can have, so the label's scalar
   * alternative packs with nothing and the ids keep their {@code (batch, maxlen)} alone
   * (wala/ML#1016); a reappearance of a rank-1 {@code (batch,)} member here is that constraint
   * regressing.
   *
   * <p>The {@code one_hot} over the ids, whose depth is a vocabulary size read from a configuration
   * file the analysis cannot read, is a tensor of an unresolved depth among the locals, where it
   * read as no tensor (wala/ML#1022).
   *
   * <p>A size read off {@code get_shape_list}'s result is a scalar {@code int32} tensor among the
   * locals too: the helper stores {@code tf.shape(tensor)[index]} into its list at an index the
   * analysis cannot read, and that store may replace any element (wala/ML#1394). So is its product
   * with the layer's {@code embedding_size}, which the model reads from its configuration with a
   * default and so takes the default beside a value the analysis does not see (wala/ML#1339).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullEmbeddingInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/layers/embedding.py",
        "WDEmbedding.call",
        "nlpgnn_full_proj",
        1,
        15,
        Map.of(
            3,
            Set.of(
                TensorType.of(INT_32, 8, 100),
                TensorType.of(INT_32, 16, 100),
                TensorType.of(INT_32, 8, 10),
                TensorType.of(INT_32, 1, 512),
                TensorType.of(INT_32, 6, 128),
                TensorType.of(INT_32, 2, 4),
                TensorType.of(INT_32, 2, 10))));
  }

  /**
   * {@code GraphSAGEConvolution.message_function}'s {@code edge_source_states}, a {@code float32}
   * gather result, keeps {@code float32}. The arm that multiplies it by an {@code int32} edge
   * weight, {@code if edge_weights == 0: edge_weight = edge_weights[edge_type_idx]}, raises if it
   * runs, and once the index into the list of edge weights is resolved (wala/ML#1246) the parameter
   * read {@code int32} alone, the dtype that arm imposes (wala/ML#1253). The other parameters are
   * pinned as they read. The edge indices, {@code edge_source} and {@code edge_target}, are slices
   * of an adjacency list of unknown shape: the rank-1 slices of {@code add_remain_self_loop}'s
   * result, which they also read before, came from an arm {@code if not self.concat:} that never
   * runs, since every construction keeps {@code concat}'s default {@code True} (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullGraphSageMessageStates()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType unknownShapeUnknown = new TensorType(UNKNOWN, null);
    TensorType unknownShapeInt32 = new TensorType(INT_32, null);
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/gnn/GSConv.py",
        "GraphSAGEConvolution.message_function",
        "nlpgnn_full_proj",
        6,
        10,
        Map.of(
            3,
            Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32),
            4,
            Set.of(unknownShapeUnknown, unknownShapeInt32),
            5,
            Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32),
            6,
            Set.of(unknownShapeUnknown, unknownShapeInt32),
            7,
            Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32),
            8,
            Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The index each graph network's message function is passed, {@code edge_type_idx}, which an
   * {@code enumerate} over a one-element literal list of adjacency lists gives, points to the
   * constant {@code 0} alone, as a client reads a scalar parameter's points-to set to decide it has
   * one value. The program's functions the call graph does not reach resize lists they build, an
   * attribute no list the analysis has is stored under, and a parameter of a function nothing
   * names, so no list is marked as possibly resized (wala/ML#1255).
   *
   * <p>{@code GraphSAGEConvolution}'s index points to {@code 0} alone too: an arm its constant
   * {@code concat} never takes, which replaces the list and subscripts it as a tuple, adds nothing
   * (<a href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullMessageIndexIsConstant()
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(
            PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH,
            getPathFiles("nlpgnn_full_proj"),
            NLPGNN_FULL_PROJECT_FILES);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    addPytestEntrypoints(builder);
    builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    // The message functions by class, with the index's value number: the function is 1, `self`
    // 2, and `edge_weights` precedes the index in two of them.
    Map<String, Integer> indices =
        Map.of(
            "GraphAttentionAutoEncoder", 9,
            "GraphAttentionConvolution", 9,
            "TextGCNConvolution", 10,
            "GraphSAGEConvolution", 10);
    Map<String, Set<Object>> values = new TreeMap<>();
    for (CGNode node : builder.getCallGraph()) {
      String signature = node.getMethod().getSignature();
      for (Map.Entry<String, Integer> index : indices.entrySet()) {
        if (!signature.contains("." + index.getKey() + ".message_function.do(")) continue;
        Set<Object> keys = values.computeIfAbsent(index.getKey(), k -> new HashSet<>());
        for (InstanceKey key :
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, index.getValue())))
          keys.add(key instanceof ConstantKey<?> constant ? constant.getValue() : "int");
      }
    }
    assertEquals(
        Map.of(
            "GraphAttentionAutoEncoder", Set.of(0),
            "GraphAttentionConvolution", Set.of(0),
            "TextGCNConvolution", Set.of(0),
            "GraphSAGEConvolution", Set.of(0)),
        values);
  }

  /**
   * Sibling half of {@link #testNlpgnnFullGeneration()} (wala/ML#690) — the {@code interactive}
   * entry script, the one whose {@code predict}/{@code call} nodes vanished in the consumer's
   * whole-project run. Its {@code predict} parameter typing must be symmetric with the generation
   * sibling's.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullInteractive()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "tests/TG/EN/interactive.py",
        "GenGPT2.predict",
        "nlpgnn_full_proj",
        2,
        2,
        Map.of(
            3,
            Set.of(
                new TensorType(UNKNOWN, asList(UnresolvedDim.INSTANCE, new NumericDim(1))),
                new TensorType(INT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(1))),
                // `sample_sequence`'s `batch_size` default, `None`, beside the configuration's
                // unseen value (wala/ML#1339).
                new TensorType(UNKNOWN, asList(DynamicDim.INSTANCE, new NumericDim(1))),
                new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(1))),
                // The batches the program writes to the configuration (wala/ML#1500): the loader's
                // `gpt_param.batch_size = 1` and the generation script's `param.batch_size = 10`.
                new TensorType(UNKNOWN, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(INT_32, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(UNKNOWN, asList(new NumericDim(10), new NumericDim(1))),
                new TensorType(INT_32, asList(new NumericDim(10), new NumericDim(1))),
                // `samples.py`'s `__main__` block calls `top_p_logits` on three rows, which joins
                // the loop's call through the one analysis of that function.
                new TensorType(INT_32, asList(new NumericDim(3), new NumericDim(1)))),
            4,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                // The same `None` batch default (wala/ML#1339).
                new TensorType(
                    FLOAT_32,
                    asList(
                        DynamicDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        DynamicDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                // The configuration's written batches, 1 and 10 (wala/ML#1500).
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(10),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new SymbolicDim("?"),
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(10),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                NoneType.INSTANCE)));
  }

  /**
   * Pins the <a href="https://github.com/wala/ML/issues/676">wala/ML#676</a> subject: {@code
   * DynamicPositionEmbedding.call}'s {@code inputs} parameter on the vendored {@code
   * jason9693/MusicTransformer-tensorflow2.0} {@code custom/layers.py}. With {@code
   * tf.keras.layers.Embedding} modeled and constructor keyword arguments forwarded (wala/ML#664),
   * the chain composes concretely: tokens {@code (2, 50)} int32 through the embedding to {@code (2,
   * 50, 64)} float32 into the position encoding. On 0.52.13 the parameter was tensor- classified
   * but shapeless ({@code ? of unknown}, an integer-arithmetic seed leaking through the pointer
   * analysis); wala/ML#664 removed the leak and this modeling supplies the honest chain.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   *     <p>The local count excludes the slice-constructor objects under the multi-dim subscript,
   *     pinned non-tensor since wala/ML#732 (all-constant bounds) and wala/ML#787 (the dynamic
   *     {@code inputs.shape[1]} bound); the subscript result stays typed. The fourth local is the
   *     {@code tf.add} return at {@code {? of float32}}: its shape operand (the subscript result)
   *     floors at ⊤ under wala/ML#788 and the elementwise seed composes honestly, where before
   *     wala/ML#787 the same union arrived via cross-caller leakage through the shared {@code
   *     slice} builtin frame.
   *     <p>TODO: https://github.com/wala/ML/issues/790; expect {@code (2, 50, 64)} float32 for the
   *     {@code tf.add} return when it broadcasts a resolved operand shape past an unknown one
   *     instead of degrading to ⊤.
   */
  @Test
  public void testMusicTransformerPositionEmbedding()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "musictx_proj/custom/__init__.py",
          "musictx_proj/custom/layers.py",
          "musictx_proj/tf2_test_musictx_encoder.py"
        },
        "custom/layers.py",
        "DynamicPositionEmbedding.call",
        "musictx_proj",
        1,
        4,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 50, 64))));
  }

  /**
   * Pins {@code TextCNN.call(inputs, training)}'s tensor-parameter type. The {@code TextCNN} model
   * is vendored verbatim from {@code kyzhouhzau/NLPGNN} ({@code nlpgnn/models/TextCNN.py}); only
   * the driver is bespoke. This is a real-world text-classification utility (a convolutional
   * sentence encoder: embedding lookup, parallel {@code Conv1D} kernels, global average pooling,
   * concatenation, batch normalization, and a softmax dense head), exercised for tensor-type
   * inference coverage. Unlike the GNN cohort ({@link #testGcnCall()}, {@link #testGatCall()}) and
   * the float-feature method archetypes, the decorated parameter {@code inputs} is an integer
   * token-ID tensor (an embedding-lookup index), so this measures int-dtype parameter recovery.
   *
   * <p>The tensor parameter {@code inputs} is recovered concretely on both axes &mdash; {@code (2,
   * 5) int32} &mdash; flowing from the driver's {@code model(inputs, training=False)} call site
   * through {@code tf.keras.Model.__call__} dispatch into {@code TextCNN.call}. As with the GNN
   * cohort, the decorated function's input signature &mdash; the analysis goal &mdash; is exact;
   * here it confirms that recovery holds for an integer-dtype parameter and a convolutional
   * (non-message-passing) body, not only the float-feature archetypes.
   *
   * <p>The tracked tensor variables are {@code inputs} (concrete {@code (2, 5) int32}), the
   * embedding output (concrete {@code (2, 5, 8)} float32 with {@code Embedding} modeled,
   * wala/ML#676), and the softmax {@code Dense} head's output ({@code float32} dtype but ⊤ shape
   * &mdash; {@code DenseCall} hard-codes {@code float32} but loses the shape through the
   * chained-layer body, <a href="https://github.com/wala/ML/issues/358">wala/ML#358</a>/<a
   * href="https://github.com/wala/ML/issues/530">wala/ML#530</a>). The convolution intermediate is
   * ⊥: {@code Conv1D}/{@code GlobalAvgPool1D} remain unmodeled, and its former both-axes-⊤ rode the
   * spurious unknown-tensor composition of the enumerate over the unresolved {@code kernel_sizes}
   * list, which wala/ML#730 removed. These residual body locals are pre-existing modeling gaps, not
   * new findings, and are downstream of the (exact) input signature.
   *
   * <p>Modeling the functional {@code layers.concatenate} spelling (wala/ML#840) types the {@code
   * concatenate(convs)} result as well, which moved the local count from four to five, and wiring
   * the {@code GlobalAvgPool1D} alias to the modeled {@code GlobalAveragePooling1D} types the
   * loop's pooled result too, moving it from five to six. Both are both-axes-⊤ tensors rather than
   * shaped ones: their inputs ride the unmodeled {@code Conv1D} above, so there is nothing to
   * compute from yet, and the values are simply no longer dropped.
   *
   * <p>Folding the convolution layers' extents (wala/ML#840) moved the local count from six to
   * seven and, more importantly, retyped the rest of the chain. The {@code Conv1D} result was the ⊤
   * at its head, so everything below it inherited that: the pooled results, the concatenation and
   * the final {@code Dense} output were all shape-⊤ before. They now carry rank, and the output
   * resolves to {@code (2, 3)} exactly. The convolution's own two extents stay {@code Unresolved}
   * because the encoder builds its kernels in a loop, so the receiver instances disagree and one
   * answer would be wrong.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTextcnnCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "textcnn_proj/nlpgnn/__init__.py",
          "textcnn_proj/nlpgnn/models/__init__.py",
          "textcnn_proj/nlpgnn/models/TextCNN.py",
          "textcnn_proj/tf2_test_textcnn_call.py"
        },
        "nlpgnn/models/TextCNN.py",
        "TextCNN.call",
        "textcnn_proj",
        1,
        7,
        Map.of(3, Set.of(TENSOR_2_5_INT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a>'s gpt-2
   * case: a callee parameter that receives a tensor argument at a direct method-call site is typed
   * by Ariadne. The {@code Gpt2} model, dataset pipeline, and {@code _train_step}/{@code
   * train_step}/{@code get_loss} dispatch are vendored verbatim from {@code
   * akanyaani/gpt-2-tensorflow2.0} ({@code gpt2_model.py}, {@code data_pipeline.py}); only the
   * transformer {@code layers} (and the {@code utils}/{@code scripts} helpers) are stubbed to
   * pass-throughs, since {@code get_loss}'s parameter typing does not depend on the model body.
   *
   * <p>A {@code padded_batch} dataset element flows through {@code fit} to the {@code
   * @tf.function(input_signature=...)}-decorated {@code train_step}, then {@code _train_step}, then
   * {@code get_loss(targets, predictions)}. The {@code real} parameter (vn=3), bound to the
   * dataset-sourced {@code targets}, types to {@code (2, 2)} int32, so Ariadne emits the parameter
   * type for this exact shape. With wala/ML#665 forwarding wildcard import bindings, {@code
   * pred} types too: the stubbed model body's forward output is a rank-3 union with the vocab
   * dimension recovered. This pins that wala/ML#618's residual gpt-2 failure is downstream of
   * Ariadne, not an emission gap.
   * The function-local count is ten: the mask {@code logical_not} builds is a tensor local (wala/ML#1374), and the {@code loss_ = self.loss_object(real, pred)} call result is a tensor local once the loss instance call is modeled (wala/ML#951).
   */
  @Test
  public void testGpt2InterprocGetLoss()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_proj/layers/__init__.py", "gpt2_proj/layers/embedding_layer.py",
          "gpt2_proj/layers/feed_forward.py", "gpt2_proj/layers/layer_norm.py",
          "gpt2_proj/layers/attention_layer.py", "gpt2_proj/utils/__init__.py",
          "gpt2_proj/utils/tf_utils.py", "gpt2_proj/scripts/__init__.py",
          "gpt2_proj/scripts/utils.py", "gpt2_proj/data_pipeline.py",
          "gpt2_proj/gpt2_model.py", "gpt2_proj/tf2_test_gpt2_probe.py"
        },
        "gpt2_model.py",
        "Gpt2.get_loss",
        "gpt2_proj",
        2,
        10,
        Map.of(
            3,
            Set.of(TensorType.of(INT_32, 2, 2)),
            4,
            // The model forward output: rank 3 with the vocab dimension recovered as the
            // constant 100; the dtype is refinable once `add_weight` consumes its `dtype`
            // argument. The (2, 2) int32 member is the call-site union with the label tensor.
            // The float32 member arrives through the `self.output_layer(hidden_states)` arm:
            // the model module reaches tensorflow only through `from utils.tf_utils import *`,
            // and with a base written through that binding resolving (wala/ML#938),
            // The `OutputLayer` arm, dead at run time (`rev_embedding_projection` defaults to
            // true and nothing overrides it), no longer contributes: its guard folds and the
            // φ now decides an arm that spans several blocks (wala/ML#970). What remains is the
            // live projection arm's value, which in this stubbed model is the int32 input the
            // pass-through embedding returns.
            Set.of(TensorType.of(INT_32, 2, 2))));
  }

  /**
   * The full subject from {@code akanyaani/gpt-2-tensorflow2.0} (a perf-eval corpus subject)
   * vendored verbatim with the REAL transformer layers and {@code input_fn}, unlike the stubbed
   * {@link #testGpt2InterprocGetLoss()}. {@code get_loss}'s {@code real} now types end to end
   * (wala/ML#618), resolving the whole dataset-sourced chain that previously dehybridized it.
   *
   * <p>The chain: {@code real} (the dataset-sourced {@code targets}) is built in {@code input_fn}
   * as {@code
   * tf.data.TFRecordDataset(...).map(parse_example).padded_batch(...).repeat(...).prefetch(...)},
   * passed as a list {@code _model.fit([_train, _test], ...)}, list-unpacked, iterated with {@code
   * enumerate} and nested unpacking, and forwarded through an indirected {@code train_fuc} into
   * {@code train_step} → {@code _train_step} → {@code get_loss}. Each layer is modeled: {@code
   * parse_example} densifies a {@code tf.io.VarLenFeature} through a dict to {@code (?,)} int32
   * (wala/ML#646, pinned by {@link #testParseExampleTuple()}); {@code map} types the element from
   * {@code map_func}'s return (wala/ML#506, {@link #testDatasetMapTuple()}); a pass-through
   * transform after {@code map} keeps the mapped type (wala/ML#649, {@link
   * #testDatasetMapRepeat()}); {@code TFRecordDataset} is chainable ({@link #testTfrecordMap()});
   * the dataset survives the list (wala/ML#648, {@link #testFitLoop()}); and the {@code
   * padded_batch} dims apply (wala/ML#673) through the tuple element and the post-batch
   * pass-throughs (wala/ML#759, {@link TestDatasets#testPaddedBatchTupleEnumerate()}). So {@code
   * real} resolves to the batched element {@code (32, Dynamic)} int32 (the pipeline's {@code
   * batch_size=32} default with the pad-to-longest sequence axis), unioned with the standard
   * partial-batch sibling {@code (?, Dynamic)}.
   *
   * <p>{@code pred} types too (wala/ML#665): the model forward output is a tensor union. With
   * {@code add_weight} consuming its {@code shape}/{@code dtype} arguments (wala/ML#667),
   * constructor keyword arguments forwarded to {@code __init__} (wala/ML#664), the wala/ML#739
   * operand-walk repairs, and parameter defaults materializing in the pointer analysis
   * (wala/ML#743), the decoder stack resolves end to end under the fit-path contexts: the logits
   * forms are {@code (32, Dynamic, 10)} float32 and its partial-batch sibling {@code (?, Dynamic,
   * 10)} (the batch axis rides the wala/ML#759-batched dataset element, the sequence axis the
   * dataset's dynamic pad). The former {@code (?, ?, 10)} partial came from the dead {@code
   * OutputLayer} arm of the {@code rev_embedding_projection} guard, which the φ now prunes
   * (wala/ML#970). The wala/ML#680 {@code unknown}-dtype phantom is gone: with the decoder-stack
   * output resolving, {@code OutputLayer.call}'s dead {@code self.porj_weights} arm no longer
   * contributes a member. The union is the order-independent fixed point (wala/ML#674): identical
   * across runs and across suite/single-test modes. Analyzed statically here, like the consumer's
   * vendoring; it runs in the perf-eval with its tfrecord/data setup.
   *
   * <p>The former {@code (32, Dynamic, 8, 8)}/{@code (?, Dynamic, 8, 8)} members, the {@code
   * mode="projection"} call's rank-3 input crossing into the embedding-mode lookup, are gone: <a
   * href="https://github.com/wala/ML/issues/746">wala/ML#746</a>'s per-call-site arm filtering
   * prunes the embedding arm at that site. The function-local count is ten: the mask {@code
   * logical_not} builds is a tensor local (wala/ML#1374), and the {@code loss_ =
   * self.loss_object(real, pred)} call result is a tensor local once the loss instance call is
   * modeled (wala/ML#951).
   *
   * <p>A third member with an unresolved batch extent appeared when arithmetic results gained
   * allocations (wala/ML#1009) and was read as the loop's final, shorter batch; it was not. The
   * attention's matmul paired the batched element's concrete extent with its partial-batch sibling
   * and read the pair as an unresolved extent, where the broadcast rule reads it as the sibling
   * (wala/ML#878); the allocated residual then carried that member through the loop-carried hidden
   * state to the projection. With the pair read as the sibling, the two batches are all there is.
   */
  @Test
  public void testGpt2GetLossVendored()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
          "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
          "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
          "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
          "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
          "gpt2_vendored/A.py"
        },
        "A.py",
        "Gpt2.get_loss",
        "gpt2_vendored",
        2,
        10,
        Map.of(
            3,
            Set.of(
                new TensorType(INT_32, asList(new NumericDim(32), DynamicDim.INSTANCE)),
                new TensorType(INT_32, asList(new SymbolicDim("?"), DynamicDim.INSTANCE))),
            4,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(10))),
                new TensorType(
                    FLOAT_32,
                    asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(10))))));
  }

  /**
   * The vendored {@code Gpt2} driven by a sampling loop ({@code probe_sample.py}: {@code logits,
   * past = model(prev, training=False, past=past)} three times), so every decoder layer's {@code
   * past} and the attention layer's {@code past_layer} are typed by the {@code present} the
   * previous call returned. {@code present} is {@code tf.stack([key, value], axis=1)}, and {@code
   * key} is the concatenation of the unstacked {@code past} with the fresh key, so the value's
   * dtype travels a loop through {@code tf.unstack} and {@code tf.stack}. With the {@code unstack}
   * summary typing its pieces from the operand (wala/ML#948) and {@code Stack} declaring a dtype
   * feed (wala/ML#950), {@code past_layer} reads the stacked shape with the float32 the loop
   * carries; before, it read that shape with an unknown dtype in every sampling context. The
   * parameters {@code x} and {@code mask} union the sampling contexts ({@code (2, 1, ...)} and
   * {@code (2, 3, ...)}) with the module driver's training contexts.
   *
   * <p>{@code past_layer}'s batch axis reads its runtime {@code 2} (wala/ML#986): the stacked
   * {@code key} and {@code value} come from {@code split_heads} over {@code c_attn}'s output, whose
   * reshape target now resolves with the projection's unresolvable filter size as an unresolved
   * axis instead of emptying, so {@code tf.shape(x)[0]} reaches the stack; before, the axis was
   * unresolved.
   *
   * <p>The parameter {@code x} also gains {@code (2, ?, 8)}: the training loop's components, typed
   * now (wala/ML#1010), reach the attention layer in the contexts the sampling calls share with it,
   * and the reshape placeholder that cannot divide a dynamic extent reads {@code ?}. A member with
   * an unresolved batch extent that arrived with them was the attention matmul's pairing of the
   * batched element's concrete extent with its partial-batch sibling; the pair reads as the sibling
   * (wala/ML#878).
   */
  @Test
  public void testGpt2SamplingLoopPastLayer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
          "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
          "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
          "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
          "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
          "gpt2_vendored/A.py", "gpt2_vendored/probe_sample.py"
        },
        "layers/attention_layer.py",
        "MultiHeadAttention.call",
        "gpt2_vendored",
        3,
        25,
        Map.of(
            3,
            Set.of(
                TensorType.of(FLOAT_32, 2, 1, 8),
                TensorType.of(FLOAT_32, 2, 3, 8),
                new TensorType(
                    FLOAT_32, asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(8))),
                new TensorType(
                    FLOAT_32, asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(8))),
                new TensorType(
                    FLOAT_32,
                    Arrays.<Dimension<?>>asList(
                        new NumericDim(2), new SymbolicDim("?"), new NumericDim(8)))),
            4,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(2),
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(32),
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        DynamicDim.INSTANCE)),
                new TensorType(
                    FLOAT_32,
                    asList(
                        new SymbolicDim("?"),
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        DynamicDim.INSTANCE))),
            5,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(2),
                        new NumericDim(2),
                        new NumericDim(2),
                        new SymbolicDim("?"),
                        new NumericDim(4))),
                // `past_layer` in the sampling contexts, where `key` concatenates the unstacked
                // past with the fresh key: the concatenation keeps the rank (wala/ML#985), and its
                // extent is the sum of the two elements' extents, which grows with each sampling
                // call. Both elements' shapes are known, the unstacked past's with several
                // candidates (wala/ML#1009), and neither extent is dynamic, so the sum is a fixed
                // size per call that the analysis does not compute: the loop runs eagerly, where
                // TensorFlow reports it, (2, 2, 2, 5, 4) after three calls. Its batch axis reads
                // its
                // runtime 2 by the same route as the first member's (wala/ML#986).
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(2),
                        new NumericDim(2),
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        new NumericDim(4))))));
  }

  /** The vendored files with the {@code logits[:, -1, :]} probe driver (wala/ML#1153). */
  private static final String[] GPT2_SLICE_LAST_FILES = {
    "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
    "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
    "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
    "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
    "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
    "gpt2_vendored/A.py", "gpt2_vendored/probe_slice_last.py"
  };

  /**
   * The vendored {@code Gpt2}'s logits subscripted with {@code [:, -1, :]} ({@code
   * probe_slice_last.py}), as the sampling step does: the result has only the shape its receiver's
   * members give, {@code (1, 10)} (wala/ML#1153).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGpt2SliceLast()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        GPT2_SLICE_LAST_FILES,
        "probe_slice_last.py",
        "consume_sliced",
        "gpt2_vendored",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 10))));
  }

  /**
   * The vendored {@code Gpt2.get_perplexity}, whose {@code cross_entropy} parameter is {@code loss
   * = tf.reduce_mean(self.get_loss(targets, predictions))} in {@code _train_step} and the
   * distributed steps' {@code mean_loss}: with the {@code SparseCategoricalCrossentropy} instance's
   * call modeled (wala/ML#951), {@code get_loss}'s {@code loss_ = self.loss_object(real, pred)}
   * reads {@code pred}'s float32 at the per-token shape, and the dtype survives the mask, sum and
   * mean down to the parameter. Before, the loss call resolved nothing and the parameter read
   * {@code ? of unknown} in every context. With {@code tf.math.logical_not} modeled (wala/ML#1374),
   * the mask keeps its rank, and so does everything it reaches: {@code _train_step}'s full {@code
   * tf.reduce_mean} is a scalar, and {@code _test_step} passes {@code get_loss}'s per-sequence
   * result, rank 1. The loss call reads its predictions per calling context, so no member of
   * another tensor sharing their allocation reaches it (wala/ML#1381). The distributed steps'
   * {@code strategy.reduce} over axis 0 reduces that result to a scalar (wala/ML#111), which the
   * set already holds.
   */
  @Test
  public void testGpt2GetPerplexityVendored()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
          "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
          "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
          "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
          "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
          "gpt2_vendored/A.py"
        },
        "A.py",
        "Gpt2.get_perplexity",
        "gpt2_vendored",
        1,
        2,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList()),
                new TensorType(FLOAT_32, asList(new NumericDim(32))),
                new TensorType(FLOAT_32, asList(new SymbolicDim("?"))))));
  }

  /**
   * Companion to {@link #testGpt2InterprocGetLoss()} that drives the <em>distributed</em> reach of
   * <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a>'s gpt-2 case: the same vendored
   * {@code Gpt2} model, but reached via {@code distributed_train_step} &rarr; {@code
   * _distributed_train_step} &rarr; {@code mirrored_strategy.run(step_fn, args=(inputs, targets))}
   * &rarr; {@code step_fn} &rarr; {@code get_loss(tar, logits)}, the path the real subject takes.
   *
   * <p>{@code get_loss}'s {@code real} parameter (vn=3), bound to the dataset-sourced {@code
   * targets} that flows through {@code strategy.run}'s {@code args} tuple into {@code step_fn}'s
   * {@code tar}, types to {@code (2, 2)} int32 exactly as in the direct reach. This exercises both
   * halves of the wala/ML#618 distributed-reach fix: the {@code tensorflow/distribute/run/run}
   * model forwarding both tuple elements (see {@link #testStrategyRunTwoArgsInp()}), and the {@code
   * args} parameter name surviving summary loading (the <a
   * href="https://github.com/wala/WALA/pull/1972">wala/WALA#1972</a> fix to {@code
   * XMLMethodSummaryReader}'s name filter), without which the keyword {@code args=} could not bind.
   * The function-local count is ten: the mask {@code logical_not} builds is a tensor local
   * (wala/ML#1374), and the {@code loss_ = self.loss_object(real, pred)} call result is a tensor
   * local once the loss instance call is modeled (wala/ML#951).
   */
  @Test
  public void testGpt2DistributedGetLoss()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_proj/layers/__init__.py", "gpt2_proj/layers/embedding_layer.py",
          "gpt2_proj/layers/feed_forward.py", "gpt2_proj/layers/layer_norm.py",
          "gpt2_proj/layers/attention_layer.py", "gpt2_proj/utils/__init__.py",
          "gpt2_proj/utils/tf_utils.py", "gpt2_proj/scripts/__init__.py",
          "gpt2_proj/scripts/utils.py", "gpt2_proj/data_pipeline.py",
          "gpt2_proj/gpt2_model.py", "gpt2_proj/tf2_test_gpt2_distributed_probe.py"
        },
        "gpt2_model.py",
        "Gpt2.get_loss",
        "gpt2_proj",
        2,
        10,
        Map.of(
            3,
            Set.of(TensorType.of(INT_32, 2, 2)),
            4,
            // The model forward output: rank 3 with the vocab dimension recovered as the
            // constant 100; the dtype is refinable once `add_weight` consumes its `dtype`
            // argument. The (2, 2) int32 member is the call-site union with the label tensor.
            // The float32 member arrives through the `self.output_layer(hidden_states)` arm:
            // the model module reaches tensorflow only through `from utils.tf_utils import *`,
            // and with a base written through that binding resolving (wala/ML#938),
            // The `OutputLayer` arm, dead at run time (`rev_embedding_projection` defaults to
            // true and nothing overrides it), no longer contributes: its guard folds and the
            // φ now decides an arm that spans several blocks (wala/ML#970). What remains is the
            // live projection arm's value, which in this stubbed model is the int32 input the
            // pass-through embedding returns.
            Set.of(TensorType.of(INT_32, 2, 2))));
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/684">wala/ML#684</a> at subject scale: in the
   * vendored MusicTransformer-tensorflow2.0 whole-project analysis, {@code
   * MusicTransformer.__prepare_train_data}'s direct {@code tf.ones((y.shape[0], 1), dtype=y.dtype)}
   * must be visible through the {@code tf} binding carried by {@code from custom.layers import *}
   * (a wildcard re-export of an import binding). What is asserted is the function's tensor-variable
   * census: seven distinct value numbers, which include the {@code tf.ones} result and its
   * downstream locals (observed as the runtime-true {@code (Dynamic, 1)} of float32 at vn 6);
   * pre-fix, only the two ⊤-typed parameters survived, so any regression of the binding collapses
   * the count. The vendored file is verbatim, so no {@code consume} sink can pin the local's exact
   * type here; the exact-type pins live in the fixture-scale probes ({@link #testWildcardUsedTf()},
   * {@link #testWildcardPkgNoInitTf()}). (The sibling {@code
   * MusicTransformerDecoder.__prepare_train_data} has no live {@code tf} use; all its tensor lines
   * are commented out in the subject.) Before the wala/ML#683 {@code tensorflow.python} namespace
   * binding, the empty {@code keras} binding that {@code custom/layers.py} re-exports starved the
   * whole chain.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   *     <p>The local count excludes the two all-constant slice-constructor objects under the {@code
   *     [:, :-1]} subscripts, pinned non-tensor since wala/ML#732. It includes {@code start_token =
   *     tf.ones(...) * par.token_sos}, a {@code (Dynamic, 1)} tensor at run time: its operand
   *     {@code par.token_sos} is unknown to the analysis, so the product is a tensor of unknown
   *     shape rather than no tensor (wala/ML#924, wala/ML#1163).
   */
  @Test
  public void testMusicTransformerPrepareTrainData()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        MUSICTRANSFORMER_PROJECT_FILES,
        "model.py",
        "MusicTransformer.__prepare_train_data",
        "musictransformer_proj",
        2,
        6,
        Map.of(
            2,
            // Both parameters now read the runtime-true (2, 2048): the windowed batcher's extents
            // compose from the subject's own argparse defaults through the comprehension arity and
            // the window's slice contract (wala/ML#851, wala/ML#852), and the slide pair's
            // subscript shrinks the recovered (2, 2049) by one. The dtype stays honestly ⊤, since
            // the pickled content is opaque.
            Set.of(new TensorType(UNKNOWN, asList(new NumericDim(2), new NumericDim(2048)))),
            3,
            Set.of(new TensorType(UNKNOWN, asList(new NumericDim(2), new NumericDim(2048))))));
  }

  /**
   * The wala/ML#845 reduction, literal-feed arm. The layer sources here are the subject's own,
   * copied verbatim; only the driver is bespoke. Fed a literal tensor, the attention layer's {@code
   * encoder_output} resolves exactly, which clears the layer sources themselves.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testHieAttentionLiteralFeed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"hieatt_proj/bilstm.py", "hieatt_proj/attention.py", "hieatt_proj/driver.py"},
        "attention.py",
        "HieAttention.call",
        "hieatt_proj",
        1,
        12,
        Map.of(3, Set.of(TENSOR_64_128_100_FLOAT32)));
  }

  /**
   * The same model fed from a dataset whose element is a SINGLE tensor, so nothing is destructured.
   * Also exact. Paired with the arm below, this separates "the value came from a dataset" from "the
   * value came from a destructured tuple element": only the latter loses the shape, so a dataset
   * feed as such is not the cause.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testHieAttentionSingleElementFeed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "hieatt_proj/bilstm.py", "hieatt_proj/attention.py", "hieatt_proj/driver_single.py"
        },
        "attention.py",
        "HieAttention.call",
        "hieatt_proj",
        1,
        12,
        Map.of(3, Set.of(TENSOR_64_128_100_FLOAT32)));
  }

  /**
   * The same model again, differing from the two arms above ONLY in that its input arrives as one
   * field of a four-way destructured dataset element, which is how the subject's training loop
   * produces it. The shape is lost here and only here.
   *
   * <p>With the wala/ML#845 fix the shape survives: the layer body's argument reads fall back
   * through the SSA chain to the element's per-index generator when the points-to set is empty, so
   * this arm now resolves exactly like its two controls and stands as the positive guard.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testHieAttentionDestructuredElementFeed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "hieatt_proj/bilstm.py", "hieatt_proj/attention.py", "hieatt_proj/driver_dataset.py"
        },
        "attention.py",
        "HieAttention.call",
        "hieatt_proj",
        1,
        12,
        Map.of(3, Set.of(TENSOR_64_128_100_FLOAT32)));
  }

  /**
   * The adversarial pair's generator loss, whose parameter is the discriminator's output. Guards
   * the same chain as {@link #testDcganDiscriminatorLoss()} at its other consumer.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDcganGeneratorLoss()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"dcgan_proj/dcgan.py"},
        "dcgan.py",
        "generator_loss",
        "dcgan_proj",
        1,
        4,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 128, 2))));
  }

  /**
   * An adversarial pair's loss parameters, over the subject's own model and loss sources copied
   * verbatim with a bespoke driver. The chain runs a narrowed normal draw through a generator and
   * then a discriminator, both {@code Model} subclasses with explicit layer attributes and an
   * explicit {@code call}, and reaches these parameters at exactly the runtime's {@code (128, 2)}.
   *
   * <p>Worth guarding for two reasons. It crosses four separately-landed pieces of machinery in one
   * program: the dtype and receiver reads of a narrowing, the fallback across layer-call input
   * reads, a transposed convolution's window, and a shape-preserving layer's pass-through. And it
   * is the contrast case for <a href="https://github.com/wala/ML/issues/832">wala/ML#832</a>: the
   * op inventory here is materially a backbone stage's, held as attributes rather than in a
   * sequential container, and it composes end to end through two model calls. Where a
   * sequentially-held equivalent does not, the difference is in how the stages are held rather than
   * in what they contain.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDcganDiscriminatorLoss()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"dcgan_proj/dcgan.py"},
        "dcgan.py",
        "discriminator_loss",
        "dcgan_proj",
        2,
        9,
        Map.of(
            2, Set.of(TensorType.of(FLOAT_32, 128, 2)),
            3, Set.of(TensorType.of(FLOAT_32, 128, 2))));
  }

  /**
   * Pins the negative fact wala/ML#867's disposition rests on: the engine's per-function census for
   * {@code TUDataset.cat} has no tensor parameter. The tensor may-evidence for {@code cat}'s
   * container argument rides on the argument list's element {@link
   * com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey}s (see {@link
   * TestNoneContainerElement}), never on the parameter's local, so a client that reads {@code
   * cat}'s frame sees nothing while a client that sweeps field keys sees element evidence beside a
   * {@code None} constant on the same key. If this census ever becomes non-empty, the engine has
   * started classifying the parameter itself and wala/ML#867's seat analysis must be revisited.
   *
   * <p>The frame does hold two function-local tensor variables since {@code np.concatenate} is
   * modeled, as {@code cat} returns {@code np.concatenate(seq, axis=-1)} under a conditional. They
   * are values {@code cat} computes, not its parameter, so the fact above is unchanged.
   */
  @Test
  public void testNlpgnnCatCensusEmpty()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/datas/graphloader.py",
        "TUDataset.cat",
        "nlpgnn_full_proj",
        0,
        2,
        Map.of());
  }

  /**
   * Canary for wala/ML#900 in miniature, isolating the phantom the whole-project einsum and Dense3d
   * tests observe on the real subject. In {@code tf2_test_ml900_embedding_guard.py}, {@code
   * embed}'s {@code input_ids} is a φ over a conditional {@code expand_dims}; a rank-2 input makes
   * the guard fire, so the φ's runtime value is rank 3 and the reshape reading {@code
   * get_shape_list(input_ids)} yields a rank-3 result. Without the fix the {@code get_shape_list}
   * parameter's raw points-to union retains the pre-{@code expand_dims} (rank-2) allocation,
   * minting a spurious rank-2 member on the reshape output; the fix resolves the parameter through
   * its caller argument, whose φ feasibility prunes that arm, leaving only {@code (16, 100, 8)}.
   *
   * <p>This is a coverage canary for the phantom, not a guard for the two-part fix as a pair. The
   * necessity matrix run against it shows it reintroduces the rank-2 member when Part 1 (the
   * caller-argument resolution) is removed, but stays clean when Fix A (the φ-merge identity fix)
   * is removed — because the minimal case does not trigger the def-use/IR snapshot mismatch Fix A
   * addresses, so its merge lookup succeeds either way. The pair-necessity claim therefore lives
   * with the whole-project {@link #testNlpgnnFullEinsumViaMatmul()} and its matrix, where the real
   * subject exercises both. What this canary adds is a dedicated, fast, single-assertion guard for
   * the phantom's non-return, immune to the unrelated expectation edits that could quietly rewrite
   * it back into the whole-project tests' large member sets.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testMl900EmbeddingGuardCanary()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ml900_embedding_guard.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(16), new NumericDim(100), new NumericDim(8))))));
  }

  /**
   * The vendored {@code Gpt2}'s hidden state reads float32 alone at the decoder stack's input
   * (wala/ML#958). {@code hidden_states = embedded_x + self.pos_embedding(x, ...)} is an add over
   * {@code EmbeddingLayer.call}'s result, whose return has two arms selected by a string {@code
   * mode}: the embedding arm is an elementwise result with no allocation, the projection arm an
   * int32-typed allocation. The add's seed paired the projection's int32 with the embedding's shape
   * (the shape reader saw both arms, the points-to-first dtype reader only the allocating one), and
   * the seed, proven on both axes, got no feed; the int32 member then rode the loop-carried hidden
   * state into every decoder layer and the final layer norm. Under {@code DTYPE_COMPOSE} the
   * operands' float32 decides the add's dtype. Pinned at {@code LayerNormalization.call}'s {@code
   * x} and {@code DecoderLayer.call}'s {@code x}: the two shapes are the loop-carried members; none
   * carries int32. A third, with an unresolved batch extent, was the attention matmul's pairing of
   * the batched element's concrete extent with its partial-batch sibling; the pair reads as the
   * sibling (wala/ML#878).
   *
   * <p>The three locals beyond the eleven are {@code normalized * self.gamma}, its sum with {@code
   * self.beta} and the scaled difference, arithmetic results the builder now allocates
   * (wala/ML#1009), each typed as the hidden state.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGpt2HiddenStateDtypeVendored()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String[] files = {
      "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
      "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
      "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
      "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
      "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
      "gpt2_vendored/A.py"
    };
    Set<TensorType> hidden =
        Set.of(
            new TensorType(
                FLOAT_32, asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(8))),
            new TensorType(
                FLOAT_32, asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(8))));
    test(
        files,
        "layers/layer_norm.py",
        "LayerNormalization.call",
        "gpt2_vendored",
        1,
        14,
        Map.of(3, hidden));
  }

  /**
   * The vendored {@code Gpt2}'s projection input reads float32 alone (wala/ML#961). Under the
   * training driver the attention layer's {@code past_layer} is None (through {@code [None] *
   * self.num_layers}, wala/ML#960), so {@code tf.unstack(past_layer)} in the dead {@code if
   * past_layer is not None:} arm reads no tensor instead of an unknown-dtype tensor, and the twin
   * it used to carry through the key/value concat, the attention, and {@code merge_heads} into
   * {@code c_proj}'s input is gone: every member of {@code Conv1d.call}'s {@code x}, over its
   * contexts, is float32. The rankless float32 member it also carried was {@code Conv1d}'s own
   * output under the dataflow's reshape pin, gone with wala/ML#987: every member now has rank 3.
   * The union also carries the feed-forward layers' inputs at their concrete extents and the merged
   * heads' {@code (S, S, 8)}/{@code (32, S, 8)} forms, which read the pin before.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGpt2ProjectionInputDtypeVendored()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
          "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
          "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
          "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
          "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
          "gpt2_vendored/A.py"
        },
        "layers/feed_forward.py",
        "Conv1d.call",
        "gpt2_vendored",
        1,
        11,
        Map.of(
            3,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(8))),
                new TensorType(
                    FLOAT_32, asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(16))),
                new TensorType(
                    FLOAT_32,
                    asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(16))),
                new TensorType(
                    FLOAT_32,
                    asList(new SymbolicDim("?"), new SymbolicDim("?"), new NumericDim(8))),
                new TensorType(
                    FLOAT_32, asList(new NumericDim(32), new SymbolicDim("?"), new NumericDim(8))),
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(8))))));
  }

  /**
   * The vendored {@code Gpt2} under a pytest-shaped driver that omits {@code past}: the element
   * rule (wala/ML#962) fires on every unstack of the None-bound {@code past_layer}, yet {@code
   * Conv1d.call}'s {@code x} keeps an unknown-dtype twin in the projection node the attention layer
   * calls. That twin is not the None arm's: the driver's input is a mined parameter with no shape,
   * so the attention mask has no shape either, and the add {@code matmul_qk += mask * -1e9} keeps
   * its seed's unknown dtype: the multiply is a temporary with no points-to variable, never seeded,
   * so the add's feed has one operand to fill from and fills nothing over a shapeless seed
   * (wala/ML#963). The twin then rides softmax, the value matmul, and {@code merge_heads} into the
   * projection, whose input is float32 at run time. It was pinned as read so the member was on
   * record for wala/ML#963's repair; wala/ML#987 removed it first, by another route: the
   * projection's input is {@code Conv1d}'s output, and that layer's final reshape now takes its
   * dtype from the caller-side read of its matmul-plus-bias input, whose float32 bias fixes the
   * add's dtype at run time whatever the matmul's, so the unknown-dtype twin no longer reaches the
   * projection. wala/ML#963 stays open for the mask add itself.
   *
   * <p>The union also carries the feed-forward layers' inputs at their concrete extents ({@code
   * (32, S, 16)} and the {@code (S, S, 8)}/{@code (32, S, 8)} forms of the merged heads), since
   * every {@code Conv1d} output now resolves to rank 3 (wala/ML#987, wala/ML#986): those contexts
   * read the rankless pin before.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGpt2ProjectionInputEntrypointDriverVendored()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "gpt2_vendored/layers/__init__.py", "gpt2_vendored/layers/embedding_layer.py",
          "gpt2_vendored/layers/feed_forward.py", "gpt2_vendored/layers/layer_norm.py",
          "gpt2_vendored/layers/attention_layer.py", "gpt2_vendored/utils/__init__.py",
          "gpt2_vendored/utils/tf_utils.py", "gpt2_vendored/scripts/__init__.py",
          "gpt2_vendored/scripts/utils.py", "gpt2_vendored/data_pipeline.py",
          "gpt2_vendored/A.py", "gpt2_vendored/test_entry_default.py"
        },
        "layers/feed_forward.py",
        "Conv1d.call",
        "gpt2_vendored",
        1,
        11,
        Map.of(
            3,
            Set.of(
                TENSOR_UNKNOWN_SHAPE_FLOAT32,
                new TensorType(
                    FLOAT_32, asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(8))),
                new TensorType(
                    FLOAT_32, asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(16))),
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, new SymbolicDim("?"), new NumericDim(8))),
                new TensorType(
                    FLOAT_32,
                    asList(new SymbolicDim("?"), DynamicDim.INSTANCE, new NumericDim(16))),
                new TensorType(
                    FLOAT_32,
                    asList(new SymbolicDim("?"), new SymbolicDim("?"), new NumericDim(8))),
                new TensorType(
                    FLOAT_32, asList(new NumericDim(32), new SymbolicDim("?"), new NumericDim(8))),
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(32), DynamicDim.INSTANCE, new NumericDim(8))))));
  }
}
