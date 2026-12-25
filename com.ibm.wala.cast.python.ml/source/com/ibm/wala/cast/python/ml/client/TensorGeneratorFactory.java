package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.ml.types.NumpyTypes.ASTYPE;
import static com.ibm.wala.cast.python.ml.types.NumpyTypes.ASTYPE_METHOD_NAME;
import static com.ibm.wala.cast.python.ml.types.NumpyTypes.RESHAPE_METHOD;
import static com.ibm.wala.cast.python.ml.types.NumpyTypes.TOLIST_METHOD_NAME;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ABS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ACOSH;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADD;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADD_WEIGHT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADJOINT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADJUST_BRIGHTNESS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADJUST_CONTRAST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADJUST_HUE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ADJUST_SATURATION;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ARGMAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ARGMIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ARGSORT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ARRAY_OPS_RESHAPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ASIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ASINH;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.AS_STRING;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ATAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ATAN2;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ATANH;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BIDIRECTIONAL_LAYER_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BINARY_CROSSENTROPY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BOOLEAN_MASK;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BOSTON_HOUSING_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BOSTON_HOUSING_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BOSTON_HOUSING_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BOSTON_HOUSING_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.BROADCAST_TO;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CAST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CATEGORICAL_CROSSENTROPY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CEIL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR100_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR100_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR100_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR100_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR10_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR10_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR10_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CIFAR10_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CLIP_BY_VALUE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONCAT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONCATENATE_LAYER_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONSTANT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONV1D_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONV2D_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONV2D_TRANSPOSE_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONVERT_TO_TENSOR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.COS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.COSH;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CTC_DECODE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CUMSUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_APPLY_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_BATCH_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_BUCKET_BY_SEQUENCE_LENGTH_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_CACHE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_CARDINALITY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_CHOOSE_FROM_DATASETS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_CONCATENATE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_ENUMERATE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_FILTER_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_FLAT_MAP_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_FROM_GENERATOR_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_FROM_TENSORS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_FROM_TENSOR_SLICES_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_GROUP_BY_WINDOW_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_GROUP_WINDOW_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_INTERLEAVE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_LIST_FILES_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_MAP_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_PADDED_BATCH_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_PREFETCH_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_RANDOM_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_RANGE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_REDUCE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_REJECTION_RESAMPLE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_REPEAT_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_SAMPLE_FROM_DATASETS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_SCAN_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_SHARD_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_SHUFFLE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_SKIP_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_TAKE_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_UNBATCH_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_WINDOW_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_WITH_OPTIONS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_ZIP_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DECODE_RAW;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DENSE_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DIAG;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DIAG_PART;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DIRECTORY_ITERATOR_IMAGES_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DIRECTORY_ITERATOR_LABELS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DIVIDE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EINSUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EMBEDDING_LAYER_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EMBEDDING_LOOKUP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EQUAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ERF;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ERFC;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EXP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EXPAND_DIMS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EXPM1;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EXTRACT_PATCHES;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EYE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FASHION_MNIST_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FASHION_MNIST_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FASHION_MNIST_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FASHION_MNIST_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FILL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FIXED_LEN_FEATURE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FLATTEN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FLATTEN_LAYER_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FLIP_LEFT_RIGHT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FLIP_UP_DOWN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FLOOR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_NESTED_ROW_LENGTHS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_NESTED_ROW_SPLITS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_NESTED_VALUE_ROWIDS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_ROW_LENGTHS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_ROW_LIMITS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_ROW_SPLITS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_ROW_STARTS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FROM_VALUE_ROWIDS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GAMMA;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GAMMA_OP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GATHER;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GATHER_ND;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GLOBAL_AVERAGE_POOLING_1D_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GLOBAL_MAX_POOLING_1D_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GLOBAL_MAX_POOLING_2D_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GRADIENT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GREATER;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.GREATER_EQUAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IDENTITY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IMAGE_DATA_GENERATOR_FLOW_FROM_DIRECTORY_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IMDB_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IMDB_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IMDB_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IMDB_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.INPUT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.IS_NAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_APPLICATION_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_FLATTEN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_MAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_MEAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_MIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_PROD;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_RESHAPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_SOFTMAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_STD;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_SUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_BACKEND_VAR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_CONCATENATE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LEAKY_RELU;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LESS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LESS_EQUAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LINSPACE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LIST_FILES_DATASET_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOG;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOG1P;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOGICAL_NOT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOG_SOFTMAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOOKUP_TABLE_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MAP_FN_ELEMENT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MATMUL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MATRIX_TRANSPOSE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MAXIMUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MAX_POOL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MESHGRID;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MINIMUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MNIST_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MNIST_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MNIST_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MNIST_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MODEL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MODEL_ADD_WEIGHT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MODEL_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.MULTIPLY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.NDARRAY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.NEGATIVE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.NORMAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.NORMAL_OP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.NOT_EQUAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ONES;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ONES_LIKE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ONE_HOT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.PLACEHOLDER;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.POISSON;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.POISSON_OP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.POW;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RAGGED_CONSTANT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RAGGED_RANGE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RAGGED_TO_TENSOR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RAGGED_VALUES;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RANDOM_CATEGORICAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RANDOM_CROP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RANDOM_FLIP_LEFT_RIGHT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RANDOM_NORMAL_INIT_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RANGE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RANK;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.READ_DATA_SETS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RECIPROCAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_ALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_ANY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_LOGSUMEXP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_MAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_MEAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_MIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_PROD;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REDUCE_SUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RELU;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REPEAT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REUTERS_X_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REUTERS_X_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REUTERS_Y_TEST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REUTERS_Y_TRAIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.REVERSE_SEQUENCE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RNN_CELL_STEP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RNN_SEQUENCE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RNN_STEP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ROUND;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RSQRT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SCATTER_ND;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEGMENT_MAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEGMENT_MEAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEGMENT_MIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEGMENT_PROD;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEGMENT_SUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEQUENCE_MASK;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SEQUENTIAL_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SHAPE_OF;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SIGMOID;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SIGN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SIN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SINH;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SIZE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SLICE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SOFTMAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SOFTMAX_CROSS_ENTROPY_WITH_LOGITS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SOFTPLUS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SOFTSIGN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_ADD;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_CATEGORICAL_CROSSENTROPY;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_CATEGORICAL_CROSSENTROPY_CALL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_DENSE_MATMUL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_EYE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_FROM_DENSE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_REORDER;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_TENSOR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_TO_DENSE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPLIT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SQRT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SQUARE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SQUEEZE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STACK;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STOP_GRADIENT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STRATEGY_REDUCE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STRINGS_SPLIT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STRINGS_TO_HASH_BUCKET;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STRINGS_TO_HASH_BUCKET_FAST;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STRINGS_TO_HASH_BUCKET_STRONG;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SUBTRACT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSORDOT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_ARRAY_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_SCATTER_ND_UPDATE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TEXT_LINE_DATASET_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TFDS_DATASET_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TFRECORD_DATASET_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TF_RESHAPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TILE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TOP_K;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TRACE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TRANSPOSE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TRUNCATED_NORMAL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TRUNCATED_NORMAL_METHOD_NAME;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TRUNCATED_NORMAL_OP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNIFORM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNIFORM_OP;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNPACK_X_Y_SAMPLE_WEIGHT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNSORTED_SEGMENT_MAX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNSORTED_SEGMENT_MEAN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNSORTED_SEGMENT_SUM;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNSTACK;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.VARIABLE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.VAR_LEN_FEATURE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.WHERE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ZEROS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ZEROS_LIKE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.ZERO_PADDING_2D_CALL;
import static com.ibm.wala.cast.python.types.PythonTypes.SLICE_BUILTIN;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.parseIntOrNull;
import static com.ibm.wala.cast.python.util.Util.sanitize;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;
import static java.util.Map.entry;
import static java.util.logging.Logger.getLogger;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.CAstBinaryOp;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.CallInputKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.DescriptorKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.ElementMirrorKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.FunctionResultKey;
import com.ibm.wala.cast.python.ir.PythonBinaryOp;
import com.ibm.wala.cast.python.ml.types.LibrosaTypes;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.OpenCvTypes;
import com.ibm.wala.cast.python.ml.types.ScipyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.HeapModel;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.ReturnValueKey;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.debug.UnimplementedError;
import com.ibm.wala.util.graph.Graph;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.LinkedList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Queue;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Function;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * A factory for creating TensorGenerator instances based on the called TensorFlow function.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class TensorGeneratorFactory {

  /** Logger for this class. */
  private static final Logger LOGGER = getLogger(TensorGeneratorFactory.class.getName());

  /** Attributes of `tf.Tensor` that do not represent tensor elements. */
  private static final Set<String> NON_TENSOR_ATTRIBUTES =
      Set.of(
          "value_index",
          "dtype",
          "shape",
          "ndim",
          "name",
          "graph",
          "op",
          "device",
          "consumers",
          // A bound method, which `t.numpy()` calls (wala/ML#1105).
          "numpy");

  /**
   * The types the summaries allocate for a tensor value, as opposed to another library object: a
   * class or function object, a dataset, a model, a dtype or a static shape. A comparison counts an
   * allocation in an operand's points-to set as evidence of a tensor only when it is of one of
   * these (wala/ML#1074, wala/ML#1084).
   */
  static final Set<TypeReference> TENSOR_VALUE_TYPES =
      Set.of(
          TensorFlowTypes.TENSOR_TYPE,
          TensorFlowTypes.VARIABLES_VARIABLE,
          TensorFlowTypes.SPARSE_TENSOR_TYPE,
          TensorFlowTypes.NDARRAY_TYPE,
          NumpyTypes.NDARRAY_TYPE);

  /**
   * Whether a called function is one of the methods of a {@code tf.TensorArray} that read tensors
   * back from it.
   *
   * @param calledFunction The called function's type.
   * @return {@code true} iff it is one of {@link
   *     com.ibm.wala.cast.python.ml.types.TensorFlowTypes#TENSOR_ARRAY_READS}.
   */
  private static boolean isTensorArrayRead(TypeReference calledFunction) {
    for (TypeReference read : TENSOR_ARRAY_READS) if (isType(calledFunction, read)) return true;
    return false;
  }

  /**
   * Whether a called function is the {@code lookup} method of a {@code tf.lookup} table
   * (wala/ML#1361).
   *
   * @param calledFunction The called function's type.
   * @return {@code true} iff it is one of {@link
   *     com.ibm.wala.cast.python.ml.types.TensorFlowTypes#LOOKUP_TABLE_READS}.
   */
  private static boolean isLookupTableRead(TypeReference calledFunction) {
    for (TypeReference read : LOOKUP_TABLE_READS) if (isType(calledFunction, read)) return true;
    return false;
  }

  /**
   * Registry of property-name → generator-constructor mappings used by the duck-typing dispatch
   * path in {@link #getGenerator(PointsToSetVariable, PropagationCallGraphBuilder)}. When an invoke
   * instruction's function object came from a {@link PythonPropertyRead} whose member is the
   * constant string key of this map, the factory constructs the corresponding generator regardless
   * of whether WALA resolved the call target to a concrete summary. This reflects Python's dynamic
   * attribute dispatch semantics: {@code x.method_name(...)} resolves by name even when the
   * receiver's static type is unknown.
   *
   * <p>Register a new entry when adding a {@code TensorGenerator} that represents an instance
   * method whose receiver's type may not be statically known at the call site — typical for methods
   * on values that flow through slice operations, tuple destructuring, or other unsummarized
   * property reads. See wala/ML#356 for the broader context.
   */
  private static final Map<String, Function<PointsToSetVariable, TensorGenerator>>
      PROPERTY_NAME_GENERATORS =
          Map.ofEntries(
              entry(ASTYPE_METHOD_NAME, AstypeOperation::new),
              // `x.tolist()` on slice results and other unsummarized property reads (wala/ML#796).
              entry(TOLIST_METHOD_NAME, TolistOperation::new),
              // wala/ML#449: `tf.random.truncated_normal(...)` doesn't reach the per-class
              // `isType` checks because `calledFunction` resolves to generic `LCodeBody`
              // rather than the specific `TRUNCATED_NORMAL`/`TRUNCATED_NORMAL_OP` class.
              // Duck-typing the property name catches it before the `ReadDataFallback`
              // fallback would.
              entry(TRUNCATED_NORMAL_METHOD_NAME, TruncatedNormal::new));

  /**
   * Resolves the {@link TypeReference} for the function call associated with the given source.
   *
   * <p>This method employs a multi-staged approach:
   *
   * <ol>
   *   <li>If the source represents a local variable (via {@link LocalPointerKey}):
   *       <ul>
   *         <li>If the variable is defined by an invoke instruction, it attempts to resolve the
   *             target's type.
   *         <li>Special handling is provided for calls to generic containers like {@code LCodeBody}
   *             or {@code LRoot}: it inspects the points-to set of the call's receiver (the actual
   *             function object being invoked) to determine the specific concrete type.
   *         <li>If not an invoke, it defaults to the declaring class of the method where the
   *             variable resides.
   *       </ul>
   *   <li>If the source represents a return value (via {@link ReturnValueKey}), it uses the
   *       declaring class of the corresponding method.
   *   <li>As a final fallback, it delegates to {@link Util#getFunction(PointsToSetVariable)}.
   * </ol>
   *
   * @param source the points-to set variable representing the source of the function call
   * @param builder the propagation call graph builder used for the analysis
   * @return the resolved {@link TypeReference}, or {@code null} if it cannot be resolved.
   */
  private static TypeReference getFunction(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    PointerKey k = source.getPointerKey();
    if (k instanceof LocalPointerKey) {
      LocalPointerKey lpk = (LocalPointerKey) k;
      CGNode node = lpk.getNode();
      int vn = lpk.getValueNumber();
      SSAInstruction def = node.getDU().getDef(vn);

      if (def instanceof SSAAbstractInvokeInstruction) {
        SSAAbstractInvokeInstruction call = (SSAAbstractInvokeInstruction) def;
        TypeReference declaredClass = call.getCallSite().getDeclaredTarget().getDeclaringClass();
        if (declaredClass.getName().toString().equals("LCodeBody")
            || declaredClass.getName().toString().equals("LRoot")) {
          // The call target is generic. We inspect the points-to set of the invoked function object
          // (at index 0) to resolve the actual concrete type.
          int funcVn = call.getUse(0);
          PointerKey funcKey =
              builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, funcVn);
          for (InstanceKey ik :
              excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(funcKey))) {
            TypeReference allocated = allocatedType(ik);
            if (allocated != null) return allocated;
          }
        }
        return declaredClass;
      } else if (def instanceof SSABinaryOpInstruction) {
        SSABinaryOpInstruction binOp = (SSABinaryOpInstruction) def;
        if (binOp.getOperator() == IBinaryOpInstruction.Operator.ADD) {
          return ADD.getDeclaringClass();
        } else if (binOp.getOperator() == IBinaryOpInstruction.Operator.SUB) {
          return SUBTRACT.getDeclaringClass();
        } else if (binOp.getOperator() == IBinaryOpInstruction.Operator.MUL) {
          return MULTIPLY.getDeclaringClass();
        } else if (binOp.getOperator() == IBinaryOpInstruction.Operator.DIV) {
          return DIVIDE.getDeclaringClass();
        } else if (binOp.getOperator() == PythonBinaryOp.MATMUL) {
          // `@` is `tf.matmul` on tensors (wala/ML#1418).
          return MATMUL.getDeclaringClass();
        } else if (binOp.getOperator() instanceof CAstBinaryOp) {
          // A comparison operator is the corresponding comparison call (wala/ML#1074). The front
          // end lowers `is` and `is not` as `==` and `!=` too; the comparison arm declines those on
          // `None`, and on operands that are not tensors.
          switch ((CAstBinaryOp) binOp.getOperator()) {
            case EQ:
              return EQUAL.getDeclaringClass();
            case NE:
              return NOT_EQUAL.getDeclaringClass();
            case LT:
              return LESS.getDeclaringClass();
            case LE:
              return LESS_EQUAL.getDeclaringClass();
            case GT:
              return GREATER.getDeclaringClass();
            case GE:
              return GREATER_EQUAL.getDeclaringClass();
            default:
              break;
          }
        }
        // TODO: Handle other operators:
        // - Modulo (%): tf.math.mod (IBinaryOpInstruction.Operator.REM)
        // - Power (**): tf.math.pow
        // - Bitwise (&, |, ^): tf.bitwise operations
      }
      return lpk.getNode().getMethod().getDeclaringClass().getReference();
    } else if (k instanceof ReturnValueKey) {
      return ((ReturnValueKey) k).getNode().getMethod().getDeclaringClass().getReference();
    } else if (k instanceof AllocationSiteInNode) {
      return ((AllocationSiteInNode) k).concreteType().getReference();
    }
    return Util.getFunction(source);
  }

  /**
   * Whether the called function is the {@code __call__} of a Keras layer whose output carries the
   * input's shape and dtype unchanged (wala/ML#840).
   *
   * @param calledFunction The called function's type.
   * @return {@code true} iff it is one of the shape-preserving layer calls.
   */
  private static boolean isShapePreservingLayerCall(TypeReference calledFunction) {
    return TensorFlowTypes.SHAPE_PRESERVING_LAYER_CALLS.stream()
        .anyMatch(m -> isType(calledFunction, m.getDeclaringClass()));
  }

  /**
   * Whether the called function is the {@code __call__} of a 2-D window-pooling Keras layer
   * (wala/ML#840).
   *
   * @param calledFunction The called function's type.
   * @return {@code true} iff it is one of the 2-D pooling layer calls.
   */
  private static boolean isPooling2DLayerCall(TypeReference calledFunction) {
    return TensorFlowTypes.POOLING_2D_LAYER_CALLS.stream()
        .anyMatch(m -> isType(calledFunction, m.getDeclaringClass()));
  }

  /**
   * Whether the called function is the {@code __call__} of a recurrent Keras layer (wala/ML#840).
   * {@code Bidirectional} is not among them: it dispatches separately, since its parameters live on
   * the wrapped layer.
   *
   * @param calledFunction The called function's type.
   * @return {@code true} iff it is one of the recurrent layer calls.
   */
  private static boolean isRecurrentLayerCall(TypeReference calledFunction) {
    return TensorFlowTypes.RECURRENT_LAYER_CALLS.stream()
        .anyMatch(m -> isType(calledFunction, m.getDeclaringClass()));
  }

  /**
   * Checks if the given type reference matches the expected type reference by name.
   *
   * @param tr the type reference to check
   * @param expected the expected type reference
   * @return {@code true} if the type reference names are equal, {@code false} otherwise or if
   *     either is null
   */
  private static boolean isType(TypeReference tr, TypeReference expected) {
    if (tr == null || expected == null) return false;
    if (tr.getName() == expected.getName()) return true;
    return spelling(tr.getName()).equals(spelling(expected.getName()));
  }

  /**
   * Each type name's spelled-out string, built once. The dispatch chain compares a call's type
   * against well over a hundred arms by name, and {@link TypeName#toString} assembles a fresh
   * string from the name's atoms on every call, so a dispatch built hundreds of strings.
   */
  private static final Map<TypeName, String> SPELLINGS = new ConcurrentHashMap<>();

  private static String spelling(TypeName name) {
    return SPELLINGS.computeIfAbsent(name, TypeName::toString);
  }

  /**
   * The shared source/manual dispatch chain (wala/ML#760). Every arm here serves both anchorings by
   * naming both construction forms through {@link GeneratorAnchor#makeGenerator}, so an operation
   * registered for call-site dispatch cannot silently lack its node-anchored form (the
   * wala/ML#757/wala/ML#759 delegation dead-end class). Arms migrate here from the two
   * anchor-specific chains family by family; new operations register here. Anchor-specific concerns
   * stay expressible by matching the anchor kind (e.g. the wala/ML#451 gate below applies only to
   * source anchorings).
   *
   * @param anchor The anchoring to construct for.
   * @return The generator, or {@code null} when no shared arm matches and the caller's residual
   *     chain should dispatch.
   */
  static TensorGenerator dispatchShared(GeneratorAnchor anchor) {
    TypeReference type = anchor.declaredType();

    // `np.transpose` and `ndarray.transpose` share one generator with a form flag, since the two
    // forms differ in argument geometry: the function form binds its input at position 0 and
    // `axes` at 1, the method form binds `axes` at 0 and reads its input from the receiver.
    // Registered here so one entry serves both dispatch routes (wala/ML#835).
    if (isType(type, NumpyTypes.NP_TRANSPOSE.getDeclaringClass()))
      return anchor.makeGenerator(s -> new NpTranspose(s, false), n -> new NpTranspose(n, false));
    if (isType(type, NumpyTypes.NDARRAY_TRANSPOSE.getDeclaringClass()))
      return anchor.makeGenerator(s -> new NpTranspose(s, true), n -> new NpTranspose(n, true));

    // The matrices `tf_sparse` makes, and its methods' results (wala/ML#1418), registered here so
    // one entry serves both dispatch routes: a matrix whose value reaches an operand is read by
    // producer delegation from the summary that allocates it.
    if (isType(type, TfSparseTypes.SPARSE_MATRIX_CONSTRUCTOR))
      return anchor.makeGenerator(TfSparseMatrix::new, TfSparseMatrix::new);
    if (isType(type, TfSparseTypes.EYE))
      return anchor.makeGenerator(TfSparseEye::new, TfSparseEye::new);
    if (isType(type, TfSparseTypes.DIAGS))
      return anchor.makeGenerator(TfSparseDiags::new, TfSparseDiags::new);
    if (isType(type, TfSparseTypes.CONCAT))
      return anchor.makeGenerator(TfSparseConcat::new, TfSparseConcat::new);
    if (isType(type, TfSparseTypes.DROPOUT))
      return anchor.makeGenerator(TfSparseDropout::new, TfSparseDropout::new);
    if (isType(type, TfSparseTypes.TRANSPOSE))
      return anchor.makeGenerator(TfSparseTranspose::new, TfSparseTranspose::new);
    if (isType(type, TfSparseTypes.TO_DENSE))
      return anchor.makeGenerator(TfSparseToDense::new, TfSparseToDense::new);

    // `SparseMatrix.matmul` of `tf_sparse`, the dense product of a sparse matrix and a dense tensor
    // (wala/ML#1418), registered here so one entry serves both dispatch routes.
    if (isType(type, TfSparseTypes.SPARSE_MATRIX_MATMUL.getDeclaringClass()))
      return anchor.makeGenerator(SparseMatrixMatmul::new, SparseMatrixMatmul::new);

    // The waveform `librosa.load` reads (wala/ML#1434), registered here so one entry serves both
    // dispatch routes.
    if (isType(type, LibrosaTypes.WAVEFORM.getDeclaringClass()))
      return anchor.makeGenerator(LibrosaWaveform::new, LibrosaWaveform::new);

    // The images OpenCV's `cv2` reads and converts (wala/ML#1478), registered here so one entry
    // serves both dispatch routes.
    if (isType(type, OpenCvTypes.IMREAD)
        || isType(type, OpenCvTypes.CVT_COLOR)
        || isType(type, OpenCvTypes.RESIZE))
      return anchor.makeGenerator(OpenCvImage::new, OpenCvImage::new);

    // The arrays a `tf.lite.Interpreter` gives a program (wala/ML#1489), registered here so one
    // entry serves both dispatch routes.
    if (isType(type, TensorFlowTypes.INTERPRETER_TENSORS)
        || isType(type, TensorFlowTypes.INTERPRETER_GET_TENSOR))
      return anchor.makeGenerator(
          s -> new InterpreterArray(s, false), n -> new InterpreterArray(n, false));
    if (isType(type, TensorFlowTypes.INTERPRETER_DETAILS_SHAPE))
      return anchor.makeGenerator(
          s -> new InterpreterArray(s, true), n -> new InterpreterArray(n, true));

    // The step an optimizer passes to its learning-rate schedule (wala/ML#1050). Registered here so
    // one entry serves both dispatch routes.
    if (isType(type, TensorFlowTypes.LEARNING_RATE_STEP.getDeclaringClass()))
      return anchor.makeGenerator(LearningRateStep::new, LearningRateStep::new);

    // The step count a `TensorBoard` callback passes to the learning-rate schedule (wala/ML#1341).
    if (isType(type, TensorFlowTypes.OPTIMIZER_ITERATIONS.getDeclaringClass()))
      return anchor.makeGenerator(OptimizerIterations::new, OptimizerIterations::new);

    // The Sequential registrations live here so one entry serves both dispatch routes
    // (wala/ML#817): the constructor type takes the `Model` treatment, and the instance's call
    // node — `Sequential/__call__`, not `Model/__call__` — takes the layer-list fold, which is the
    // model-call treatment plus the forward chain a `Sequential` keeps in its list rather than in
    // constructor arguments (wala/ML#832).
    if (isType(type, TensorFlowTypes.SEQUENTIAL.getDeclaringClass()))
      return anchor.makeGenerator(Model::new, Model::new);
    if (isType(type, SEQUENTIAL_CALL.getDeclaringClass()))
      return anchor.makeGenerator(SequentialCall::new, SequentialCall::new);

    // The model summary's `call`, which applying a subclass instance that does not override `call`
    // runs (wala/ML#1128), registered here so one entry serves both dispatch routes.
    if (isType(type, TensorFlowTypes.MODEL_KERAS_CALL.getDeclaringClass()))
      return anchor.makeGenerator(InheritedModelCall::new, InheritedModelCall::new);

    if (isType(type, MULTIPLY.getDeclaringClass())
        || isType(type, ADD.getDeclaringClass())
        || isType(type, SUBTRACT.getDeclaringClass())
        || isType(type, DIVIDE.getDeclaringClass())
        || isType(type, ATAN2.getDeclaringClass())
        || isType(type, MAXIMUM.getDeclaringClass())
        || isType(type, MINIMUM.getDeclaringClass())
        || isType(type, POW.getDeclaringClass())) {
      // For SSABinaryOp sources (`a - b` rather than `tf.subtract(a, b)`), gate
      // ElementWiseOperation dispatch on at least one operand showing tensor
      // evidence — see {@link #operandHasTensorEvidence} for the three-axis
      // definition (implicit PK / structural `tryGetGenerator` resolution /
      // non-`ConstantKey` PTS content). Without this gate, every Python-int
      // arithmetic expression (e.g. `n - 1` in a recursive function whose only
      // call sites pass ints) gets classified as a tensor — `getDataflowSources`
      // adds every binary-op result as a candidate source, and EWO's "always a
      // tensor" assumption turns Integer constants in operand PTS into INT32
      // dtypes, which then back-propagate to parameters via the PA assignment
      // graph at the recursive-call edge. The TF-API path (`tf.add(...)`, etc.)
      // is unaffected: those are SSAAbstractInvoke, not SSABinaryOp, so the
      // structural check below skips them. A manual anchoring is by construction
      // an API synthetic's allocating node, so the gate does not apply. See
      // wala/ML#451.
      if (anchor instanceof GeneratorAnchor.SourceAnchor sourceAnchor
          && isBinopWithoutTensorOperand(
              sourceAnchor.source(), sourceAnchor.builder(), sourceAnchor.visited())) {
        LOGGER.fine(
            () ->
                "Rejecting ElementWiseOperation dispatch — no operand has tensor"
                    + " evidence. source="
                    + describe(sourceAnchor.source()));
        throw new IllegalArgumentException(
            "Binary op with no tensor operand: " + describe(sourceAnchor.source()) + ".");
      }
      return anchor.makeGenerator(ElementWiseOperation::new, ElementWiseOperation::new);
    }

    if (isType(type, REDUCE_MEAN.getDeclaringClass()))
      return anchor.makeGenerator(ReduceMean::new, ReduceMean::new);
    if (isType(type, REDUCE_MAX.getDeclaringClass()))
      return anchor.makeGenerator(ReduceMax::new, ReduceMax::new);
    if (isType(type, REDUCE_MIN.getDeclaringClass()))
      return anchor.makeGenerator(ReduceMin::new, ReduceMin::new);
    if (isType(type, REDUCE_PROD.getDeclaringClass()))
      return anchor.makeGenerator(ReduceProd::new, ReduceProd::new);
    if (isType(type, REDUCE_LOGSUMEXP.getDeclaringClass()))
      return anchor.makeGenerator(ReduceLogSumExp::new, ReduceLogSumExp::new);
    if (isType(type, REDUCE_ALL.getDeclaringClass()))
      return anchor.makeGenerator(ReduceAll::new, ReduceAll::new);
    if (isType(type, REDUCE_ANY.getDeclaringClass()))
      return anchor.makeGenerator(ReduceAny::new, ReduceAny::new);
    if (isType(type, IS_NAN.getDeclaringClass()))
      return anchor.makeGenerator(IsNan::new, IsNan::new);
    if (isType(type, STRATEGY_REDUCE.getDeclaringClass()))
      return anchor.makeGenerator(StrategyReduce::new, StrategyReduce::new);
    if (isType(type, LOGICAL_NOT.getDeclaringClass()))
      return anchor.makeGenerator(LogicalNot::new, LogicalNot::new);
    if (isType(type, REDUCE_SUM.getDeclaringClass()))
      return anchor.makeGenerator(ReduceSum::new, ReduceSum::new);
    if (isType(type, KERAS_BACKEND_MEAN.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendMean::new, KerasBackendMean::new);
    if (isType(type, KERAS_BACKEND_VAR.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendVariance::new, KerasBackendVariance::new);
    if (isType(type, KERAS_BACKEND_STD.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendVariance::new, KerasBackendVariance::new);
    if (isType(type, KERAS_BACKEND_SUM.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendReduction::new, KerasBackendReduction::new);
    if (isType(type, KERAS_BACKEND_MAX.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendReduction::new, KerasBackendReduction::new);
    if (isType(type, KERAS_BACKEND_MIN.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendReduction::new, KerasBackendReduction::new);
    if (isType(type, KERAS_BACKEND_PROD.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendReduction::new, KerasBackendReduction::new);
    if (isType(type, KERAS_BACKEND_RESHAPE.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendReshape::new, KerasBackendReshape::new);
    if (isType(type, KERAS_BACKEND_FLATTEN.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendFlatten::new, KerasBackendFlatten::new);
    if (isType(type, KERAS_BACKEND_SOFTMAX.getDeclaringClass()))
      return anchor.makeGenerator(KerasBackendSoftmax::new, KerasBackendSoftmax::new);

    if (isType(type, EQUAL.getDeclaringClass())
        || isType(type, NOT_EQUAL.getDeclaringClass())
        || isType(type, LESS.getDeclaringClass())
        || isType(type, LESS_EQUAL.getDeclaringClass())
        || isType(type, GREATER.getDeclaringClass())
        || isType(type, GREATER_EQUAL.getDeclaringClass())) {
      // A comparison operator, as opposed to the call, gives a Python `bool` on operands that are
      // not tensors, such as `i < n` on Python ints or `x is None` (wala/ML#1074). The call's
      // result is not an operator's, so the gate passes it.
      if (anchor instanceof GeneratorAnchor.SourceAnchor sourceAnchor
          && isComparisonWithoutTensorOperand(
              sourceAnchor.source(), sourceAnchor.builder(), sourceAnchor.visited())) {
        LOGGER.fine(
            () ->
                "Rejecting ComparisonOperation dispatch — no tensor operand. source="
                    + describe(sourceAnchor.source()));
        throw new IllegalArgumentException(
            "Comparison with no tensor operand: " + describe(sourceAnchor.source()) + ".");
      }
      return anchor.makeGenerator(ComparisonOperation::new, ComparisonOperation::new);
    }

    if (isType(type, SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.getDeclaringClass())
        || isType(type, SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.getDeclaringClass()))
      return anchor.makeGenerator(SoftmaxCrossEntropy::new, SoftmaxCrossEntropy::new);

    if (isType(type, CATEGORICAL_CROSSENTROPY.getDeclaringClass()))
      return anchor.makeGenerator(KerasLossFunction::new, KerasLossFunction::new);
    if (isType(type, BINARY_CROSSENTROPY.getDeclaringClass()))
      return anchor.makeGenerator(BinaryKerasLossFunction::new, BinaryKerasLossFunction::new);
    if (isType(type, SPARSE_CATEGORICAL_CROSSENTROPY.getDeclaringClass()))
      return anchor.makeGenerator(SparseKerasLossFunction::new, SparseKerasLossFunction::new);

    if (isType(type, SPARSE_TENSOR.getDeclaringClass()))
      return anchor.makeGenerator(SparseTensor::new, SparseTensor::new);
    if (isType(type, SPARSE_ADD.getDeclaringClass()))
      return anchor.makeGenerator(SparseAdd::new, SparseAdd::new);
    if (isType(type, SPARSE_FROM_DENSE.getDeclaringClass()))
      return anchor.makeGenerator(SparseFromDense::new, SparseFromDense::new);
    if (isType(type, SPARSE_TO_DENSE.getDeclaringClass()))
      return anchor.makeGenerator(SparseToDense::new, SparseToDense::new);
    if (isType(type, SPARSE_REORDER.getDeclaringClass()))
      return anchor.makeGenerator(SparseReorder::new, SparseReorder::new);
    if (isType(type, SPARSE_DENSE_MATMUL.getDeclaringClass()))
      return anchor.makeGenerator(SparseDenseMatMul::new, SparseDenseMatMul::new);
    if (isType(type, SPARSE_EYE.getDeclaringClass()))
      return anchor.makeGenerator(SparseEye::new, SparseEye::new);

    if (isType(type, RAGGED_CONSTANT.getDeclaringClass()))
      return anchor.makeGenerator(RaggedConstant::new, RaggedConstant::new);
    if (isType(type, RAGGED_RANGE.getDeclaringClass()))
      return anchor.makeGenerator(RaggedRange::new, RaggedRange::new);
    if (isType(type, FROM_VALUE_ROWIDS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromValueRowIds::new, RaggedFromValueRowIds::new);
    if (isType(type, FROM_ROW_STARTS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromRowStarts::new, RaggedFromRowStarts::new);
    if (isType(type, FROM_ROW_SPLITS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromRowSplits::new, RaggedFromRowSplits::new);
    if (isType(type, FROM_ROW_LENGTHS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromRowLengths::new, RaggedFromRowLengths::new);
    if (isType(type, FROM_NESTED_ROW_LENGTHS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromNestedRowLengths::new, RaggedFromNestedRowLengths::new);
    if (isType(type, FROM_NESTED_ROW_SPLITS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromNestedRowSplits::new, RaggedFromNestedRowSplits::new);
    if (isType(type, FROM_NESTED_VALUE_ROWIDS.getDeclaringClass()))
      return anchor.makeGenerator(
          RaggedFromNestedValueRowIds::new, RaggedFromNestedValueRowIds::new);
    if (isType(type, FROM_ROW_LIMITS.getDeclaringClass()))
      return anchor.makeGenerator(RaggedFromRowLimits::new, RaggedFromRowLimits::new);

    // The NumPy scalar types and the legacy `np.random` draws (wala/ML#827). Both families
    // allocate a plain `Lnumpy/ndarray`, so producer delegation reaches them only through the
    // manual form, and both are written at call sites, so seeding reaches them only through the
    // source form; registering here supplies both at once.
    for (Map.Entry<TypeReference, DType> scalarType : NumpyTypes.SCALAR_TYPE_TO_DTYPE.entrySet())
      if (isType(type, scalarType.getKey())) {
        DType dtype = scalarType.getValue();
        return anchor.makeGenerator(
            source -> new NpScalarType(source, dtype), node -> new NpScalarType(node, dtype));
      }

    if (isType(type, NumpyTypes.RANDOM_RANDN.getDeclaringClass())
        || isType(type, NumpyTypes.RANDOM_RAND.getDeclaringClass()))
      return anchor.makeGenerator(NpRandomVariadicDraw::new, NpRandomVariadicDraw::new);

    if (isType(type, NumpyTypes.RANDOM_NORMAL.getDeclaringClass())
        || isType(type, NumpyTypes.RANDOM_UNIFORM.getDeclaringClass()))
      return anchor.makeGenerator(NpRandomSizedDraw::new, NpRandomSizedDraw::new);
    // The draws whose only parameter is `size` (wala/ML#1561).
    if (isType(type, NumpyTypes.RANDOM_RANDOM.getDeclaringClass())
        || isType(type, NumpyTypes.RANDOM_RANDOM_SAMPLE.getDeclaringClass()))
      return anchor.makeGenerator(NpRandomSampleDraw::new, NpRandomSampleDraw::new);
    // The integer draw shares the sized-draw generator and differs in dtype only (wala/ML#909).
    if (isType(type, NumpyTypes.RANDOM_RANDINT.getDeclaringClass()))
      return anchor.makeGenerator(NpRandomIntegerDraw::new, NpRandomIntegerDraw::new);
    // `np.arange` and `np.pad` (wala/ML#909): the pad folds its input's extent and its widths as
    // linear terms over the program's own values, which is where a width written against the
    // input's own length cancels; arange alone emits a constant extent only for constant bounds.
    if (isType(type, NumpyTypes.ARANGE.getDeclaringClass()))
      return anchor.makeGenerator(NpArange::new, NpArange::new);
    if (isType(type, NumpyTypes.PAD.getDeclaringClass()))
      return anchor.makeGenerator(NpPad::new, NpPad::new);
    // `np.expand_dims`, `np.squeeze` and `np.clip` (wala/ML#1308): each allocates its own array,
    // so a tensor made of one delegates here as a seeded result does.
    if (isType(type, NumpyTypes.NP_EXPAND_DIMS.getDeclaringClass()))
      return anchor.makeGenerator(NpExpandDims::new, NpExpandDims::new);
    if (isType(type, NumpyTypes.NP_SQUEEZE.getDeclaringClass()))
      return anchor.makeGenerator(NpSqueeze::new, NpSqueeze::new);
    if (isType(type, NumpyTypes.NP_CLIP.getDeclaringClass()))
      return anchor.makeGenerator(NpClip::new, NpClip::new);
    // `np.cumsum` (wala/ML#954): the running sum's shape and the promoted dtype of its input.
    if (isType(type, NumpyTypes.CUMSUM.getDeclaringClass()))
      return anchor.makeGenerator(NpCumsum::new, NpCumsum::new);
    // A `np.finfo` attribute (wala/ML#907): a rank-0 array of the queried type, so a tensor scaled
    // by one keeps its shape through the broadcast instead of losing it to an opaque operand.
    if (isType(type, NumpyTypes.FINFO_VALUE.getDeclaringClass()))
      return anchor.makeGenerator(NpFinfoValue::new, NpFinfoValue::new);

    // Dispatched through the shared table, so the source and manual arms are registered together
    // rather than one at a time (the tandem-registration rule).
    if (isType(type, NumpyTypes.RANDOM_PERMUTATION.getDeclaringClass()))
      return anchor.makeGenerator(NpPermutation::new, NpPermutation::new);
    // The array constructors and reductions a data-preparation prefix builds its arrays with
    // (wala/ML#1008).
    if (isType(type, NumpyTypes.RANDOM_CHOICE.getDeclaringClass()))
      return anchor.makeGenerator(NpRandomChoice::new, NpRandomChoice::new);
    if (isType(type, NumpyTypes.RANDOM_MULTIVARIATE_NORMAL.getDeclaringClass()))
      return anchor.makeGenerator(NpRandomMultivariateNormal::new, NpRandomMultivariateNormal::new);
    if (isType(type, NumpyTypes.OUTER.getDeclaringClass()))
      return anchor.makeGenerator(NpOuter::new, NpOuter::new);
    if (isType(type, NumpyTypes.APPEND.getDeclaringClass()))
      return anchor.makeGenerator(NpAppend::new, NpAppend::new);
    if (isType(type, NumpyTypes.STACK.getDeclaringClass()))
      return anchor.makeGenerator(NpStack::new, NpStack::new);
    // The Keras utility `pad_sequences`, which pads in NumPy (wala/ML#1390).
    if (isType(type, TensorFlowTypes.PAD_SEQUENCES_TYPE))
      return anchor.makeGenerator(PadSequences::new, PadSequences::new);
    // One output of a Keras model's `predict`, a NumPy array (wala/ML#1535).
    if (isType(type, TensorFlowTypes.KERAS_PREDICT_OUTPUT_TYPE))
      return anchor.makeGenerator(KerasPredictOutput::new, KerasPredictOutput::new);
    if (isType(type, NumpyTypes.REPEAT.getDeclaringClass()))
      return anchor.makeGenerator(NpRepeat::new, NpRepeat::new);
    if (isType(type, NumpyTypes.DIAG.getDeclaringClass()))
      return anchor.makeGenerator(NpDiag::new, NpDiag::new);
    if (isType(type, NumpyTypes.MEAN.getDeclaringClass()))
      return anchor.makeGenerator(
          source -> new NpMean(source, false), node -> new NpMean(node, false));
    if (isType(type, NumpyTypes.STD.getDeclaringClass()))
      return anchor.makeGenerator(
          source -> new NpMean(source, true), node -> new NpMean(node, true));

    // `enumerate` carries index/tuple element semantics its generator models; the manual-side
    // DATA_PACKAGE_PREFIX catch-all would otherwise swallow it into a plain pass-through
    // DatasetGenerator (the wala/ML#759 mis-dispatch class).
    if (isType(type, DATASET_ENUMERATE_TYPE))
      return anchor.makeGenerator(DatasetEnumerateGenerator::new, DatasetEnumerateGenerator::new);
    // A resampled element pairs a class with the receiver's element as an enumerated one pairs an
    // index with it (wala/ML#1214).
    if (isType(type, DATASET_REJECTION_RESAMPLE_TYPE))
      return anchor.makeGenerator(
          DatasetRejectionResampleGenerator::new, DatasetRejectionResampleGenerator::new);

    if (isType(type, ACOSH.getDeclaringClass()))
      return anchor.makeGenerator(Acosh::new, Acosh::new);
    if (isType(type, ASIN.getDeclaringClass())) return anchor.makeGenerator(Asin::new, Asin::new);
    if (isType(type, ASINH.getDeclaringClass()))
      return anchor.makeGenerator(Asinh::new, Asinh::new);
    if (isType(type, ATAN.getDeclaringClass())) return anchor.makeGenerator(Atan::new, Atan::new);
    if (isType(type, ATANH.getDeclaringClass()))
      return anchor.makeGenerator(Atanh::new, Atanh::new);
    if (isType(type, CEIL.getDeclaringClass())) return anchor.makeGenerator(Ceil::new, Ceil::new);
    if (isType(type, COSH.getDeclaringClass())) return anchor.makeGenerator(Cosh::new, Cosh::new);
    if (isType(type, ERF.getDeclaringClass())) return anchor.makeGenerator(Erf::new, Erf::new);
    if (isType(type, ERFC.getDeclaringClass())) return anchor.makeGenerator(Erfc::new, Erfc::new);
    if (isType(type, EXPM1.getDeclaringClass()))
      return anchor.makeGenerator(Expm1::new, Expm1::new);
    if (isType(type, FLOOR.getDeclaringClass()))
      return anchor.makeGenerator(Floor::new, Floor::new);
    if (isType(type, LOG.getDeclaringClass())) return anchor.makeGenerator(Log::new, Log::new);
    if (isType(type, LOG1P.getDeclaringClass()))
      return anchor.makeGenerator(Log1p::new, Log1p::new);
    if (isType(type, NEGATIVE.getDeclaringClass()))
      return anchor.makeGenerator(Negative::new, Negative::new);
    if (isType(type, RECIPROCAL.getDeclaringClass()))
      return anchor.makeGenerator(Reciprocal::new, Reciprocal::new);
    if (isType(type, ROUND.getDeclaringClass()))
      return anchor.makeGenerator(Round::new, Round::new);
    if (isType(type, SIGN.getDeclaringClass())) return anchor.makeGenerator(Sign::new, Sign::new);
    if (isType(type, SINH.getDeclaringClass())) return anchor.makeGenerator(Sinh::new, Sinh::new);
    if (isType(type, SOFTPLUS.getDeclaringClass()))
      return anchor.makeGenerator(Softplus::new, Softplus::new);
    if (isType(type, SOFTSIGN.getDeclaringClass()))
      return anchor.makeGenerator(Softsign::new, Softsign::new);
    if (isType(type, TAN.getDeclaringClass())) return anchor.makeGenerator(Tan::new, Tan::new);
    if (isType(type, LEAKY_RELU.getDeclaringClass()))
      return anchor.makeGenerator(LeakyRelu::new, LeakyRelu::new);
    if (isType(type, LOG_SOFTMAX.getDeclaringClass()))
      return anchor.makeGenerator(LogSoftmax::new, LogSoftmax::new);
    if (isType(type, AS_STRING.getDeclaringClass()))
      return anchor.makeGenerator(AsString::new, AsString::new);
    if (isType(type, DECODE_RAW.getDeclaringClass()))
      return anchor.makeGenerator(DecodeRaw::new, DecodeRaw::new);
    if (isType(type, STRINGS_SPLIT.getDeclaringClass()))
      return anchor.makeGenerator(StringsSplit::new, StringsSplit::new);
    if (isType(type, STRINGS_TO_HASH_BUCKET_FAST.getDeclaringClass())
        || isType(type, STRINGS_TO_HASH_BUCKET.getDeclaringClass())
        || isType(type, STRINGS_TO_HASH_BUCKET_STRONG.getDeclaringClass()))
      return anchor.makeGenerator(StringToHashBucket::new, StringToHashBucket::new);
    if (isType(type, RAGGED_TO_TENSOR))
      return anchor.makeGenerator(RaggedToTensorMethod::new, RaggedToTensorMethod::new);
    if (isType(type, RAGGED_VALUES))
      return anchor.makeGenerator(RaggedValues::new, RaggedValues::new);
    if (isType(type, ARGMAX.getDeclaringClass()))
      return anchor.makeGenerator(Argmax::new, Argmax::new);
    if (isType(type, ARGMIN.getDeclaringClass()))
      return anchor.makeGenerator(Argmin::new, Argmin::new);
    if (isType(type, ADJOINT.getDeclaringClass()))
      return anchor.makeGenerator(Adjoint::new, Adjoint::new);
    if (isType(type, BOOLEAN_MASK.getDeclaringClass()))
      return anchor.makeGenerator(BooleanMask::new, BooleanMask::new);
    if (isType(type, BROADCAST_TO.getDeclaringClass()))
      return anchor.makeGenerator(BroadcastTo::new, BroadcastTo::new);
    if (isType(type, RANDOM_CROP.getDeclaringClass()))
      return anchor.makeGenerator(RandomCrop::new, RandomCrop::new);
    // `tf.constant` deliberately has NO node-anchored form: its manual-route resolution belongs
    // to the `read_data` synthetic machinery (wala/ML#380), and a node-anchored `Constant` whose
    // literal-value extraction fails composes ⊥ that shadows that path (six elementwise/value-
    // index fixtures regress). The explicit null keeps the omission declared rather than silent.
    if (isType(type, CONSTANT.getDeclaringClass()))
      return anchor.makeGenerator(Constant::new, node -> null);
    if (isType(type, DIAG.getDeclaringClass())) return anchor.makeGenerator(Diag::new, Diag::new);
    if (isType(type, DIAG_PART.getDeclaringClass()))
      return anchor.makeGenerator(DiagPart::new, DiagPart::new);
    if (isType(type, EXTRACT_PATCHES.getDeclaringClass()))
      return anchor.makeGenerator(ExtractPatches::new, ExtractPatches::new);
    if (isType(type, RANDOM_FLIP_LEFT_RIGHT.getDeclaringClass())
        || isType(type, FLIP_LEFT_RIGHT.getDeclaringClass())
        || isType(type, FLIP_UP_DOWN.getDeclaringClass())
        || isType(type, ADJUST_CONTRAST.getDeclaringClass())
        || isType(type, ADJUST_BRIGHTNESS.getDeclaringClass())
        || isType(type, ADJUST_SATURATION.getDeclaringClass())
        || isType(type, ADJUST_HUE.getDeclaringClass()))
      return anchor.makeGenerator(ImageAugmentation::new, ImageAugmentation::new);
    if (isType(type, FLATTEN.getDeclaringClass()))
      return anchor.makeGenerator(Flatten::new, Flatten::new);
    if (isType(type, GATHER.getDeclaringClass()))
      return anchor.makeGenerator(Gather::new, Gather::new);
    if (isType(type, GATHER_ND.getDeclaringClass()))
      return anchor.makeGenerator(GatherNd::new, GatherNd::new);
    if (isType(type, IDENTITY.getDeclaringClass()))
      return anchor.makeGenerator(Identity::new, Identity::new);
    if (isType(type, LINSPACE.getDeclaringClass()))
      return anchor.makeGenerator(Linspace::new, Linspace::new);
    if (isType(type, MATRIX_TRANSPOSE.getDeclaringClass()))
      return anchor.makeGenerator(MatrixTranspose::new, MatrixTranspose::new);
    if (isType(type, MAX_POOL.getDeclaringClass()))
      return anchor.makeGenerator(MaxPool::new, MaxPool::new);
    if (isType(type, MESHGRID.getDeclaringClass()))
      return anchor.makeGenerator(Meshgrid::new, Meshgrid::new);
    if (isType(type, DATASET_CARDINALITY.getDeclaringClass()))
      return anchor.makeGenerator(DatasetCardinality::new, DatasetCardinality::new);
    if (isType(type, RANK.getDeclaringClass())) return anchor.makeGenerator(Rank::new, Rank::new);
    if (isType(type, SEQUENCE_MASK.getDeclaringClass()))
      return anchor.makeGenerator(SequenceMask::new, SequenceMask::new);
    if (isType(type, SHAPE_OF.getDeclaringClass()))
      return anchor.makeGenerator(Shape::new, Shape::new);
    if (isType(type, SIZE.getDeclaringClass())) return anchor.makeGenerator(Size::new, Size::new);
    if (isType(type, SLICE.getDeclaringClass()))
      return anchor.makeGenerator(Slice::new, Slice::new);
    if (isType(type, STACK.getDeclaringClass()))
      return anchor.makeGenerator(Stack::new, Stack::new);
    if (isType(type, STOP_GRADIENT.getDeclaringClass()))
      return anchor.makeGenerator(StopGradient::new, StopGradient::new);
    if (isType(type, TENSOR_SCATTER_ND_UPDATE.getDeclaringClass()))
      return anchor.makeGenerator(TensorScatterNdUpdate::new, TensorScatterNdUpdate::new);
    if (isType(type, TENSORDOT.getDeclaringClass()))
      return anchor.makeGenerator(Tensordot::new, Tensordot::new);
    if (isType(type, TOP_K.getDeclaringClass())) return anchor.makeGenerator(TopK::new, TopK::new);
    if (isType(type, CTC_DECODE.getDeclaringClass()))
      return anchor.makeGenerator(CtcDecode::new, CtcDecode::new);
    if (isType(type, RANDOM_CATEGORICAL.getDeclaringClass()))
      return anchor.makeGenerator(Categorical::new, Categorical::new);
    if (isType(type, TRACE.getDeclaringClass()))
      return anchor.makeGenerator(Trace::new, Trace::new);
    if (isType(type, WHERE.getDeclaringClass()))
      return anchor.makeGenerator(Where::new, Where::new);
    if (isType(type, ZEROS_LIKE.getDeclaringClass()))
      return anchor.makeGenerator(ZerosLike::new, ZerosLike::new);
    if (isType(type, ONES_LIKE.getDeclaringClass()))
      return anchor.makeGenerator(OnesLike::new, OnesLike::new);

    if (isType(type, UNSORTED_SEGMENT_SUM.getDeclaringClass())
        || isType(type, UNSORTED_SEGMENT_MAX.getDeclaringClass())
        || isType(type, UNSORTED_SEGMENT_MEAN.getDeclaringClass()))
      return anchor.makeGenerator(UnsortedSegmentReduction::new, UnsortedSegmentReduction::new);
    if (isType(type, SEGMENT_SUM.getDeclaringClass())
        || isType(type, SEGMENT_MAX.getDeclaringClass())
        || isType(type, SEGMENT_MEAN.getDeclaringClass())
        || isType(type, SEGMENT_MIN.getDeclaringClass())
        || isType(type, SEGMENT_PROD.getDeclaringClass()))
      return anchor.makeGenerator(SegmentReduction::new, SegmentReduction::new);
    if (isType(type, CUMSUM.getDeclaringClass()))
      return anchor.makeGenerator(Cumsum::new, Cumsum::new);
    if (isType(type, ARGSORT.getDeclaringClass()))
      return anchor.makeGenerator(Argsort::new, Argsort::new);

    // The keras dataset loaders also dispatch from the allocation-type prelude of the
    // three-argument createManualGenerator overload; these arms serve the declaring-class and
    // call-site routes (wala/ML#760).
    if (isType(type, MNIST_X_TRAIN))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.X_TRAIN_SHAPE),
          n -> new MnistInputData(n, MnistInputData.X_TRAIN_SHAPE));
    if (isType(type, MNIST_Y_TRAIN))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.Y_TRAIN_SHAPE),
          n -> new MnistInputData(n, MnistInputData.Y_TRAIN_SHAPE));
    if (isType(type, MNIST_X_TEST))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.X_TEST_SHAPE),
          n -> new MnistInputData(n, MnistInputData.X_TEST_SHAPE));
    if (isType(type, MNIST_Y_TEST))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.Y_TEST_SHAPE),
          n -> new MnistInputData(n, MnistInputData.Y_TEST_SHAPE));
    if (isType(type, FASHION_MNIST_X_TRAIN))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.X_TRAIN_SHAPE),
          n -> new MnistInputData(n, MnistInputData.X_TRAIN_SHAPE));
    if (isType(type, FASHION_MNIST_Y_TRAIN))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.Y_TRAIN_SHAPE),
          n -> new MnistInputData(n, MnistInputData.Y_TRAIN_SHAPE));
    if (isType(type, FASHION_MNIST_X_TEST))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.X_TEST_SHAPE),
          n -> new MnistInputData(n, MnistInputData.X_TEST_SHAPE));
    if (isType(type, FASHION_MNIST_Y_TEST))
      return anchor.makeGenerator(
          s -> new MnistInputData(s, MnistInputData.Y_TEST_SHAPE),
          n -> new MnistInputData(n, MnistInputData.Y_TEST_SHAPE));
    if (isType(type, CIFAR10_X_TRAIN))
      return anchor.makeGenerator(
          s -> new Cifar10InputData(s, Cifar10InputData.X_TRAIN_SHAPE),
          n -> new Cifar10InputData(n, Cifar10InputData.X_TRAIN_SHAPE));
    if (isType(type, CIFAR10_Y_TRAIN))
      return anchor.makeGenerator(
          s -> new Cifar10InputData(s, Cifar10InputData.Y_TRAIN_SHAPE),
          n -> new Cifar10InputData(n, Cifar10InputData.Y_TRAIN_SHAPE));
    if (isType(type, CIFAR10_X_TEST))
      return anchor.makeGenerator(
          s -> new Cifar10InputData(s, Cifar10InputData.X_TEST_SHAPE),
          n -> new Cifar10InputData(n, Cifar10InputData.X_TEST_SHAPE));
    if (isType(type, CIFAR10_Y_TEST))
      return anchor.makeGenerator(
          s -> new Cifar10InputData(s, Cifar10InputData.Y_TEST_SHAPE),
          n -> new Cifar10InputData(n, Cifar10InputData.Y_TEST_SHAPE));
    if (isType(type, IMDB_X_TRAIN))
      return anchor.makeGenerator(
          s -> new ImdbInputData(s, ImdbInputData.X_TRAIN_SHAPE, ImdbInputData.X_DTYPES),
          n -> new ImdbInputData(n, ImdbInputData.X_TRAIN_SHAPE, ImdbInputData.X_DTYPES));
    if (isType(type, IMDB_Y_TRAIN))
      return anchor.makeGenerator(
          s -> new ImdbInputData(s, ImdbInputData.Y_TRAIN_SHAPE, ImdbInputData.Y_DTYPES),
          n -> new ImdbInputData(n, ImdbInputData.Y_TRAIN_SHAPE, ImdbInputData.Y_DTYPES));
    if (isType(type, IMDB_X_TEST))
      return anchor.makeGenerator(
          s -> new ImdbInputData(s, ImdbInputData.X_TEST_SHAPE, ImdbInputData.X_DTYPES),
          n -> new ImdbInputData(n, ImdbInputData.X_TEST_SHAPE, ImdbInputData.X_DTYPES));
    if (isType(type, IMDB_Y_TEST))
      return anchor.makeGenerator(
          s -> new ImdbInputData(s, ImdbInputData.Y_TEST_SHAPE, ImdbInputData.Y_DTYPES),
          n -> new ImdbInputData(n, ImdbInputData.Y_TEST_SHAPE, ImdbInputData.Y_DTYPES));
    if (isType(type, CIFAR100_X_TRAIN))
      return anchor.makeGenerator(
          s ->
              new Cifar100InputData(s, Cifar100InputData.X_TRAIN_SHAPE, Cifar100InputData.X_DTYPES),
          n ->
              new Cifar100InputData(
                  n, Cifar100InputData.X_TRAIN_SHAPE, Cifar100InputData.X_DTYPES));
    if (isType(type, CIFAR100_Y_TRAIN))
      return anchor.makeGenerator(
          s ->
              new Cifar100InputData(s, Cifar100InputData.Y_TRAIN_SHAPE, Cifar100InputData.Y_DTYPES),
          n ->
              new Cifar100InputData(
                  n, Cifar100InputData.Y_TRAIN_SHAPE, Cifar100InputData.Y_DTYPES));
    if (isType(type, CIFAR100_X_TEST))
      return anchor.makeGenerator(
          s -> new Cifar100InputData(s, Cifar100InputData.X_TEST_SHAPE, Cifar100InputData.X_DTYPES),
          n ->
              new Cifar100InputData(n, Cifar100InputData.X_TEST_SHAPE, Cifar100InputData.X_DTYPES));
    if (isType(type, CIFAR100_Y_TEST))
      return anchor.makeGenerator(
          s -> new Cifar100InputData(s, Cifar100InputData.Y_TEST_SHAPE, Cifar100InputData.Y_DTYPES),
          n ->
              new Cifar100InputData(n, Cifar100InputData.Y_TEST_SHAPE, Cifar100InputData.Y_DTYPES));
    if (isType(type, REUTERS_X_TRAIN))
      return anchor.makeGenerator(
          s -> new ReutersInputData(s, ReutersInputData.X_TRAIN_SHAPE, ReutersInputData.X_DTYPES),
          n -> new ReutersInputData(n, ReutersInputData.X_TRAIN_SHAPE, ReutersInputData.X_DTYPES));
    if (isType(type, REUTERS_Y_TRAIN))
      return anchor.makeGenerator(
          s -> new ReutersInputData(s, ReutersInputData.Y_TRAIN_SHAPE, ReutersInputData.Y_DTYPES),
          n -> new ReutersInputData(n, ReutersInputData.Y_TRAIN_SHAPE, ReutersInputData.Y_DTYPES));
    if (isType(type, REUTERS_X_TEST))
      return anchor.makeGenerator(
          s -> new ReutersInputData(s, ReutersInputData.X_TEST_SHAPE, ReutersInputData.X_DTYPES),
          n -> new ReutersInputData(n, ReutersInputData.X_TEST_SHAPE, ReutersInputData.X_DTYPES));
    if (isType(type, REUTERS_Y_TEST))
      return anchor.makeGenerator(
          s -> new ReutersInputData(s, ReutersInputData.Y_TEST_SHAPE, ReutersInputData.Y_DTYPES),
          n -> new ReutersInputData(n, ReutersInputData.Y_TEST_SHAPE, ReutersInputData.Y_DTYPES));
    if (isType(type, BOSTON_HOUSING_X_TRAIN))
      return anchor.makeGenerator(
          s -> new BostonHousingInputData(s, BostonHousingInputData.X_TRAIN_SHAPE),
          n -> new BostonHousingInputData(n, BostonHousingInputData.X_TRAIN_SHAPE));
    if (isType(type, BOSTON_HOUSING_Y_TRAIN))
      return anchor.makeGenerator(
          s -> new BostonHousingInputData(s, BostonHousingInputData.Y_TRAIN_SHAPE),
          n -> new BostonHousingInputData(n, BostonHousingInputData.Y_TRAIN_SHAPE));
    if (isType(type, BOSTON_HOUSING_X_TEST))
      return anchor.makeGenerator(
          s -> new BostonHousingInputData(s, BostonHousingInputData.X_TEST_SHAPE),
          n -> new BostonHousingInputData(n, BostonHousingInputData.X_TEST_SHAPE));
    if (isType(type, BOSTON_HOUSING_Y_TEST))
      return anchor.makeGenerator(
          s -> new BostonHousingInputData(s, BostonHousingInputData.Y_TEST_SHAPE),
          n -> new BostonHousingInputData(n, BostonHousingInputData.Y_TEST_SHAPE));

    return null;
  }

  /**
   * Traces the dataflow graph backwards from the given source {@link PointsToSetVariable} to find
   * its creator. The creator is defined as either a return value of a function or a variable
   * defined by a relevant instruction such as an invoke, an iteration instruction, or a property
   * read.
   *
   * @param source The {@link PointsToSetVariable} to trace backwards from.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return The {@link PointsToSetVariable} corresponding to the creation site of the value.
   */
  public static PointsToSetVariable findCreator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    Graph<PointsToSetVariable> assignmentGraph =
        builder.getPropagationSystem().getAssignmentGraph();
    Set<PointsToSetVariable> visited = HashSetFactory.make();
    Queue<PointsToSetVariable> queue = new LinkedList<>();
    queue.add(source);
    visited.add(source);
    // Log a context-free description rather than the variable or its pointer key: the key's
    // toString() renders the node's context, whose scope-mapping/receiver contexts reference each
    // other cyclically and recurse until the heap is exhausted on large graphs (e.g., nlpgnn); see
    // https://github.com/wala/ML/issues/697.
    LOGGER.fine(() -> "findCreator started for source: " + describe(source));

    while (!queue.isEmpty()) {
      PointsToSetVariable current = queue.poll();
      // The assignment graph can yield a null predecessor (an unresolved points-to variable), which
      // is enqueued below; skip it rather than dereferencing null. wala/ML#613.
      if (current == null) continue;
      PointerKey pk = current.getPointerKey();
      LOGGER.fine(() -> "findCreator visiting: " + describe(current));

      if (pk instanceof ReturnValueKey && !isStructureRebuild(current, builder)) {
        LOGGER.fine(() -> "findCreator found ReturnValueKey: " + describe(pk));
        return current;
      }

      if (pk instanceof LocalPointerKey && !isStructureRebuild(current, builder)) {
        LocalPointerKey lpk = (LocalPointerKey) pk;
        SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
        // A binary-op-defined value is a creator too: the factory dispatches it to the elementwise
        // generator, which resolves the operands itself. Without the stop, a walk arriving from a
        // container field (a destructured `x, y = a / 255.0, ...` whose field feeds a subscript or
        // a dataset argument) passes through the elementwise result, exhausts its predecessors,
        // and falls back to the field key, which nothing can dispatch (wala/ML#396).
        if (def instanceof SSAAbstractInvokeInstruction
            || def instanceof EachElementGetInstruction
            || def instanceof PythonPropertyRead
            || def instanceof SSABinaryOpInstruction
            || UnaryOperation.isTensorUnaryOperator(def)
            || packComponentRead(current, builder) != null) {
          LOGGER.fine(() -> "findCreator found creator instruction: " + def);
          return current;
        }
      }

      for (Iterator<PointsToSetVariable> it =
              assignmentPredecessors(builder, assignmentGraph, current);
          it.hasNext(); ) {
        PointsToSetVariable pred = it.next();
        if (pred != null && visited.add(pred)) {
          LOGGER.fine(() -> "findCreator adding pred: " + describe(pred));
          queue.add(pred);
        }
      }
    }

    LOGGER.fine(() -> "findCreator fallback returning original source: " + describe(source));
    return source;
  }

  /**
   * Every creator {@link #findCreator} could stop at: the walk continues past each creator it
   * reaches instead of returning the first, and does not walk through a creator. A value assigned
   * on several paths, such as a parameter whose node merges several callers or a local written on
   * several branches, has one creator per path, and the value at run time is any of them; reading
   * only the first one the walk happens to reach types the value as that path's alone
   * (wala/ML#1009).
   *
   * @param source The {@link PointsToSetVariable} to trace backwards from.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return The creators in the order the walk reaches them, or {@code source} alone when the walk
   *     reaches none, as {@link #findCreator} falls back.
   */
  public static Set<PointsToSetVariable> findCreators(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    Graph<PointsToSetVariable> assignmentGraph =
        builder.getPropagationSystem().getAssignmentGraph();
    Set<PointsToSetVariable> creators = HashSetFactory.make();
    Set<PointsToSetVariable> visited = HashSetFactory.make();
    Queue<PointsToSetVariable> queue = new LinkedList<>();
    queue.add(source);
    visited.add(source);
    while (!queue.isEmpty()) {
      PointsToSetVariable current = queue.poll();
      if (current == null) continue; // An unresolved predecessor; see findCreator (wala/ML#613).
      if (isCreator(current, builder)) {
        creators.add(current);
        continue;
      }
      Set<Integer> infeasibleArms = infeasiblePhiArms(current, builder);
      for (Iterator<PointsToSetVariable> it =
              assignmentPredecessors(builder, assignmentGraph, current);
          it.hasNext(); ) {
        PointsToSetVariable pred = it.next();
        if (pred == null || isArmOf(pred, current, infeasibleArms)) continue;
        if (visited.add(pred)) queue.add(pred);
      }
    }
    if (creators.isEmpty()) creators.add(source);
    return creators;
  }

  /**
   * {@link #findCreators}, with the dtypes each creator's value cannot have where it reaches the
   * source (<a href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>): a path through a
   * φ's arm that a dtype test rules dtypes out of brings no member of them, so the creators the
   * walk reaches past that arm are read without them. A creator several paths reach is read without
   * the dtypes every one of them rules out.
   *
   * @param source The {@link PointsToSetVariable} to trace backwards from.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return Each creator mapped to the dtypes it cannot bring, in the order the walk reaches them,
   *     or {@code source} alone with none, as {@link #findCreators} falls back.
   */
  static Map<PointsToSetVariable, Set<DType>> findCreatorsExcluding(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    Graph<PointsToSetVariable> assignmentGraph =
        builder.getPropagationSystem().getAssignmentGraph();
    Map<PointsToSetVariable, Set<DType>> creators = new LinkedHashMap<>();
    Map<PointsToSetVariable, Set<Set<DType>>> visited = HashMapFactory.make();
    Queue<Pair<PointsToSetVariable, Set<DType>>> queue = new LinkedList<>();
    Set<DType> none = EnumSet.noneOf(DType.class);
    queue.add(Pair.make(source, none));
    visited.computeIfAbsent(source, k -> HashSetFactory.make()).add(none);
    while (!queue.isEmpty()) {
      Pair<PointsToSetVariable, Set<DType>> entry = queue.poll();
      PointsToSetVariable current = entry.fst;
      if (current == null) continue; // An unresolved predecessor; see findCreator (wala/ML#613).
      if (isCreator(current, builder)) {
        Set<DType> reached = EnumSet.noneOf(DType.class);
        reached.addAll(entry.snd);
        creators.merge(
            current,
            reached,
            (a, b) -> {
              a.retainAll(b);
              return a;
            });
        continue;
      }
      Set<Integer> infeasibleArms = infeasiblePhiArms(current, builder);
      Map<Integer, Set<DType>> armExclusions = phiArmExclusions(current, builder);
      for (Iterator<PointsToSetVariable> it =
              assignmentPredecessors(builder, assignmentGraph, current);
          it.hasNext(); ) {
        PointsToSetVariable pred = it.next();
        if (pred == null || isArmOf(pred, current, infeasibleArms)) continue;
        Set<DType> next = entry.snd;
        if (!armExclusions.isEmpty()
            && pred.getPointerKey() instanceof LocalPointerKey predKey
            && current.getPointerKey() instanceof LocalPointerKey currentKey
            && predKey.getNode().equals(currentKey.getNode())
            && armExclusions.containsKey(predKey.getValueNumber())) {
          next = EnumSet.noneOf(DType.class);
          next.addAll(entry.snd);
          next.addAll(armExclusions.get(predKey.getValueNumber()));
        }
        if (visited.computeIfAbsent(pred, k -> HashSetFactory.make()).add(next))
          queue.add(Pair.make(pred, next));
      }
    }
    if (creators.isEmpty()) creators.put(source, none);
    return creators;
  }

  /**
   * The dtypes a dtype test rules out of each arm of a φ-defined variable (<a
   * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>), by the arm's value number. A
   * value number several arms bring keeps only the dtypes every one of them rules out, since the
   * walk follows the variable, not the arm.
   *
   * @param variable The variable.
   * @param builder The {@link PropagationCallGraphBuilder} deciding the tests.
   * @return The arms' exclusions, without arms that exclude nothing; empty when the variable is not
   *     φ-defined.
   */
  private static Map<Integer, Set<DType>> phiArmExclusions(
      PointsToSetVariable variable, PropagationCallGraphBuilder builder) {
    if (!(variable.getPointerKey() instanceof LocalPointerKey lpk)
        || !(lpk.getNode().getDU().getDef(lpk.getValueNumber()) instanceof SSAPhiInstruction phi))
      return Map.of();
    Map<Integer, Set<DType>> ret = HashMapFactory.make();
    for (int i = 0; i < phi.getNumberOfUses(); i++) {
      Set<DType> excluded = EnumSet.noneOf(DType.class);
      excluded.addAll(DTypeGuards.excludedOnArm(builder, lpk.getNode(), phi, i));
      ret.merge(
          phi.getUse(i),
          excluded,
          (a, b) -> {
            a.retainAll(b);
            return a;
          });
    }
    ret.values().removeIf(Set::isEmpty);
    return ret;
  }

  /**
   * Whether the walk back from a variable can reach more than one creator, so that {@link
   * #findCreator}'s first creator may not be the variable's only definition (wala/ML#1188).
   *
   * <p>The walk is {@link #findCreators}'s without its φ-arm feasibility, so the creators it counts
   * are a superset of that method's, and a variable this method says has one creator has at most
   * that one there too. It decides no branch, so it cannot reach a guard and recurse into one, and
   * it stops at the second creator it finds.
   *
   * @param source The {@link PointsToSetVariable} to trace backwards from.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return {@code true} iff the walk reaches at least two creators.
   */
  public static boolean mayHaveSeveralCreators(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    Graph<PointsToSetVariable> assignmentGraph =
        builder.getPropagationSystem().getAssignmentGraph();
    Set<PointsToSetVariable> visited = HashSetFactory.make();
    Queue<PointsToSetVariable> queue = new LinkedList<>();
    queue.add(source);
    visited.add(source);
    boolean found = false;
    while (!queue.isEmpty()) {
      PointsToSetVariable current = queue.poll();
      if (current == null) continue; // An unresolved predecessor; see findCreator (wala/ML#613).
      if (isCreator(current, builder)) {
        if (found) return true;
        found = true;
        continue;
      }
      for (Iterator<PointsToSetVariable> it =
              assignmentPredecessors(builder, assignmentGraph, current);
          it.hasNext(); ) {
        PointsToSetVariable pred = it.next();
        if (pred != null && visited.add(pred)) queue.add(pred);
      }
    }
    return false;
  }

  /**
   * The value numbers a φ-defined variable takes on arms its node's context decides cannot run
   * (wala/ML#962's φ-arm feasibility): a creator on such an arm is not one of the value's
   * definitions in this context.
   *
   * <p>The arms are matched to the variable's assignment-graph predecessors by their value numbers
   * in the φ's node, which assumes an arm's variable reaches the φ-defined variable only through
   * the φ: the builder adds one use-to-def edge per arm and no other edge between locals of one
   * node.
   *
   * @param variable The variable.
   * @param builder The {@link PropagationCallGraphBuilder} deciding the branches.
   * @return The value numbers of the infeasible arms; empty when the variable is not φ-defined.
   */
  private static Set<Integer> infeasiblePhiArms(
      PointsToSetVariable variable, PropagationCallGraphBuilder builder) {
    if (!(variable.getPointerKey() instanceof LocalPointerKey lpk)
        || !(lpk.getNode().getDU().getDef(lpk.getValueNumber()) instanceof SSAPhiInstruction phi))
      return Set.of();
    Set<Integer> ret = HashSetFactory.make();
    for (int i = 0; i < phi.getNumberOfUses(); i++)
      if (Boolean.FALSE.equals(
          TensorGenerator.computePhiArmFeasibility(builder, lpk.getNode(), phi, i)))
        ret.add(phi.getUse(i));
    return ret;
  }

  /**
   * Whether a predecessor is the variable of one of a φ's arms in the same node.
   *
   * @param pred The predecessor.
   * @param phiVariable The φ-defined variable.
   * @param arms The arms' value numbers.
   * @return {@code true} iff {@code pred} is a local of {@code phiVariable}'s node numbered in
   *     {@code arms}.
   */
  private static boolean isArmOf(
      PointsToSetVariable pred, PointsToSetVariable phiVariable, Set<Integer> arms) {
    return !arms.isEmpty()
        && pred.getPointerKey() instanceof LocalPointerKey predKey
        && phiVariable.getPointerKey() instanceof LocalPointerKey phiKey
        && predKey.getNode().equals(phiKey.getNode())
        && arms.contains(predKey.getValueNumber());
  }

  /**
   * The element a subscript member is when it is a one-element tuple literal of its own frame,
   * {@code a[idx,]}: the value written at index {@code 0} of a tuple allocated by the member's
   * definition and written nowhere else (wala/ML#1008).
   *
   * @param node The node whose IR holds the subscript.
   * @param memberVn The member's value number.
   * @return The element's value number, or {@code -1} when the member is not such a tuple.
   */
  private static int singleTupleElement(CGNode node, int memberVn) {
    if (memberVn <= 0 || node.getIR() == null || node.getDU() == null) return -1;
    DefUse du = node.getDU();
    if (!(du.getDef(memberVn) instanceof SSANewInstruction allocation)
        || !allocation.getConcreteType().equals(PythonTypes.tuple)) return -1;
    SymbolTable symbols = node.getIR().getSymbolTable();
    int element = -1;
    for (Iterator<SSAInstruction> uses = du.getUses(memberVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      String field;
      int value;
      if (use instanceof PythonPropertyWrite write && write.getObjectRef() == memberVn) {
        int member = write.getMemberRef();
        field =
            symbols.isConstant(member) ? String.valueOf(symbols.getConstantValue(member)) : null;
        value = write.getValue();
      } else if (use instanceof SSAPutInstruction put && put.getRef() == memberVn) {
        field = put.getDeclaredField().getName().toString();
        value = put.getVal();
      } else continue;
      if (!"0".equals(field) || element > 0) return -1;
      element = value;
    }
    return element;
  }

  /**
   * Whether a variable is the result of a structure rebuild call ({@link
   * TensorFlowTypes#NEST_REBUILD}), or the return value of the rebuild's summary, at neither of
   * which a walk back from a value stops. Where the rebuilt structure is a leaf, the call graph
   * builder fills the result with the call's later arguments through assignment edges, while the
   * summary's body returns a field nothing writes (wala/ML#1280). A walk that stopped at the call
   * would read the summary's return and find no creator, so it continues along those edges to the
   * values that take the leaf's place, such as the arrays a Keras model's {@code predict} returns
   * (wala/ML#1535). Where the structure is a list, a tuple, a dict or a namedtuple, the result
   * holds a copy of it and no assignment edge reaches it, so the walk finds no creator there, as
   * before.
   *
   * @param variable The variable.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return {@code true} iff the variable is a rebuild call's result or its summary's return value.
   */
  private static boolean isStructureRebuild(
      PointsToSetVariable variable, PropagationCallGraphBuilder builder) {
    PointerKey pk = variable.getPointerKey();
    if (pk instanceof ReturnValueKey ret) return isStructureRebuild(ret.getNode());
    if (!(pk instanceof LocalPointerKey lpk)) return false;

    CGNode node = lpk.getNode();
    if (!(node.getDU().getDef(lpk.getValueNumber()) instanceof SSAAbstractInvokeInstruction call))
      return false;

    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    return !targets.isEmpty()
        && targets.stream().allMatch(TensorGeneratorFactory::isStructureRebuild);
  }

  /**
   * Whether a node is the structure rebuild summary's ({@link TensorFlowTypes#NEST_REBUILD}).
   *
   * @param node The node.
   * @return {@code true} iff the node's method is declared by the rebuild class.
   */
  private static boolean isStructureRebuild(CGNode node) {
    return node.getMethod().getDeclaringClass().getReference().equals(TensorFlowTypes.NEST_REBUILD);
  }

  /**
   * Decides whether {@link #findCreator} stops at a variable: a return value, or a local defined by
   * an invoke, an iteration, a property read, a binary operation or a {@linkplain
   * #packComponentRead component read} of the data a Keras step is given.
   *
   * @param variable The variable.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return {@code true} iff the variable is a creator.
   */
  private static boolean isCreator(
      PointsToSetVariable variable, PropagationCallGraphBuilder builder) {
    if (isStructureRebuild(variable, builder)) return false;
    PointerKey pk = variable.getPointerKey();
    if (pk instanceof ReturnValueKey) return true;
    if (!(pk instanceof LocalPointerKey)) return false;
    LocalPointerKey lpk = (LocalPointerKey) pk;
    SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
    return def instanceof SSAAbstractInvokeInstruction
        || def instanceof EachElementGetInstruction
        || def instanceof PythonPropertyRead
        || def instanceof SSABinaryOpInstruction
        || UnaryOperation.isTensorUnaryOperator(def)
        || packComponentRead(variable, builder) != null;
  }

  /** The field of a {@code Dataset.apply} method object that holds the dataset it was read off. */
  private static final String APPLIED_DATASET_FIELD = "applied_dataset";

  /**
   * Whether a variable is the {@code Dataset.apply} summary's read of its receiver: the dataset the
   * summary hands the function it applies, read off the field of the method object that the
   * dataset's own summary wrote.
   *
   * <p>The dataset is written to the field where it is allocated, so the field has no assignment a
   * walk back could follow, and a walk from the applied function's parameter, or from what {@code
   * apply} returns, ends at the field with no creator. The read is a dataflow source for that
   * reason, typed from the datasets it holds.
   *
   * @param variable The variable.
   * @return {@code true} iff the variable is such a read.
   */
  static boolean isAppliedDatasetRead(PointsToSetVariable variable) {
    if (!(variable.getPointerKey() instanceof LocalPointerKey lpk)) return false;
    CGNode node = lpk.getNode();
    return node.getMethod().getDeclaringClass().getReference().equals(DATASET_APPLY_TYPE)
        && node.getDU().getDef(lpk.getValueNumber()) instanceof SSAGetInstruction get
        && get.getDeclaredField().getName().toString().equals(APPLIED_DATASET_FIELD);
  }

  /**
   * The generator of the dataset a {@code Dataset.apply} summary {@linkplain #isAppliedDatasetRead
   * reads} for the function it applies: the generator of the dataset the read holds, or the join of
   * the generators when it holds several.
   *
   * @param source The read.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return The generator, or {@code null} when the read holds no dataset with a generator, for
   *     which the caller reads what it would for any other field read.
   */
  private static TensorGenerator appliedDatasetGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    List<TensorGenerator> datasets =
        DatasetIteratorElementGenerator.datasetsIn(
            excludeClientOnlyKeys(
                builder.getPointerAnalysis().getPointsToSet(source.getPointerKey())),
            builder);
    LOGGER.fine(() -> "Applied dataset read " + describe(source) + " holds: " + datasets + ".");
    if (datasets.isEmpty()) return null;
    return datasets.size() == 1 ? datasets.get(0) : new DatasetCreatorJoin(source, datasets);
  }

  /**
   * A constant-index field read of the data a Keras {@code fit}, {@code evaluate} or {@code
   * predict} summary packs for the model's step, or of an unpack result (wala/ML#997).
   *
   * @param object The variable of the object read.
   * @param data The pack or unpack allocation.
   * @param index The index read.
   */
  record PackComponentRead(PointsToSetVariable object, AllocationSiteInNode data, int index) {}

  /**
   * The read a variable is, when it is a {@link PackComponentRead}: a field read by a numeric name,
   * such as the default {@code train_step} summary's {@code x = data[0]}, of an object whose
   * points-to set is a single pack or unpack allocation. The points-to set is what limits the read
   * to that data; the node may be any.
   *
   * <p>A user's {@code x, y = data} is a property read and resolves as one. A summary's read is a
   * field read, which the walk back from a value would otherwise pass through into the heap: the
   * pointer analysis stores the user's {@code x} in the pack's slot, so the walk reaches the {@code
   * x} itself, a dataset when {@code fit} is given one, and loses the component the step selected
   * from the dataset's element. The model's {@code call} then reads its {@code inputs} as the whole
   * element, its targets included.
   *
   * <p>A set of two distinct allocations is no such read: the selection would be one allocation's,
   * dropping the other's components, so the walk continues past the read as before, to the joined
   * values the slots hold. A step's node is anchored on the {@code fit} node that allocates its
   * data, so a model class fit twice has a step node, and an allocation, per {@code fit}.
   *
   * @param variable The variable.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return The read, or {@code null} when the variable is not such a read.
   */
  static PackComponentRead packComponentRead(
      PointsToSetVariable variable, PropagationCallGraphBuilder builder) {
    if (!(variable.getPointerKey() instanceof LocalPointerKey lpk)) return null;
    CGNode node = lpk.getNode();
    if (!(node.getDU().getDef(lpk.getValueNumber()) instanceof SSAGetInstruction get)
        || get.isStatic()) return null;
    int index;
    try {
      index = Integer.parseInt(get.getDeclaredField().getName().toString());
    } catch (NumberFormatException e) {
      return null;
    }
    PointerKey objectKey =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, get.getRef());
    AllocationSiteInNode data = null;
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(objectKey))) {
      // The element a summary iterates the pack's dataset for is the same data, which the pack
      // reads through its dataset slot (wala/ML#1213).
      if (ik instanceof ElementMirrorKey mirror && !mirror.isLeaf()) continue;
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null || !FitDataGenerator.describes(asin.concreteType().getReference()))
        return null;
      if (data == null) data = asin;
      else if (!data.equals(asin)) return null;
    }
    if (data == null) return null;
    PointsToSetVariable object = getPointsToSetVariable(objectKey, builder);
    return object == null ? null : new PackComponentRead(object, data, index);
  }

  /**
   * The generator of a Keras step's data: the pack its summary makes, alone or joined with the
   * element of the pack's dataset (wala/ML#1213). It is the pack's when every key the value holds
   * is the pack or a structure of the element's copy. A pack alone is read as the pack too, rather
   * than as the join of its callers' creators, which reach the user's whole {@code x} and {@code y}
   * through the pack's slots, where the step receives batches of them (wala/ML#1360).
   *
   * @param source The value.
   * @param builder The builder.
   * @return The pack's generator, or {@code null} when the value is no such data.
   */
  private static TensorGenerator stepDataGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    if (source == null || !(source.getPointerKey() instanceof LocalPointerKey lpk)) return null;
    SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
    if (def != null && !(def instanceof SSANewInstruction)) return null;
    AllocationSiteInNode data = null;
    for (InstanceKey ik : excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(lpk))) {
      if (ik instanceof ElementMirrorKey mirror && !mirror.isLeaf()) continue;
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null || !FitDataGenerator.describes(asin.concreteType().getReference()))
        return null;
      if (data == null) data = asin;
      else if (!data.equals(asin)) return null;
    }
    return data != null ? new FitDataGenerator(data.getNode(), data) : null;
  }

  /**
   * The generator of the dataset element a {@code next} result holds, if any (wala/ML#1010): the
   * manual generator of the element allocation, anchored on the iterator's {@code __next__} node.
   *
   * @param source The {@code next} result's points-to set variable.
   * @param builder The propagation call graph builder.
   * @return The element's generator, or {@code null} when the result holds no element allocation.
   */
  private static TensorGenerator datasetIteratorElement(
      PointsToSetVariable source,
      PointsToSetVariable iterated,
      PropagationCallGraphBuilder builder,
      DispatchPath visited) {
    List<AllocationSiteInNode> elements =
        DatasetIteratorElementGenerator.elementAllocations(source, builder);
    if (elements.isEmpty()) return null;
    // The datasets the elements came from, by allocation. When the iterated value in the reading
    // node is exactly one of them, that value's own generator types the element: it is the
    // generator the dataset's chain built in the program's frame (a batched dataset's batch axis
    // is read from its arguments there), where a generator anchored on the allocation inside the
    // summary node reads the same dataset without its frame. Several datasets, or an iterated
    // value naming none of them, are typed from the allocations and joined.
    // An element allocated for a dataset whose element is mirrored stands for nothing: the mirror
    // carries that dataset's element (wala/ML#1190).
    elements =
        elements.stream()
            .filter(
                element ->
                    DatasetIteratorElementGenerator.datasetAllocationsOf(element, builder).stream()
                        .anyMatch(dataset -> !isElementMirrored(dataset, builder)))
            .toList();
    if (elements.isEmpty()) return null;
    Set<AllocationSiteInNode> datasets = HashSetFactory.make();
    for (AllocationSiteInNode element : elements)
      datasets.addAll(DatasetIteratorElementGenerator.datasetAllocationsOf(element, builder));
    if (iterated != null && datasets.size() == 1) {
      Set<AllocationSiteInNode> iteratedAllocations = HashSetFactory.make();
      for (InstanceKey ik :
          excludeClientOnlyKeys(
              builder.getPointerAnalysis().getPointsToSet(iterated.getPointerKey()))) {
        AllocationSiteInNode asin;
        try {
          asin = getAllocationSiteInNode(ik);
        } catch (IllegalArgumentException e) {
          continue;
        }
        if (asin != null) iteratedAllocations.add(asin);
      }
      // The iterated value names the dataset when it holds exactly that dataset: a value holding
      // more (a chain's intermediates, a second dataset) has no one generator of its own to read.
      if (iteratedAllocations.equals(datasets)) {
        TensorGenerator iteratedGenerator = tryGetGenerator(iterated, builder, visited);
        if (iteratedGenerator instanceof DatasetGenerator)
          return new DatasetIteratorElementGenerator(source, List.of(iteratedGenerator));
      }
    }
    List<TensorGenerator> generators =
        DatasetIteratorElementGenerator.datasetsOf(elements, builder);
    return generators.isEmpty() ? null : new DatasetIteratorElementGenerator(source, generators);
  }

  /**
   * The generator of a program's read of a constant position of a value that holds the element a
   * dataset iterator allocates or one of its components (wala/ML#997): the dataset's element at the
   * position below the one the value stands for. A generic component holds no fields, so the
   * pointer analysis has nothing at the read, as at a model's {@code a, b = inputs} of the inputs a
   * Keras step unpacks from a nested element that is not copied. A value that is the element where
   * it is a tensor, rather than a tuple, is a tensor subscript, which this leaves to other readers,
   * and a position that is itself a structure contributes no tensor.
   *
   * @param source The read's value.
   * @param builder The propagation call graph builder.
   * @return The generator, or {@code null} when the read is no such read.
   */
  private static TensorGenerator datasetElementMemberRead(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    if (!(source.getPointerKey() instanceof LocalPointerKey lpk)
        || !(lpk.getNode().getDU().getDef(lpk.getValueNumber()) instanceof PythonPropertyRead read))
      return null;
    CGNode node = lpk.getNode();
    SymbolTable symbols = node.getIR().getSymbolTable();
    if (!symbols.isConstant(read.getMemberRef())
        || !(symbols.getConstantValue(read.getMemberRef()) instanceof Number number)
        || number.doubleValue() != number.intValue()
        || number.intValue() < 0) return null;
    int index = number.intValue();
    PointerKey objectKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, read.getObjectRef());
    Map<List<Object>, List<TensorGenerator>> byPath = new LinkedHashMap<>();
    List<TensorGenerator> tensorDatasets = new ArrayList<>();
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(objectKey))) {
      AllocationSiteInNode asin;
      try {
        asin = getAllocationSiteInNode(ik);
      } catch (IllegalArgumentException e) {
        continue;
      }
      if (asin == null) continue;
      TypeReference type = asin.concreteType().getReference();
      if (!type.equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)
          && TensorFlowTypes.datasetElementComponentIndex(type) < 0) continue;
      TensorGenerator held = TensorGenerator.createManualGenerator(asin.getNode(), asin, builder);
      // The value's path into its dataset's element: the root for the element, and a component's
      // position for a component.
      TupleElementProvider dataset;
      List<Object> path;
      if (held instanceof DatasetTupleElementGenerator component
          && component.getUnderlying() instanceof TupleElementProvider underlying) {
        dataset = underlying;
        path = component.getPath();
      } else if (held instanceof TupleElementProvider element) {
        dataset = element;
        path = List.of();
      } else continue;
      // An element that may be a tensor, on another path of a map or as another dataset's, is
      // subscripted there, which no other reader reads once this one answers.
      if (path.isEmpty() && held instanceof DatasetIteratorElementGenerator element)
        for (TensorGenerator tensor : tensorDatasets(element.getDatasets(), builder))
          if (!tensorDatasets.contains(tensor)) tensorDatasets.add(tensor);
      boolean structure =
          path.isEmpty() ? dataset.yieldsTuple(builder) : dataset.isStructureAt(builder, path);
      if (!structure) continue;
      List<Object> below = new ArrayList<>(path);
      below.add(index);
      // A position that is itself a structure, as the pair of a `((x, z), y)` element at [0], is
      // no tensor: its members are read at the longer paths, and a read of the whole would join
      // them into one tensor of their shapes.
      if (dataset.isStructureAt(builder, below)) continue;
      List<TensorGenerator> at = byPath.computeIfAbsent(below, k -> new ArrayList<>());
      if (!at.contains((TensorGenerator) dataset)) at.add((TensorGenerator) dataset);
    }
    // One read per path over every element or dataset reaching it: a tuple element's generator is
    // keyed on its path, so one per element anchored on this read would replay the first one's
    // result for the others.
    List<TensorGenerator> parts = new ArrayList<>();
    for (Map.Entry<List<Object>, List<TensorGenerator>> entry : byPath.entrySet()) {
      List<TensorGenerator> at = entry.getValue();
      TupleElementProvider underlying =
          at.size() == 1
              ? (TupleElementProvider) at.get(0)
              : new DatasetIteratorElementGenerator(node, at);
      parts.add(new DatasetTupleElementGenerator(source, underlying, entry.getKey()));
    }
    // One row read over every dataset whose element may be a tensor. Its container is keyed on
    // those datasets, as every DatasetIteratorElementGenerator is, so it shares no memoized result
    // with another element read anchored on the read. A read with no tuple part is a tensor
    // subscript alone, which the other readers read.
    if (!parts.isEmpty() && !tensorDatasets.isEmpty())
      parts.add(
          new TensorElementGenerator(
              source, new DatasetIteratorElementGenerator(source, tensorDatasets), true));
    if (parts.isEmpty()) return null;
    return parts.size() == 1 ? parts.get(0) : new CreatorJoin(source, parts);
  }

  /**
   * Whether a field read is of the inputs a Keras step unpacks from its data (wala/ML#997): its
   * object is a step-inputs holder alone.
   *
   * @param read The read's value.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff every key the read's object holds is a step-inputs holder.
   */
  private static boolean readsStepInputs(
      LocalPointerKey read, PropagationCallGraphBuilder builder) {
    if (!(read.getNode().getDU().getDef(read.getValueNumber()) instanceof SSAGetInstruction get)
        || get.isStatic()) return false;
    OrdinalSet<InstanceKey> holders =
        builder
            .getPointerAnalysis()
            .getPointsToSet(
                builder
                    .getPointerAnalysis()
                    .getHeapModel()
                    .getPointerKeyForLocal(read.getNode(), get.getRef()));
    if (holders.isEmpty()) return false;
    for (InstanceKey holder : holders)
      if (!holder.concreteType().getReference().equals(TensorFlowTypes.STEP_INPUTS_TYPE))
        return false;
    return true;
  }

  /**
   * The datasets among those an element may come from whose element may be a tensor rather than a
   * tuple (wala/ML#997): each spread over its receivers, a {@code map} that may return either
   * viewed over the tensors it returns ({@link #overTensorReturns(List,
   * PropagationCallGraphBuilder)}), and a dataset that yields no tuple taken whole. A dataset that
   * yields only tuples, or one that may yield a tuple but holds no such {@code map}, is left out,
   * as no tensor stands at its root.
   *
   * @param datasets The datasets.
   * @param builder The propagation call graph builder.
   * @return The datasets, or their views, whose element may be a tensor.
   */
  private static List<TensorGenerator> tensorDatasets(
      List<TensorGenerator> datasets, PropagationCallGraphBuilder builder) {
    List<TensorGenerator> ret = new ArrayList<>();
    for (TensorGenerator dataset : spreadOverReceivers(datasets, builder)) {
      TensorGenerator view = overTensorReturns(dataset, builder, DatasetGenerator.SPREAD_DEPTH);
      if (view != dataset) ret.add(view);
      else if (!(dataset instanceof TupleElementProvider tep && tep.yieldsTuple(builder)))
        ret.add(dataset);
    }
    return ret;
  }

  /**
   * The generator of a constant-index read of a list or tuple whose value points only to tensors or
   * arrays a model's function allocates (wala/ML#1478): the join of the allocations' own
   * generators, as producer delegation reads a generic allocation. A container whose elements have
   * no position, as a comprehension's list and a list that is appended to hold them, gives the read
   * no def chain to a producer, though the pointer analysis carries the elements to it. It is read
   * this way only where the dispatch finds no generator ({@link #tryGetGenerator}), so a tuple a
   * structured result is keeps the generator that reads it by position, and only as a read of a
   * list or tuple, so a subscript of a tensor keeps its own.
   *
   * @param source The read's value.
   * @param builder The propagation call graph builder.
   * @return The generator, or {@code null} when the value is no constant-index read, the container
   *     may be no list or tuple, or the value may hold anything but such an allocation.
   */
  private static TensorGenerator heldElementGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    if (!(source.getPointerKey() instanceof LocalPointerKey lpk)
        || !(lpk.getNode().getDU().getDef(lpk.getValueNumber()) instanceof PythonPropertyRead read))
      return null;
    CGNode node = lpk.getNode();
    SymbolTable symbols = node.getIR().getSymbolTable();
    if (!symbols.isConstant(read.getMemberRef())
        || !(symbols.getConstantValue(read.getMemberRef()) instanceof Integer
            || symbols.getConstantValue(read.getMemberRef()) instanceof Long)) return null;
    int objRef = read.getObjectRef();
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> containers =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, objRef)));
    if (containers == null || containers.isEmpty()) return null;
    for (InstanceKey container : containers) {
      TypeReference type = container.concreteType().getReference();
      if (!type.equals(PythonTypes.list) && !type.equals(PythonTypes.tuple)) return null;
    }
    OrdinalSet<InstanceKey> held = excludeClientOnlyKeys(pa.getPointsToSet(source.getPointerKey()));
    if (held == null || held.isEmpty()) return null;
    List<TensorGenerator> parts = new ArrayList<>();
    for (InstanceKey ik : held) {
      AllocationSiteInNode asin;
      try {
        asin = getAllocationSiteInNode(ik);
      } catch (IllegalArgumentException e) {
        return null;
      }
      if (asin == null) return null;
      TypeReference type = asin.concreteType().getReference();
      if (!type.equals(TensorFlowTypes.TENSOR_TYPE) && !type.equals(NumpyTypes.NDARRAY_TYPE))
        return null;
      TensorGenerator part;
      try {
        part = TensorGenerator.createManualGenerator(asin.getNode(), asin, builder);
      } catch (IllegalArgumentException e) {
        LOGGER.log(Level.FINE, e, () -> "No producer for a held element: " + describe(source));
        return null;
      }
      if (part == null) return null;
      parts.add(part);
    }
    return parts.size() == 1 ? parts.get(0) : new CreatorJoin(source, parts);
  }

  /**
   * The generator of a field read whose every member is an element a dataset iterator allocates or
   * one of the element's components (wala/ML#997): the join of the allocations' own generators,
   * each typing its member as a loop variable bound to it is. An element of a dataset whose element
   * is a tuple, or a component of one whose element is not, contributes nothing; an element
   * allocated for a dataset whose element is mirrored stands for nothing either (wala/ML#1190).
   *
   * @param source The value.
   * @param builder The builder.
   * @return The generator, or {@code null} when the value is no field read, holds any other member,
   *     or no member has a generator.
   */
  private static TensorGenerator datasetElementFieldRead(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    if (!(source.getPointerKey() instanceof LocalPointerKey lpk)
        || !(lpk.getNode().getDU().getDef(lpk.getValueNumber()) instanceof SSAGetInstruction))
      return null;
    boolean inputs = readsStepInputs(lpk, builder);
    List<TensorGenerator> parts = new ArrayList<>();
    List<TensorGenerator> tupleDatasets = new ArrayList<>();
    for (InstanceKey ik : excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(lpk))) {
      AllocationSiteInNode asin;
      try {
        asin = getAllocationSiteInNode(ik);
      } catch (IllegalArgumentException e) {
        return null;
      }
      if (asin == null) return null;
      TypeReference type = asin.concreteType().getReference();
      if (!type.equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)
          && TensorFlowTypes.datasetElementComponentIndex(type) < 0) return null;
      TensorGenerator part = TensorGenerator.createManualGenerator(asin.getNode(), asin, builder);
      // A Keras step takes its data whole where it is no tuple and its first member where it is
      // one, so a read of its inputs that holds the element whole reads it that way (wala/ML#997):
      // whole over the datasets whose element may be a tensor, a `map` that may also return a
      // structure viewed over the tensors it returns, as the element's mirrored leaf at the root
      // is read, and at position 0 over those that may yield a tuple, the `map` included, rather
      // than through the step's read of position 0, which a receiver that does not resolve leaves
      // with nothing.
      if (inputs && part instanceof DatasetIteratorElementGenerator element) {
        List<TensorGenerator> tensors = tensorDatasets(element.getDatasets(), builder);
        if (!tensors.isEmpty())
          parts.add(new DatasetIteratorElementGenerator(asin.getNode(), tensors));
        for (TensorGenerator dataset : spreadOverReceivers(element.getDatasets(), builder))
          if (dataset instanceof TupleElementProvider tep
              && tep.yieldsTuple(builder)
              && !tep.isStructureAt(builder, List.of(0))
              && !tupleDatasets.contains(dataset)) tupleDatasets.add(dataset);
        continue;
      }
      // A component that is itself a structure, as the pair of a `((x, z), y)` element at [0], is
      // no tensor: its members are read at the longer paths (wala/ML#997).
      if (part instanceof DatasetTupleElementGenerator component
          && component.getUnderlying() instanceof TupleElementProvider underlying
          && underlying.isStructureAt(builder, component.getPath())) continue;
      if (part != null) parts.add(part);
    }
    // One read at position 0 over every dataset that may yield a tuple: a tuple element's generator
    // is keyed on its path, so one per dataset anchored on this read would replay the first one's
    // result for the others.
    if (!tupleDatasets.isEmpty())
      parts.add(
          new DatasetTupleElementGenerator(
              source,
              new DatasetIteratorElementGenerator(lpk.getNode(), tupleDatasets),
              List.of(0)));
    if (parts.isEmpty()) return null;
    return parts.size() == 1 ? parts.get(0) : new CreatorJoin(source, parts);
  }

  /**
   * The parts reading the mirrored dataset element leaves a value holds (wala/ML#1190).
   *
   * @param parts One generator per leaf, path and dataset, or per cutoff leaf.
   * @param only Whether the value holds nothing else but the element allocations of datasets whose
   *     elements are mirrored, which stand for nothing beside the mirror.
   */
  private record MirroredLeaves(List<TensorGenerator> parts, boolean only) {

    /**
     * The join of the parts.
     *
     * @param source The value.
     * @return The generator, or {@code null} when there are no parts.
     */
    TensorGenerator join(PointsToSetVariable source) {
      if (parts.isEmpty()) return null;
      return parts.size() == 1 ? parts.get(0) : new CreatorJoin(source, parts);
    }
  }

  /**
   * The generators of the mirrored dataset element leaves a value holds (wala/ML#1190). A leaf is
   * read as its dataset's element at each path the mirror recorded for it, the reading that seeds
   * the fields holding it: by (dataset, path), not by the upstream leaf, so a source reached at two
   * paths, as in {@code (x, x)}, is read at both and joined. A leaf the mirror reached only past
   * the path length it records is the unknown-marked element. Generators run before the tensor
   * analysis, so an operation over the value reads its type here.
   *
   * @param source The value.
   * @param builder The propagation call graph builder.
   * @return The leaves' parts, or {@code null} when the value holds no mirrored leaf.
   */
  private static MirroredLeaves mirroredLeaves(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    if (source == null
        || !(builder instanceof PythonSSAPropagationCallGraphBuilder python)
        || source.getPointerKey() == null) return null;
    LeafScan scan = leafScan(source.getPointerKey(), python);
    if (scan.leaves().isEmpty()) return null;
    List<TensorGenerator> parts = new ArrayList<>();
    for (ElementMirrorKey leaf : scan.leaves()) {
      if (python.isElementMirrorCutoff(leaf)) parts.add(new DatasetElementGenerator(source, null));
      LeafReading reading = leafReading(leaf, python);
      if (reading == null) continue;
      for (PathReading path : reading.paths()) {
        if (path.path().isEmpty()) {
          parts.add(reading.element().copy());
          continue;
        }
        // A single index reads the element's tuple position, as a subscript of the element does.
        if (path.isIndex() || path.resolves()) {
          DatasetTupleElementGenerator part =
              new DatasetTupleElementGenerator(
                  source, (DatasetIteratorElementGenerator) path.at().copy(), path.path());
          // A memoized reading is the leaf's alone, so every value holding the leaf reads the same
          // element at the path, and the parts share the read.
          parts.add(reading.memoized() ? part.sharingReads(new LeafPath(leaf, path.path())) : part);
        }
      }
    }
    return new MirroredLeaves(parts, scan.only());
  }

  /**
   * What a value's points-to set holds of mirrored dataset element leaves ({@link #leafScan}).
   *
   * @param leaves The leaves, in the set's order.
   * @param only Whether the set holds nothing else but the element allocations of datasets whose
   *     elements are mirrored, which stand for nothing beside the mirror. Not read for a value that
   *     holds no leaf.
   */
  private record LeafScan(List<ElementMirrorKey> leaves, boolean only) {}

  /** The scan of a value that holds no mirrored leaf, as most values do. */
  private static final LeafScan NO_LEAVES = new LeafScan(List.of(), false);

  /**
   * Scans a value's points-to set for mirrored leaves, memoized per builder while an analysis
   * resolves for it, as a leaf's reading is ({@link #leafReading}). The scan reads the value's
   * points-to set and the fields of the datasets its element allocations belong to, which are final
   * when generators run, so it is the same on every dispatch path. A dispatch scans each value it
   * reaches before it consults its own memo, so unmemoized, every visit of a value walked its whole
   * set again (wala/ML#1293).
   *
   * @param key The value's pointer key.
   * @param builder The builder.
   * @return The scan.
   */
  private static LeafScan leafScan(PointerKey key, PythonSSAPropagationCallGraphBuilder builder) {
    Map<PointerKey, LeafScan> scans =
        UNMEMOIZED_WALKS.get() == 0 && WorklistTypeResolver.active(builder) != null
            ? leafScans(builder)
            : null;
    if (scans != null) {
      LeafScan memoized = scans.get(key);
      if (memoized != null) return memoized;
    }
    List<ElementMirrorKey> leaves = new ArrayList<>();
    boolean only = true;
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(key)) {
      if (ik instanceof ElementMirrorKey mirror) {
        if (mirror.isLeaf()) leaves.add(mirror);
        else only = false;
        continue;
      }
      if (!isSuppressedElement(ik, builder)) only = false;
    }
    synchronized (LEAF_SCAN_COUNTS) {
      LEAF_SCAN_COUNTS.computeIfAbsent(builder, b -> new AtomicLong()).incrementAndGet();
    }
    LeafScan scan = leaves.isEmpty() ? NO_LEAVES : new LeafScan(List.copyOf(leaves), only);
    if (scans != null) scans.put(key, scan);
    return scan;
  }

  /**
   * The memoized scans per builder ({@link #leafScan}). Each key holds the builder's call-graph
   * nodes, which keep the weak key reachable, so {@link TensorGenerator#clearCaches} removes the
   * entry.
   */
  private static final Map<PropagationCallGraphBuilder, Map<PointerKey, LeafScan>> LEAF_SCANS =
      new WeakHashMap<>();

  /**
   * The memoized scans of a builder.
   *
   * @param builder The builder.
   * @return Its scans.
   */
  private static Map<PointerKey, LeafScan> leafScans(PropagationCallGraphBuilder builder) {
    synchronized (LEAF_SCANS) {
      return LEAF_SCANS.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    }
  }

  /**
   * Whether a builder has memoized scans, for tests of their release.
   *
   * @param builder The builder.
   * @return {@code true} iff the builder has an entry.
   */
  static boolean hasLeafScans(PropagationCallGraphBuilder builder) {
    synchronized (LEAF_SCANS) {
      return LEAF_SCANS.containsKey(builder);
    }
  }

  /**
   * How many scans were computed per builder, for tests that a value is scanned once. The counts
   * hold nothing of the builder, so its entry expires with it.
   */
  private static final Map<PropagationCallGraphBuilder, AtomicLong> LEAF_SCAN_COUNTS =
      new WeakHashMap<>();

  /**
   * How many scans were computed for a builder.
   *
   * @param builder The builder.
   * @return The count.
   */
  static long leafScanCount(PropagationCallGraphBuilder builder) {
    synchronized (LEAF_SCAN_COUNTS) {
      AtomicLong scans = LEAF_SCAN_COUNTS.get(builder);
      return scans == null ? 0 : scans.get();
    }
  }

  /**
   * How a mirrored leaf is read (wala/ML#1190): the datasets its element belongs to, the whole
   * element over them, and its element at each path the mirror recorded for it. It depends on the
   * leaf alone, since the call graph and the pointer analysis are final when generators run.
   *
   * @param datasets The datasets ({@link #mirroredDatasets}), never empty.
   * @param element The whole element, read over the spread datasets where each one's is a tensor.
   * @param paths The element at each path, in the mirror's order.
   * @param memoized Whether this is the reading memoized for the leaf ({@link #leafReading}), which
   *     every value holding the leaf reads, and not one that holds for a dispatch path only.
   */
  private record LeafReading(
      List<TensorGenerator> datasets,
      DatasetIteratorElementGenerator element,
      List<PathReading> paths,
      boolean memoized) {}

  /**
   * What identifies a mirrored leaf's element at one of its paths, as its memoized reading reads
   * it, among the shared reads of an element ({@link DatasetTupleElementGenerator#sharingReads}).
   *
   * @param leaf The leaf.
   * @param path The path.
   */
  private record LeafPath(ElementMirrorKey leaf, List<Object> path) {}

  /**
   * A mirrored leaf's element at one of its paths.
   *
   * @param path The path, empty for the whole element.
   * @param at The element at the path ({@link #leafElementAt}), or {@code null} for an empty path.
   * @param resolves Whether {@code at} resolves the path, read only for a path that is neither
   *     empty nor a single index, and {@code false} for those.
   */
  private record PathReading(
      List<Object> path, DatasetIteratorElementGenerator at, boolean resolves) {

    /**
     * Whether the path is a single index, which reads the element's tuple position.
     *
     * @return {@code true} iff it is.
     */
    boolean isIndex() {
      return this.path.size() == 1 && this.path.get(0) instanceof Integer;
    }
  }

  /**
   * How a mirrored leaf is read, memoized per builder while an analysis resolves for it, as a
   * dispatch is. Every value holding the leaf reads it the same way, and a dispatch reads each
   * value's leaves before its memo, so unmemoized, each read of a value spread the leaf's datasets
   * and read their structures at each path again: a whole-project analysis spent hours collecting
   * its dataflow sources on it (wala/ML#1269). A reading during which a dispatch reached a source
   * the thread is resolving holds for that path only ({@link DispatchPath}), so it is not memoized.
   *
   * @param leaf The leaf.
   * @param builder The builder.
   * @return The reading, or {@code null} when the leaf belongs to no dataset.
   */
  private static LeafReading leafReading(
      ElementMirrorKey leaf, PythonSSAPropagationCallGraphBuilder builder) {
    Map<ElementMirrorKey, Optional<LeafReading>> readings =
        UNMEMOIZED_WALKS.get() == 0 && WorklistTypeResolver.active(builder) != null
            ? leafReadings(builder)
            : null;
    if (readings != null) {
      Optional<LeafReading> memoized = readings.get(leaf);
      if (memoized != null) return memoized.orElse(null);
    }
    long mark = DispatchPath.reachedOnThread();
    LeafReading reading = readLeaf(leaf, builder);
    if (readings != null && DispatchPath.reachedOnThread() == mark) {
      LeafReading memoized =
          reading == null
              ? null
              : new LeafReading(reading.datasets(), reading.element(), reading.paths(), true);
      // A reading of the leaf memoized meanwhile, by a read within this one, stands.
      if (readings.putIfAbsent(leaf, Optional.ofNullable(memoized)) == null) return memoized;
    }
    return reading;
  }

  /**
   * Reads a mirrored leaf ({@link #leafReading}).
   *
   * @param leaf The leaf.
   * @param builder The builder.
   * @return The reading, or {@code null} when the leaf belongs to no dataset.
   */
  private static LeafReading readLeaf(
      ElementMirrorKey leaf, PythonSSAPropagationCallGraphBuilder builder) {
    List<TensorGenerator> datasets = mirroredDatasets(leaf, builder);
    if (datasets.isEmpty()) return null;
    List<TensorGenerator> spread = spreadOverReceivers(datasets, builder);
    // The whole element is read over the spread datasets too, so a transformation of a receiver
    // that may be several datasets reads each one's element on its own (wala/ML#1207), and where
    // each one's element is a tensor, which a leaf at the root is (wala/ML#997).
    DatasetIteratorElementGenerator element =
        new DatasetIteratorElementGenerator(leaf.getNode(), overTensorReturns(spread, builder));
    List<PathReading> paths = new ArrayList<>();
    for (List<Object> path : builder.getElementMirrorPaths(leaf)) {
      if (path.isEmpty()) {
        paths.add(new PathReading(path, null, false));
        continue;
      }
      DatasetIteratorElementGenerator at =
          leafElementAt(leaf.getNode(), datasets, spread, path, builder);
      PathReading reading = new PathReading(path, at, false);
      paths.add(
          reading.isIndex() ? reading : new PathReading(path, at, at.resolvesPath(builder, path)));
    }
    synchronized (LEAF_READS) {
      LEAF_READS.computeIfAbsent(builder, b -> new AtomicLong()).incrementAndGet();
    }
    return new LeafReading(datasets, element, paths, false);
  }

  /**
   * The memoized leaf readings per builder ({@link #leafReading}), an empty {@link Optional} for a
   * leaf that belongs to no dataset. Each value holds the builder's call-graph nodes, which keep
   * the weak key reachable, so {@link TensorGenerator#clearCaches} removes the entry.
   */
  private static final Map<
          PropagationCallGraphBuilder, Map<ElementMirrorKey, Optional<LeafReading>>>
      LEAF_READINGS = new WeakHashMap<>();

  /**
   * The memoized leaf readings of a builder.
   *
   * @param builder The builder.
   * @return Its readings.
   */
  private static Map<ElementMirrorKey, Optional<LeafReading>> leafReadings(
      PropagationCallGraphBuilder builder) {
    synchronized (LEAF_READINGS) {
      return LEAF_READINGS.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    }
  }

  /**
   * Whether a builder has memoized leaf readings, for tests of their release.
   *
   * @param builder The builder.
   * @return {@code true} iff the builder has an entry.
   */
  static boolean hasLeafReadings(PropagationCallGraphBuilder builder) {
    synchronized (LEAF_READINGS) {
      return LEAF_READINGS.containsKey(builder);
    }
  }

  /**
   * How many leaf readings were computed per builder, for tests that a leaf is read once. The
   * counts hold nothing of the builder, so its entry expires with it.
   */
  private static final Map<PropagationCallGraphBuilder, AtomicLong> LEAF_READS =
      new WeakHashMap<>();

  /**
   * How many leaf readings were computed for a builder.
   *
   * @param builder The builder.
   * @return The count.
   */
  static long leafReads(PropagationCallGraphBuilder builder) {
    synchronized (LEAF_READS) {
      AtomicLong reads = LEAF_READS.get(builder);
      return reads == null ? 0 : reads.get();
    }
  }

  /**
   * How many times a mirrored leaf's types were read per builder, for tests that a nested read of a
   * leaf is a lookup (wala/ML#1270). The counts hold nothing of the builder, so its entry expires
   * with it.
   */
  private static final Map<PropagationCallGraphBuilder, AtomicLong> LEAF_TYPE_READS =
      new WeakHashMap<>();

  /**
   * How many times a mirrored leaf's types were read for a builder.
   *
   * @param builder The builder.
   * @return The count.
   */
  static long leafTypeReads(PropagationCallGraphBuilder builder) {
    synchronized (LEAF_TYPE_READS) {
      AtomicLong reads = LEAF_TYPE_READS.get(builder);
      return reads == null ? 0 : reads.get();
    }
  }

  /**
   * A mirrored leaf's tensor types (wala/ML#1190): its dataset's element at each path the mirror
   * recorded for it, by (dataset, path), joined over the paths and the datasets, and the
   * unknown-marked element when the mirror reached it only past the length it records. The field
   * seeds and the value reads both read a leaf through this.
   *
   * @param leaf The leaf.
   * @param builder The propagation call graph builder.
   * @return The types.
   */
  static Set<TensorType> mirroredLeafTypes(
      ElementMirrorKey leaf, PropagationCallGraphBuilder builder) {
    Set<TensorType> ret = HashSetFactory.make();
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder python)) return ret;
    synchronized (LEAF_TYPE_READS) {
      LEAF_TYPE_READS.computeIfAbsent(builder, b -> new AtomicLong()).incrementAndGet();
    }
    if (python.isElementMirrorCutoff(leaf)) ret.add(new TensorType(DType.UNKNOWN, null));
    LeafReading reading = leafReading(leaf, python);
    if (reading == null) return ret;
    for (PathReading path : reading.paths()) {
      if (path.path().isEmpty()) {
        ret.addAll(reading.element().copy().getTensorTypes(builder));
        continue;
      }
      // A single index reads the element's tuple position, as a subscript of the element does.
      if (path.isIndex())
        ret.addAll(
            ((DatasetIteratorElementGenerator) path.at().copy())
                .getTensorTypesForIndex(builder, (Integer) path.path().get(0)));
      else if (path.resolves())
        ret.addAll(
            ((DatasetIteratorElementGenerator) path.at().copy())
                .getTensorTypesForPath(builder, path.path()));
    }
    return ret;
  }

  /**
   * Datasets whose element is read where it is a tensor, as a mirrored leaf at the element's root
   * is (wala/ML#997): each {@code map} whose function may return both a structure and a tensor, as
   * {@code (x, y)} on one path and {@code x} on another, is read over the tensors it returns,
   * through the transformations whose element follows it. A leaf there is no member of the
   * structure, so the whole element, which joins the structure's members, would type it with the
   * label {@code y}.
   *
   * @param datasets The datasets, spread over their receivers ({@link #spreadOverReceivers}).
   * @param builder The propagation call graph builder.
   * @return The datasets, each viewed over its map's tensor returns where it has such a map.
   */
  private static List<TensorGenerator> overTensorReturns(
      List<TensorGenerator> datasets, PropagationCallGraphBuilder builder) {
    List<TensorGenerator> ret = new ArrayList<>();
    for (TensorGenerator dataset : datasets)
      ret.add(overTensorReturns(dataset, builder, DatasetGenerator.SPREAD_DEPTH));
    return ret;
  }

  /**
   * A dataset whose element is read where it is a tensor ({@link #overTensorReturns(List,
   * PropagationCallGraphBuilder)}).
   *
   * @param dataset The dataset.
   * @param builder The propagation call graph builder.
   * @param depth How many more transformations to follow.
   * @return The view, or the dataset itself when no {@code map} it follows returns both.
   */
  private static TensorGenerator overTensorReturns(
      TensorGenerator dataset, PropagationCallGraphBuilder builder, int depth) {
    if (dataset instanceof DatasetMapGenerator map && map.returnsStructureAndTensor(builder))
      return map.overTensorReturns();
    if (depth <= 0 || !(dataset instanceof DatasetGenerator dg && dg.elementFollowsReceiver()))
      return dataset;
    // A receiver that may be several datasets the spread could not separate stays whole, since a
    // view fixed to one of them would leave the others out.
    List<TensorGenerator> receivers = dg.getReceiverGenerators(builder);
    if (receivers != null && receivers.size() > 1) return dataset;
    TensorGenerator receiver = dg.getReceiverGenerator(builder);
    if (receiver == null) return dataset;
    TensorGenerator view = overTensorReturns(receiver, builder, depth - 1);
    return view == receiver ? dataset : dg.overReceiver(view);
  }

  /**
   * Datasets spread over the datasets their receivers may be ({@link DatasetGenerator#spread}), so
   * a read at a path follows each of them rather than the first that resolves (wala/ML#1199).
   *
   * @param datasets The datasets' generators.
   * @param builder The propagation call graph builder.
   * @return The spread datasets, without duplicates; a dataset whose chain cannot be spread is
   *     kept.
   */
  private static List<TensorGenerator> spreadOverReceivers(
      List<TensorGenerator> datasets, PropagationCallGraphBuilder builder) {
    List<TensorGenerator> ret = new ArrayList<>();
    for (TensorGenerator dataset : datasets) {
      List<TensorGenerator> parts = DatasetGenerator.spread(builder, dataset, new ArrayList<>());
      for (TensorGenerator part : parts == null ? List.of(dataset) : parts)
        if (!ret.contains(part)) ret.add(part);
    }
    return ret;
  }

  /**
   * The element a mirrored leaf is read from at a path (wala/ML#1199): the spread datasets with no
   * structure at the path, since a leaf there came from a dataset whose element has a tensor there.
   * In {@code (flat if flag else pair).batch(2)}, a leaf at position 0 is the flat dataset's
   * tensor, not the pair's tuple at position 0.
   *
   * @param node The node the element is anchored on, the leaf's.
   * @param datasets The leaf's datasets ({@link #mirroredDatasets}).
   * @param spread The datasets spread over their receivers ({@link #spreadOverReceivers}).
   * @param path The path.
   * @param builder The propagation call graph builder.
   * @return The element, over the given datasets when every spread one has a structure there.
   */
  private static DatasetIteratorElementGenerator leafElementAt(
      CGNode node,
      List<TensorGenerator> datasets,
      List<TensorGenerator> spread,
      List<Object> path,
      PropagationCallGraphBuilder builder) {
    List<TensorGenerator> at = new ArrayList<>();
    for (TensorGenerator dataset : spread)
      if (!(dataset instanceof TupleElementProvider tep && tep.isStructureAt(builder, path)))
        at.add(dataset);
    return new DatasetIteratorElementGenerator(node, at.isEmpty() ? datasets : at);
  }

  /**
   * The tensor types a description from a located source describes (wala/ML#1280): its dataset's
   * element at the description's path, read as a mirrored leaf is ({@link #mirroredLeafTypes}). The
   * value the description copies is not read, since it stands for the element of every dataset made
   * from the one that produced it: a member of what a {@code map} function returns is described for
   * the mapped dataset and, with the batch axis, for a batch of it.
   *
   * @param descriptor The description, with a receiver ({@link DescriptorKey#getReceiver}).
   * @param builder The propagation call graph builder.
   * @return The types, never empty: the unknown-marked element when the description has no path,
   *     its receiver no dataset generator, or the dataset no type at the path, since a description
   *     describes a tensor whatever the analysis reads for it.
   */
  static Set<TensorType> describedElementTypes(
      DescriptorKey descriptor, PropagationCallGraphBuilder builder) {
    Set<TensorType> ret = HashSetFactory.make();
    List<Object> path = descriptor.getPath();
    AllocationSiteInNode receiver = findAllocationSiteInNode(descriptor.getReceiver());
    if (path != null && receiver != null) {
      List<TensorGenerator> datasets = producedDatasets(receiver.getNode(), builder);
      if (!datasets.isEmpty()) {
        List<TensorGenerator> spread = spreadOverReceivers(datasets, builder);
        CGNode node = receiver.getNode();
        if (path.isEmpty())
          ret.addAll(
              new DatasetIteratorElementGenerator(node, overTensorReturns(spread, builder))
                  .getTensorTypes(builder));
        else {
          DatasetIteratorElementGenerator at = leafElementAt(node, datasets, spread, path, builder);
          if (at.resolvesPath(builder, path)) ret.addAll(at.getTensorTypesForPath(builder, path));
        }
      }
    }
    if (ret.isEmpty()) ret.add(new TensorType(DType.UNKNOWN, null));
    return ret;
  }

  /**
   * The generators of the dataset a mirrored key's element belongs to (wala/ML#1190), read in the
   * frame of each call to the producer whose summary mirrored it: the call's result there is the
   * dataset the program built, with its arguments resolved in the program's frame, where a
   * generator anchored on the summary's own allocation reads them without it. A producer with no
   * such caller is read from the summary's allocation.
   *
   * @param key The mirrored key.
   * @param builder The propagation call graph builder.
   * @return The dataset generators, without duplicates.
   */
  static List<TensorGenerator> mirroredDatasets(
      ElementMirrorKey key, PropagationCallGraphBuilder builder) {
    List<TensorGenerator> ret = producedDatasets(key.getNode(), builder);
    if (!ret.isEmpty()) return ret;
    return DatasetIteratorElementGenerator.datasetsIn(
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key.getDataset())),
        builder);
  }

  /**
   * The generators of the datasets a producer's summary returns, read in the frame of each call to
   * it ({@link #mirroredDatasets}).
   *
   * @param producer The node of the producer's summary.
   * @param builder The propagation call graph builder.
   * @return The dataset generators, without duplicates, and empty for a producer no call with a
   *     result reaches.
   */
  private static List<TensorGenerator> producedDatasets(
      CGNode producer, PropagationCallGraphBuilder builder) {
    List<TensorGenerator> ret = new ArrayList<>();
    CallGraph cg = builder.getCallGraph();
    for (CGNode caller : Iterator2Iterable.make(cg.getPredNodes(producer))) {
      if (caller.getIR() == null) continue;
      for (CallSiteReference site : Iterator2Iterable.make(cg.getPossibleSites(caller, producer))) {
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(site)) {
          if (!call.hasDef()) continue;
          PointerKey result =
              builder
                  .getPointerAnalysis()
                  .getHeapModel()
                  .getPointerKeyForLocal(caller, call.getDef());
          PointsToSetVariable variable = getPointsToSetVariable(result, builder);
          if (variable == null) continue;
          TensorGenerator generator =
              tryGetGenerator(variable, builder, new DispatchPath(UNMEMOIZED_WALKS.get() == 0));
          if (generator instanceof DatasetGenerator && !ret.contains(generator)) ret.add(generator);
        }
      }
    }
    return ret;
  }

  /**
   * Whether a key is the element, or a component of the element, the iterator allocates for
   * datasets whose elements are all mirrored, which stands for nothing beside the mirror
   * (wala/ML#1190).
   *
   * @param ik The key.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the key is such an allocation.
   */
  private static boolean isSuppressedElement(InstanceKey ik, PropagationCallGraphBuilder builder) {
    AllocationSiteInNode asin = findAllocationSiteInNode(ik);
    if (asin == null) return false;
    TypeReference type = asin.concreteType().getReference();
    if (!type.equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)
        && TensorFlowTypes.datasetElementComponentIndex(type) < 0) return false;
    List<AllocationSiteInNode> datasets =
        DatasetIteratorElementGenerator.datasetAllocationsOf(asin, builder);
    return !datasets.isEmpty()
        && datasets.stream().allMatch(dataset -> isElementMirrored(dataset, builder));
  }

  /**
   * Whether an iterated value holds datasets only, each of whose element is mirrored ({@link
   * #isElementMirrored}), so iterating it yields the element's objects (wala/ML#164).
   *
   * @param builder The propagation call graph builder.
   * @param iterated The iterated value.
   * @return {@code true} iff the value holds at least one dataset and only mirrored ones.
   */
  private static boolean iteratesMirroredDatasetsOnly(
      PropagationCallGraphBuilder builder, PointsToSetVariable iterated) {
    if (iterated == null || iterated.getPointerKey() == null) return false;
    boolean any = false;
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(iterated.getPointerKey())) {
      AllocationSiteInNode asin = findAllocationSiteInNode(ik);
      if (asin == null || !isElementMirrored(asin, builder)) return false;
      any = true;
    }
    return any;
  }

  /**
   * Whether a dataset's element is mirrored (wala/ML#1190): its {@code mirrored_element} field
   * holds its element's objects, a mirror's copy of the structure the dataset was built from or
   * what a {@code map} function returns (wala/ML#164), and its {@code legacy_element} field holds
   * no marker that it, or part of it, is not, as a dataset that one call makes with a pair and
   * another without carries, or a zip of a dataset whose element is not mirrored.
   *
   * @param dataset The dataset's allocation.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the dataset carries a mirrored element.
   *     <p>Every reader of the element the iterator allocates decides through this predicate, so a
   *     mirrored dataset's element is read through its mirror alone.
   */
  static boolean isElementMirrored(
      AllocationSiteInNode dataset, PropagationCallGraphBuilder builder) {
    IField element =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    PythonTypes.Root,
                    Atom.findOrCreateUnicodeAtom("mirrored_element"),
                    PythonTypes.Root));
    if (element == null) return false;
    IField legacy =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    PythonTypes.Root,
                    Atom.findOrCreateUnicodeAtom("legacy_element"),
                    PythonTypes.Root));
    if (legacy != null
        && !builder
            .getPointerAnalysis()
            .getPointsToSet(builder.getPointerKeyForInstanceField(dataset, legacy))
            .isEmpty()) return false;
    OrdinalSet<InstanceKey> mirrored =
        builder
            .getPointerAnalysis()
            .getPointsToSet(builder.getPointerKeyForInstanceField(dataset, element));
    return !mirrored.isEmpty() && !hasEmptyPosition(builder, mirrored);
  }

  /**
   * The most structure levels {@link #hasEmptyPosition} descends, as the mirror copies no deeper.
   */
  private static final int MIRRORED_STRUCTURE_DEPTH = 8;

  /**
   * Whether a mirrored element's structure has a position holding nothing: a member of a tuple,
   * list or dict whose field points to no key, as a member an operation without a summary makes
   * does. Such a member is a value the analysis has not modeled, not one that is absent, so the
   * element read through the mirror alone would read it as no tensor; the dataset is read through
   * its generator instead, which reads it as unknown.
   *
   * @param builder The propagation call graph builder.
   * @param roots The keys of the element.
   * @return {@code true} iff some position of the structure, within {@link
   *     #MIRRORED_STRUCTURE_DEPTH} levels, holds nothing.
   */
  private static boolean hasEmptyPosition(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> roots) {
    IClassHierarchy cha = builder.getClassHierarchy();
    AstPointerKeyFactory factory = (AstPointerKeyFactory) builder.getPointerKeyFactory();
    Set<InstanceKey> seen = HashSetFactory.make();
    List<InstanceKey> level = new ArrayList<>();
    for (InstanceKey root : roots) level.add(root);
    for (int depth = 0; depth < MIRRORED_STRUCTURE_DEPTH && !level.isEmpty(); depth++) {
      List<InstanceKey> next = new ArrayList<>();
      for (InstanceKey structure : level) {
        if (!seen.add(structure)
            || structure.concreteType() == null
            || !TupleElementProvider.isElementStructure(cha, structure.concreteType())) continue;
        for (InstanceKey name :
            builder
                .getPointerAnalysis()
                .getPointsToSet(factory.getPointerKeyForObjectCatalog(structure))) {
          if (!(name instanceof ConstantKey<?> constant)) continue;
          Object value = constant.getValue();
          // A position is named by an index or a key, an integer or a string, whatever the
          // structure's class, as the copy reads it; a name that is no position, such as an
          // attribute, can only send the dataset to its generator, which reads it as unknown.
          if (!(value instanceof String) && !(value instanceof Number)) continue;
          IField field =
              cha.resolveField(
                  FieldReference.findOrCreate(
                      PythonTypes.Root,
                      Atom.findOrCreateUnicodeAtom(String.valueOf(value)),
                      PythonTypes.Root));
          if (field == null) continue;
          OrdinalSet<InstanceKey> member =
              builder
                  .getPointerAnalysis()
                  .getPointsToSet(builder.getPointerKeyForInstanceField(structure, field));
          if (member.isEmpty()) return true;
          for (InstanceKey key : member) next.add(key);
        }
      }
      level = next;
    }
    return false;
  }

  /**
   * The value an {@code iter} call in a node iterates, when the given iterator is that call's
   * result (wala/ML#1010).
   *
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @param node The node holding the iterator.
   * @param iteratorVn The iterator's value number in {@code node}.
   * @return The iterated value's variable, or {@code null} when the iterator is no {@code iter}
   *     call's result there or the variable is not materialized.
   */
  private static PointsToSetVariable iterArgument(
      PropagationCallGraphBuilder builder, CGNode node, int iteratorVn) {
    SSAInstruction def = node.getDU().getDef(iteratorVn);
    if (!(def instanceof SSAAbstractInvokeInstruction iterCall) || iterCall.getNumberOfUses() < 2)
      return null;
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, iterCall.getCallSite()))
      if (callee.getMethod().getReference().getDeclaringClass().equals(PythonTypes.ITER_BUILTIN))
        // An iterator over `reversed(y)` yields the elements of `y` (wala/ML#1099).
        return getPointsToSetVariable(
            builder
                .getPointerAnalysis()
                .getHeapModel()
                .getPointerKeyForLocal(node, reversedIterable(node, iterCall.getUse(1), builder)),
            builder);
    return null;
  }

  /**
   * The element generator of a container an iterator's summary allocated and stores (wala/ML#1010):
   * the generator of the summary node that allocated each container, where every one is a
   * dataset's, joined over the containers.
   *
   * @param builder The propagation call graph builder.
   * @param value A {@code next} result holding only containers.
   * @return The element generator, or {@code null} when some container was not allocated by a
   *     dataset's summary, which leaves the value to the other element kinds.
   */
  private static TensorGenerator storedElement(
      PropagationCallGraphBuilder builder, PointsToSetVariable value) {
    List<TensorGenerator> datasets = new ArrayList<>();
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(value.getPointerKey()))) {
      AllocationSiteInNode asin = findAllocationSiteInNode(ik);
      if (asin == null) return null;
      TensorGenerator allocator = TensorGenerator.createManualGenerator(asin.getNode(), builder);
      if (!(allocator instanceof DatasetGenerator)) return null;
      datasets.add(allocator);
    }
    return datasets.isEmpty() ? null : new DatasetIteratorElementGenerator(value, datasets);
  }

  /**
   * Whether a value's points-to set is non-empty and holds only Python containers (lists, tuples,
   * sets, dictionaries), which are no tensors (wala/ML#1010).
   *
   * @param builder The propagation call graph builder.
   * @param value The value.
   * @return {@code true} iff every key in the value's points-to set is a container.
   */
  private static boolean holdsContainersOnly(
      PropagationCallGraphBuilder builder, PointsToSetVariable value) {
    if (value == null) return false;
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(value.getPointerKey()));
    if (pts == null || pts.isEmpty()) return false;
    IClassHierarchy cha = builder.getClassHierarchy();
    for (InstanceKey ik : pts) {
      IClass type = ik.concreteType();
      boolean container = false;
      for (TypeReference t :
          List.of(PythonTypes.list, PythonTypes.tuple, PythonTypes.set, PythonTypes.dict)) {
        IClass c = cha.lookupClass(t);
        if (c != null && cha.isSubclassOf(type, c)) container = true;
      }
      if (!container) return false;
    }
    return true;
  }

  /**
   * Whether an iterator a {@code next} call reads is made by {@code iter} over values that are all
   * Python containers (lists, tuples, sets or dictionaries), whose elements are stored values
   * rather than slices of a tensor (wala/ML#1010).
   *
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @param node The node of the {@code next} call.
   * @param iteratorVn The iterator's value number in {@code node}.
   * @return {@code true} iff the iterator is an {@code iter} call's result in {@code node} whose
   *     argument's points-to set is non-empty and holds Python containers only.
   */
  private static boolean iteratesPythonContainersOnly(
      PropagationCallGraphBuilder builder, CGNode node, int iteratorVn) {
    SSAInstruction def = node.getDU().getDef(iteratorVn);
    if (!(def instanceof SSAAbstractInvokeInstruction iterCall) || iterCall.getNumberOfUses() < 2)
      return false;
    boolean viaIter = false;
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, iterCall.getCallSite()))
      if (callee.getMethod().getReference().getDeclaringClass().equals(PythonTypes.ITER_BUILTIN))
        viaIter = true;
    if (!viaIter) return false;
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(
                    builder
                        .getPointerAnalysis()
                        .getHeapModel()
                        .getPointerKeyForLocal(
                            node, reversedIterable(node, iterCall.getUse(1), builder))));
    if (pts == null || pts.isEmpty()) return false;
    IClassHierarchy cha = builder.getClassHierarchy();
    for (InstanceKey ik : pts) {
      IClass type = ik.concreteType();
      boolean container = false;
      for (TypeReference t :
          List.of(PythonTypes.list, PythonTypes.tuple, PythonTypes.set, PythonTypes.dict)) {
        IClass c = cha.lookupClass(t);
        if (c != null && cha.isSubclassOf(type, c)) container = true;
      }
      if (!container) return false;
    }
    return true;
  }

  private static PointsToSetVariable getPointsToSetVariable(
      PointerKey key, PropagationCallGraphBuilder builder) {
    // Materializing an implicitly-represented key makes WALA dump the entire call graph's IR via an
    // unconditional debug print (wala/ML#573); skip it (the caller treats null as "no PTS").
    if (builder.getPropagationSystem().isImplicit(key)) return null;
    try {
      return builder.getPropagationSystem().findOrCreatePointsToSet(key);
    } catch (UnimplementedError e) {
      LOGGER.log(Level.FINE, "Could not get points-to set for " + key, e);
      return null;
    }
  }

  /**
   * Resolves a {@link DatasetGenerator} for a dataset stored at index {@code index} of a {@code
   * list}/{@code tuple} and read back (e.g. {@code [ds_a, ds_b][0]} or a tuple unpack of a dataset
   * pair). The def-chain alone misses it because the retrieved variable's def is a container
   * getfield, not a dataset op. Unlike a points-to-set collapse (which keeps only the final dataset
   * instance and loses the transformation chain), this recurses on the stored <em>variable</em>, so
   * a chained dataset (e.g. {@code from_tensor_slices(...).map(...)}) keeps its full generator. Two
   * paths: a local-IR scan of the container's property writes (intraprocedural, the precise case),
   * then the container instance's field (interprocedural, when populated in another node). Mirrors
   * {@code DatasetChooseFromDatasetsGenerator}'s list-element extraction. wala/ML#648.
   *
   * @param node The {@link CGNode} containing the container read.
   * @param containerVn The value number of the list/tuple the dataset was read from.
   * @param index The element index read.
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param visited The recursion guard threaded through {@link #tryGetGenerator}.
   * @return A {@link DatasetGenerator} for the stored dataset, or {@code null} if none is found.
   */
  private static TensorGenerator containerElementDatasetGenerator(
      CGNode node,
      int containerVn,
      int index,
      PropagationCallGraphBuilder builder,
      DispatchPath visited) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();

    // Path 1: the container was built locally; scan its property writes for the one at `index` and
    // recurse on the stored value's variable, preserving the dataset's full generator chain. Works
    // even when the container's pointer key is implicit (no materialized points-to set).
    DefUse du = node.getDU();
    if (du.getDef(containerVn) instanceof SSANewInstruction) {
      for (Iterator<SSAInstruction> uses = du.getUses(containerVn); uses.hasNext(); ) {
        SSAInstruction use = uses.next();
        if (use instanceof AstPropertyWrite) {
          AstPropertyWrite write = (AstPropertyWrite) use;
          if (write.getObjectRef() == containerVn
              && constantMemberEquals(node, write.getMemberRef(), index, builder)) {
            PointsToSetVariable valueSrc =
                getPointsToSetVariable(
                    pa.getHeapModel().getPointerKeyForLocal(node, write.getValue()), builder);
            TensorGenerator generator = tryGetGenerator(valueSrc, builder, visited);
            if (generator instanceof DatasetGenerator) return generator;
          }
        }
      }
    }

    // Path 2: the container was populated in another node; read its field instance directly.
    PointerKey containerKey = pa.getHeapModel().getPointerKeyForLocal(node, containerVn);
    for (InstanceKey ik : excludeClientOnlyKeys(pa.getPointsToSet(containerKey))) {
      AllocationSiteInNode asin;
      try {
        asin = getAllocationSiteInNode(ik);
      } catch (IllegalArgumentException e) {
        continue;
      }
      if (asin == null) continue;
      TypeReference reference = asin.concreteType().getReference();
      if (!reference.equals(PythonTypes.list) && !reference.equals(PythonTypes.tuple)) continue;
      IField field =
          builder
              .getClassHierarchy()
              .resolveField(
                  FieldReference.findOrCreate(
                      reference, findOrCreateAsciiAtom(Integer.toString(index)), PythonTypes.Root));
      if (field == null) continue;
      PointsToSetVariable fieldSrc =
          getPointsToSetVariable(builder.getPointerKeyForInstanceField(asin, field), builder);
      TensorGenerator generator = tryGetGenerator(fieldSrc, builder, visited);
      if (generator instanceof DatasetGenerator) return generator;
    }
    return null;
  }

  /**
   * The generator of the value a tuple literal holds at a constant index, read off the literal's
   * own element write in the allocating node (wala/ML#1027); see the property-read arm. A tuple has
   * exactly one write per index, its literal's, and cannot be mutated, so that write is the
   * element. A list literal declines: an item assignment after construction, in this node or in a
   * callee the list escapes to, is a further write to the same index, so the literal's write alone
   * is a first member picked over the set of writes, and a callee's write is not visible here.
   *
   * @param node The node allocating the literal and reading it.
   * @param objRef The literal's value number.
   * @param index The constant index read.
   * @param builder The propagation call graph builder.
   * @param visited The sources already being dispatched.
   * @return The written value's generator, or {@code null} when the object is no tuple literal of
   *     this node, writes no such index, or the value has no generator.
   */
  private static TensorGenerator literalElementGenerator(
      CGNode node,
      int objRef,
      int index,
      PropagationCallGraphBuilder builder,
      DispatchPath visited) {
    IR ir = node.getIR();
    DefUse du = node.getDU();
    if (ir == null || du == null) return null;
    if (!(du.getDef(objRef) instanceof SSANewInstruction alloc)) return null;
    TypeReference type = alloc.getConcreteType();
    if (!type.equals(PythonTypes.tuple)) return null;
    SymbolTable symtab = ir.getSymbolTable();
    for (Iterator<SSAInstruction> uses = du.getUses(objRef); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof AstPropertyWrite write) || write.getObjectRef() != objRef) continue;
      if (!symtab.isConstant(write.getMemberRef())) continue;
      Object member = symtab.getConstantValue(write.getMemberRef());
      long written = member instanceof Integer i ? i : member instanceof Long l ? l : -1;
      if (written != index) continue;
      PointsToSetVariable value =
          getPointsToSetVariable(
              builder
                  .getPointerAnalysis()
                  .getHeapModel()
                  .getPointerKeyForLocal(node, write.getValue()),
              builder);
      return value == null ? null : tryGetGenerator(value, builder, visited);
    }
    return null;
  }

  /**
   * The predecessors of a variable in the assignment graph, and, for a layer's {@code inputs}
   * formal that takes its argument converted (wala/ML#1428), that argument: the conversion binds it
   * by a statement that is no assignment, so the graph has no edge for it, and a walk back from the
   * formal would stop there.
   *
   * @param builder The propagation call graph builder.
   * @param assignmentGraph The propagation system's assignment graph.
   * @param variable The variable.
   * @return Its predecessors.
   */
  private static Iterator<PointsToSetVariable> assignmentPredecessors(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> assignmentGraph,
      PointsToSetVariable variable) {
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder python))
      return assignmentGraph.getPredNodes(variable);
    Set<PointerKey> arguments = python.getCallInputArguments(variable.getPointerKey());
    if (arguments.isEmpty()) return assignmentGraph.getPredNodes(variable);
    List<PointsToSetVariable> predecessors = new ArrayList<>();
    assignmentGraph.getPredNodes(variable).forEachRemaining(predecessors::add);
    for (PointerKey argument : arguments)
      if (!builder.getPropagationSystem().isImplicit(argument))
        predecessors.add(builder.getPropagationSystem().findOrCreatePointsToSet(argument));
    return predecessors.iterator();
  }

  /**
   * Whether a copy of a structure in an application's input holds, at a position, an object its
   * conversion converted (wala/ML#1428).
   *
   * @param builder The propagation call graph builder.
   * @param copy The copy.
   * @param index The position.
   * @return {@code true} iff the copy's element at the position may be a conversion.
   */
  private static boolean holdsConversion(
      PropagationCallGraphBuilder builder, CallInputKey copy, int index) {
    IField field =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    PythonTypes.Root,
                    Atom.findOrCreateUnicodeAtom(String.valueOf(index)),
                    PythonTypes.Root));
    if (field == null) return true;
    for (InstanceKey element :
        builder
            .getPointerAnalysis()
            .getPointsToSet(builder.getPointerKeyForInstanceField(copy, field)))
      if (element instanceof CallInputKey) return true;
    return false;
  }

  /**
   * The generator of the value a tuple literal holds at a constant index, where the literal reaches
   * the reading node as a parameter or as a call's result: the join, over every tuple literal in
   * the value's points-to set, of {@link #literalElementGenerator} read in the literal's allocating
   * node. A literal is immutable, so its own write at the index is the element whichever caller
   * passed it or callee returned it (wala/ML#1261).
   *
   * @param source The read's {@link PointsToSetVariable}, anchoring a join.
   * @param node The node reading the parameter or the call's result.
   * @param objRef The value number of the parameter or the call's result.
   * @param index The constant index read.
   * @param builder The propagation call graph builder.
   * @param visited The sources already being dispatched.
   * @return The join of the literals' element generators, or {@code null} unless every member of
   *     the value's points-to set is a tuple literal whose element at the index has a generator: a
   *     member of another kind, or an element with none, is typed only through the heap, and a join
   *     omitting it would type the read as the other members alone.
   */
  private static TensorGenerator passedLiteralElementGenerator(
      PointsToSetVariable source,
      CGNode node,
      int objRef,
      int index,
      PropagationCallGraphBuilder builder,
      DispatchPath visited) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    List<TensorGenerator> parts = new ArrayList<>();
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, objRef)))) {
      // A copy `Layer.__call__` makes of a tuple in its input has its source's positions
      // (wala/ML#1428), so its element is its source's where nothing there was converted; a
      // converted element is typed only through the heap.
      if (ik instanceof CallInputKey copy && !copy.isLeaf()) {
        if (holdsConversion(builder, copy, index)) return null;
        ik = copy.getSource();
      }
      AllocationSiteInNode asin;
      try {
        asin = getAllocationSiteInNode(ik);
      } catch (IllegalArgumentException e) {
        return null;
      }
      if (asin == null || !asin.concreteType().getReference().equals(PythonTypes.tuple))
        return null;
      IR allocatingIR = asin.getNode().getIR();
      if (allocatingIR == null) return null;
      // A site the node's IR does not hold, as a summary's synthesized allocation, has no literal.
      SSANewInstruction alloc = null;
      for (SSAInstruction instruction : allocatingIR.getInstructions())
        if (instruction instanceof SSANewInstruction candidate
            && candidate.getNewSite().equals(asin.getSite())) alloc = candidate;
      if (alloc == null) return null;
      TensorGenerator part =
          literalElementGenerator(asin.getNode(), alloc.getDef(), index, builder, visited);
      // A tuple a builtin's summary holds at one of its positions, as `zip`'s are, has no write
      // that reads an argument the summary reads no positions of, such as a tensor: such an
      // argument gives every element it yields at every position, which is what the summary's
      // order-free tuple holds at the index (wala/ML#1509).
      if (part == null && asin.getNode().getMethod().isWalaSynthetic())
        part = orderFreeElementGenerator(asin.getNode(), alloc.getDef(), index, builder, visited);
      if (part == null) return null;
      parts.add(part);
    }
    if (parts.isEmpty()) return null;
    return parts.size() == 1 ? parts.get(0) : new CreatorJoin(source, parts);
  }

  /**
   * The generator of the value a builtin's summary holds at a constant index in its order-free
   * tuple, for a read of one of the summary's position tuples there (wala/ML#1509). The summary of
   * {@code zip} holds, beside a tuple per position, a tuple whose field {@code j} is any element of
   * argument {@code j}, under the order-free contents of the list it returns. An argument the
   * summary reads no positions of, such as a tensor, gives a position only what it gives every
   * position, so its element there is the order-free tuple's.
   *
   * @param node The summary's node.
   * @param positionRef The value number of the position tuple being read, which is skipped.
   * @param index The constant index read.
   * @param builder The propagation call graph builder.
   * @param visited The sources already being dispatched.
   * @return The join of the order-free tuples' element generators at the index, or {@code null}
   *     when the summary holds no such tuple or none of its elements there has a generator.
   */
  private static TensorGenerator orderFreeElementGenerator(
      CGNode node,
      int positionRef,
      int index,
      PropagationCallGraphBuilder builder,
      DispatchPath visited) {
    IR ir = node.getIR();
    DefUse du = node.getDU();
    if (ir == null || du == null) return null;
    SymbolTable symtab = ir.getSymbolTable();
    List<TensorGenerator> parts = new ArrayList<>();
    for (SSAInstruction instruction : ir.getInstructions()) {
      if (!(instruction instanceof AstPropertyWrite write)
          || !symtab.isConstant(write.getMemberRef())
          || !PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD.equals(
              symtab.getConstantValue(write.getMemberRef()))) continue;
      int held = write.getValue();
      if (held == positionRef || !(du.getDef(held) instanceof SSANewInstruction)) continue;
      TensorGenerator part = literalElementGenerator(node, held, index, builder, visited);
      if (part != null && !parts.contains(part)) parts.add(part);
    }
    if (parts.isEmpty()) return null;
    return parts.size() == 1
        ? parts.get(0)
        : new CreatorJoin(
            getPointsToSetVariable(
                builder
                    .getPointerAnalysis()
                    .getHeapModel()
                    .getPointerKeyForLocal(node, positionRef),
                builder),
            parts);
  }

  /**
   * The generator of a parameter read as a subscript's receiver: the join of the generators of its
   * creators (wala/ML#1009), since the parameter holds whatever any of its callers passed. A
   * creator with no generator contributes nothing, as in {@link CreatorJoin}.
   *
   * @param parameter The parameter's {@link PointsToSetVariable}.
   * @param builder The propagation call graph builder.
   * @param visited The sources already being dispatched.
   * @return The join of the creators' generators; the single-creator dispatch when a creator's
   *     generator is one {@link #isStructuredReceiver} names; or {@code null} when none has one.
   */
  private static TensorGenerator parameterGenerator(
      PointsToSetVariable parameter, PropagationCallGraphBuilder builder, DispatchPath visited) {
    List<TensorGenerator> parts = new ArrayList<>();
    for (PointsToSetVariable creator : findCreators(parameter, builder)) {
      TensorGenerator part = tryGetGenerator(creator, builder, visited);
      LOGGER.fine(
          () ->
              "Subscript receiver "
                  + describe(parameter)
                  + " has creator "
                  + describe(creator)
                  + " with generator "
                  + part
                  + ".");
      if (part != null) parts.add(part);
    }
    if (parts.isEmpty()) return null;
    if (parts.size() == 1) return parts.get(0);
    // The property-read arm's structured cases (a dataset or its element, a `fit` pack, a split, a
    // model, an enumeration) each read their own creator's structure, and the per-creator element
    // join below the arm would peel their elements instead. A receiver with such a creator keeps
    // the single-creator dispatch.
    for (TensorGenerator part : parts)
      if (isStructuredReceiver(part)) return tryGetGenerator(parameter, builder, visited);
    return new CreatorJoin(parameter, parts);
  }

  /**
   * Whether a subscript receiver's generator, or a generator it delegates to, is one the
   * property-read arm reads by its structure rather than by peeling its leading axis.
   *
   * @param generator The receiver's generator.
   * @return {@code true} iff the generator or a delegate is structured.
   */
  private static boolean isStructuredReceiver(TensorGenerator generator) {
    Set<TensorGenerator> seen = HashSetFactory.make();
    for (TensorGenerator current = generator;
        current != null && seen.add(current);
        current =
            current instanceof DelegatingTensorGenerator delegating
                ? delegating.getUnderlying()
                : null)
      // A dataset generator is a tuple-element provider, so the first test covers datasets too.
      if (current instanceof TupleElementProvider
          || current instanceof Split
          || current instanceof Unstack
          || current instanceof Model
          || current instanceof EnumerateGenerator) return true;
    return false;
  }

  /**
   * Whether the given node is a comprehension's function, the synthetic function a comprehension's
   * element or filter expression lowers to (wala/ML#1179).
   *
   * @param node The node.
   * @return {@code true} iff the node's function is a comprehension's.
   */
  static boolean isComprehensionFunction(CGNode node) {
    IClassHierarchy cha = node.getClassHierarchy();
    IClass comprehension = cha.lookupClass(PythonTypes.comprehension);
    return comprehension != null
        && cha.isSubclassOf(node.getMethod().getDeclaringClass(), comprehension);
  }

  /**
   * Whether every value the given local may hold is a Python int: an integer constant, or a {@link
   * PythonTypes#PYTHON_INT} instance, as {@code range}'s elements are. A {@code bool} does not
   * count, since NumPy reads a {@code bool} subscript as a mask (wala/ML#1179).
   *
   * @param node The node of the local.
   * @param vn The local's value number.
   * @param builder The propagation call graph builder, whose pointer analysis holds the local's
   *     values.
   * @return {@code true} iff the local's points-to set is not empty and holds only Python ints.
   */
  private static boolean holdsOnlyInts(CGNode node, int vn, PropagationCallGraphBuilder builder) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    boolean any = false;
    for (InstanceKey key : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn))) {
      any = true;
      if (key instanceof ConstantKey<?> constant) {
        if (!(constant.getValue() instanceof Integer || constant.getValue() instanceof Long))
          return false;
      } else if (!PythonTypes.PYTHON_INT.equals(key.concreteType().getReference())) return false;
    }
    return any;
  }

  /**
   * Whether a subscript's member is an integer index, decided structurally: a constant integer, the
   * result of a call to the {@code int} or {@code len} builtin, or a loop counter bound from {@code
   * next(iter(range(...)))}. A member's points-to set does not decide it: a loop counter's set is
   * often empty, and a {@code slice(...)} result's holds an integer constant, although subscripting
   * by it keeps the axis. The one exception is a comprehension's variable, a parameter of the
   * comprehension's function that the comprehension trampoline binds to the iterable's elements: it
   * is an integer index when every value bound to it is a Python int, as {@code range}'s elements
   * are (wala/ML#1179). Every other member, any other parameter among them, is not an integer
   * index, so its subscript stays unseeded.
   *
   * @param node The node of the subscript.
   * @param memberRef The member's value number.
   * @param builder The propagation call graph builder, whose call graph names the calls' targets.
   * @return {@code true} iff the member is an integer index.
   */
  static boolean readsIntegerIndex(
      CGNode node, int memberRef, PropagationCallGraphBuilder builder) {
    SymbolTable symtab = node.getIR().getSymbolTable();
    if (symtab.isConstant(memberRef)) {
      Object value = symtab.getConstantValue(memberRef);
      return value instanceof Integer || value instanceof Long;
    }
    DefUse du = node.getDU();
    if (du.getDef(memberRef) == null
        && symtab.isParameter(memberRef)
        && isComprehensionFunction(node)) return holdsOnlyInts(node, memberRef, builder);
    if (!(du.getDef(memberRef) instanceof SSAAbstractInvokeInstruction call)) return false;
    if (callsBuiltin(node, call, "int", builder) || callsBuiltin(node, call, "len", builder))
      return true;
    // A `for i in range(n)` counter: `next` over `iter` over a `range` call.
    if (!callsBuiltin(node, call, "next", builder) || call.getNumberOfUses() < 2) return false;
    if (!(du.getDef(call.getUse(1)) instanceof SSAAbstractInvokeInstruction iter)
        || !callsBuiltin(node, iter, "iter", builder)
        || iter.getNumberOfUses() < 2) return false;
    return du.getDef(iter.getUse(1)) instanceof SSAAbstractInvokeInstruction range
        && callsBuiltin(node, range, "range", builder);
  }

  /**
   * Whether a call's every target is the summary of the named builtin, {@code
   * Lwala/builtin/<name>}.
   *
   * @param node The node of the call.
   * @param call The call.
   * @param name The builtin's name.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the call has targets and all are the builtin's.
   */
  static boolean callsBuiltin(
      CGNode node,
      SSAAbstractInvokeInstruction call,
      String name,
      PropagationCallGraphBuilder builder) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    if (targets.isEmpty()) return false;
    String builtin = "Lwala/builtin/" + name;
    for (CGNode target : targets)
      if (!target.getMethod().getDeclaringClass().getName().toString().equals(builtin))
        return false;
    return true;
  }

  /**
   * Returns the constant integer the member reference of a property access resolves to, or {@code
   * null} if it is not a single constant index.
   *
   * @param node The {@link CGNode} of the property access.
   * @param memberRef The value number of the member reference.
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The constant index, or {@code null}.
   */
  private static Integer constantMemberIndex(
      CGNode node, int memberRef, PropagationCallGraphBuilder builder) {
    PointerKey memberKey =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, memberRef);
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey))) {
      if (ik instanceof ConstantKey) {
        Object value = ((ConstantKey<?>) ik).getValue();
        if (value instanceof Integer) return (Integer) value;
        if (value instanceof Long) return ((Long) value).intValue();
        if (value instanceof String) return parseIntOrNull((String) value);
      }
    }
    return null;
  }

  /**
   * Returns whether the member reference of a property access resolves to the constant integer
   * {@code index}.
   *
   * @param node The {@link CGNode} of the property access.
   * @param memberRef The value number of the member reference.
   * @param index The index to compare against.
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} iff the member reference is exactly the constant {@code index}.
   */
  static boolean constantMemberEquals(
      CGNode node, int memberRef, int index, PropagationCallGraphBuilder builder) {
    PointerKey memberKey =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, memberRef);
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey))) {
      if (ik instanceof ConstantKey) {
        Object value = ((ConstantKey<?>) ik).getValue();
        if (value instanceof Integer && (Integer) value == index) return true;
        if (value instanceof Long && ((Long) value).intValue() == index) return true;
        if (value instanceof String && ((String) value).equals(Integer.toString(index)))
          return true;
      }
    }
    return false;
  }

  private static boolean isNonTensorAttribute(String propertyName) {
    return NON_TENSOR_ATTRIBUTES.contains(propertyName);
  }

  /**
   * Duck-typed generator dispatch by the invoke instruction's function-object property name. If
   * {@code call.getUse(0)}'s def is a {@link PythonPropertyRead} whose member points to a {@link
   * ConstantKey} whose value matches a key in {@link #PROPERTY_NAME_GENERATORS}, the corresponding
   * factory function is invoked to construct a generator for {@code source}. Otherwise returns
   * {@code null}.
   *
   * <p>This is the only stable dispatch path for instance-method calls whose receiver's class is
   * lost through unsummarized ops (slices, tuple destructuring, binop results, etc.). Python's
   * runtime attribute lookup is dynamic, so matching by property name is a sound — if coarse —
   * model of its semantics. See wala/ML#356 for the broader context and wala/ML#359 for the
   * structural improvement that would eventually make this path unnecessary.
   *
   * @param source The {@link PointsToSetVariable} that represents the invocation's result value
   *     (the SSA value number that holds the return of the call), passed to the matched generator's
   *     constructor as its source. This is the same {@code source} the factory's caller wants a
   *     generator for; the helper does not rewrite it.
   * @param call The {@link SSAAbstractInvokeInstruction} whose function object is inspected. {@code
   *     call.getUse(0)} is the callable's SSA value number; its def is checked for a {@link
   *     PythonPropertyRead} pattern.
   * @param node The {@link CGNode} that contains {@code call}. Used to look up the member-ref value
   *     number's def and points-to set.
   * @param vn The SSA value number of {@code source} within {@code node}. Used only for diagnostic
   *     logging so the trace identifies the specific call site.
   * @param builder The {@link PropagationCallGraphBuilder} used to resolve the member-ref points-to
   *     set (which is where the {@link ConstantKey} for the property name lives).
   * @return A new {@link TensorGenerator} constructed by the matched entry in {@link
   *     #PROPERTY_NAME_GENERATORS}, or {@code null} if the function object is not a property read
   *     with a constant-string member, or if the member name has no entry in the registry.
   */
  private static TensorGenerator dispatchByPropertyName(
      PointsToSetVariable source,
      SSAAbstractInvokeInstruction call,
      CGNode node,
      int vn,
      PropagationCallGraphBuilder builder) {
    if (call.getNumberOfUses() == 0) return null;
    SSAInstruction funcDef = node.getDU().getDef(call.getUse(0));
    if (!(funcDef instanceof PythonPropertyRead)) return null;
    PythonPropertyRead funcRead = (PythonPropertyRead) funcDef;
    PointerKey memberKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, funcRead.getMemberRef());
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey))) {
      if (!(ik instanceof ConstantKey)) continue;
      Object value = ((ConstantKey<?>) ik).getValue();
      if (!(value instanceof String)) continue;
      Function<PointsToSetVariable, TensorGenerator> constructor =
          PROPERTY_NAME_GENERATORS.get((String) value);
      if (constructor != null) {
        LOGGER.fine(
            () ->
                "TensorGeneratorFactory: dispatching `."
                    + value
                    + "(...)` call at "
                    + describe(node)
                    + " v"
                    + vn
                    + " via property-name registry.");
        return constructor.apply(source);
      }
    }
    return null;
  }

  /** The type of {@code tqdm.tqdm}, as {@code tqdm.xml} summarizes it. */
  private static final TypeReference TQDM =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Ltqdm/functions/tqdm"));

  /**
   * The iterable a progress bar wraps, when a value is a {@code tqdm(iterable, ...)} call: the bar
   * yields the elements of the iterable, so iterating it is iterating the iterable.
   *
   * @param node The node holding the value.
   * @param vn The value.
   * @param builder The propagation call graph builder.
   * @return The wrapped iterable's value number, or {@code vn} when the value is not such a call.
   */
  private static int progressBarIterable(CGNode node, int vn, PropagationCallGraphBuilder builder) {
    if (!(node.getDU().getDef(vn) instanceof PythonInvokeInstruction call)) return vn;
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    if (targets.isEmpty()) return vn;
    for (CGNode target : targets)
      if (!target.getMethod().getReference().getDeclaringClass().equals(TQDM)) return vn;
    int iterable =
        call.getNumberOfPositionalParameters() > 1 ? call.getUse(1) : call.getUse("iterable");
    return iterable > 0 ? iterable : vn;
  }

  /**
   * The iterable a {@code reversed(iterable)} call reverses, when a value is such a call
   * (wala/ML#1099): iterating the result is iterating the iterable, in the other order. Only the
   * iteration reads through the call; the {@code reversed} object itself is no tensor.
   *
   * @param node The node holding the value.
   * @param vn The value.
   * @param builder The propagation call graph builder.
   * @return The reversed iterable's value number, or {@code vn} when the value is not such a call.
   */
  private static int reversedIterable(CGNode node, int vn, PropagationCallGraphBuilder builder) {
    if (!(node.getDU().getDef(vn) instanceof PythonInvokeInstruction call)) return vn;
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    if (targets.isEmpty()) return vn;
    for (CGNode target : targets)
      if (!target
          .getMethod()
          .getReference()
          .getDeclaringClass()
          .equals(PythonTypes.REVERSED_BUILTIN)) return vn;
    return call.getNumberOfPositionalParameters() > 1 ? call.getUse(1) : vn;
  }

  /**
   * The calls that made the values an attribute read may yield: the read's attribute is found among
   * the writes that the instances its object may be can see, and each written value is traced back
   * to the calls that made it. A write of {@code None} makes nothing to read through, so it
   * contributes none.
   *
   * <p>The writes are the property writes on the instances and the field writes on them or on their
   * class, such as a class body's assignment.
   *
   * @param node The node holding the read.
   * @param def The value's definition.
   * @param builder The propagation call graph builder.
   * @return The variables of the making calls, distinct and at least one, or {@code null} when
   *     {@code def} is not an attribute read with a constant name, its writes are not determinable,
   *     or a written value other than {@code None} traces back to no call.
   */
  private static List<PointsToSetVariable> attributeCreators(
      CGNode node, SSAInstruction def, PropagationCallGraphBuilder builder) {
    int object;
    String name;
    if (def instanceof PythonPropertyRead read) {
      SymbolTable symbolTable = node.getIR().getSymbolTable();
      if (!symbolTable.isStringConstant(read.getMemberRef())) return null;
      object = read.getObjectRef();
      name = symbolTable.getStringValue(read.getMemberRef());
    } else if (def instanceof SSAGetInstruction get && !get.isStatic()) {
      object = get.getRef();
      name = get.getDeclaredField().getName().toString();
    } else return null;
    HeapModel heapModel = builder.getPointerAnalysis().getHeapModel();
    Set<InstanceKey> receivers = HashSetFactory.make();
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(heapModel.getPointerKeyForLocal(node, object)))) receivers.add(ik);
    if (receivers.isEmpty()) return null;
    List<Pair<CGNode, Integer>> writers =
        TensorGenerator.attributeWriters(builder, receivers, name);
    if (writers == null) return null;
    writers = new ArrayList<>(writers);
    writers.addAll(TensorGenerator.fieldWriters(builder, receivers, name));
    Set<PointsToSetVariable> creators = new LinkedHashSet<>();
    for (Pair<CGNode, Integer> writer : writers) {
      if (writer.fst.getIR().getSymbolTable().isNullConstant(writer.snd)) continue;
      // A write that stores the attribute's own value back, through a call returning its
      // argument unchanged, as `self.loader = strategy.experimental_distribute_dataset(
      // self.loader)` does, stores no value the other writes do not.
      if (rewritesAttribute(writer.fst, writer.snd, name, receivers, builder)) continue;
      PointsToSetVariable value =
          getPointsToSetVariable(heapModel.getPointerKeyForLocal(writer.fst, writer.snd), builder);
      if (value == null) return null;
      for (PointsToSetVariable creator : findCreators(value, builder)) {
        SSAInstruction creatorDef =
            creator.getPointerKey() instanceof LocalPointerKey lpk
                ? lpk.getNode().getDU().getDef(lpk.getValueNumber())
                : null;
        if (!(creatorDef instanceof SSAAbstractInvokeInstruction)) return null;
        creators.add(creator);
      }
    }
    return creators.isEmpty() ? null : new ArrayList<>(creators);
  }

  /**
   * Whether a value is the result of a call that returns one of its arguments unchanged, where that
   * argument is a read of the given attribute on the same instances: the call stores back what the
   * attribute held. A read of the attribute on another object brings that object's values, which
   * this attribute's writes need not hold.
   *
   * @param node The node holding the value.
   * @param vn The value.
   * @param name The attribute.
   * @param receivers The instances whose attribute is written.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff every callee returns a parameter, and the argument bound to it is a
   *     read of {@code name} on an object that may be only one of {@code receivers}.
   */
  private static boolean rewritesAttribute(
      CGNode node,
      int vn,
      String name,
      Set<InstanceKey> receivers,
      PropagationCallGraphBuilder builder) {
    if (!(node.getDU().getDef(vn) instanceof SSAAbstractInvokeInstruction call)) return false;
    Set<CGNode> callees = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    if (callees.isEmpty()) return false;
    for (CGNode callee : callees) {
      IR ir = callee.getIR();
      if (ir == null) return false;
      Integer returned = null;
      for (SSAInstruction inst : ir.getInstructions()) {
        if (!(inst instanceof SSAReturnInstruction ret) || ret.getNumberOfUses() == 0) continue;
        int value = ret.getResult();
        if (value < 1 || value > ir.getNumberOfParameters()) return false;
        if (returned != null && returned != value) return false;
        returned = value;
      }
      if (returned == null || returned - 1 >= call.getNumberOfUses()) return false;
      SSAInstruction argumentDef = node.getDU().getDef(call.getUse(returned - 1));
      String read;
      int object;
      if (argumentDef instanceof PythonPropertyRead propertyRead
          && node.getIR().getSymbolTable().isStringConstant(propertyRead.getMemberRef())) {
        read = node.getIR().getSymbolTable().getStringValue(propertyRead.getMemberRef());
        object = propertyRead.getObjectRef();
      } else if (argumentDef instanceof SSAGetInstruction get && !get.isStatic()) {
        read = get.getDeclaredField().getName().toString();
        object = get.getRef();
      } else return false;
      if (!name.equals(read)) return false;
      OrdinalSet<InstanceKey> objects =
          excludeClientOnlyKeys(
              builder
                  .getPointerAnalysis()
                  .getPointsToSet(
                      builder
                          .getPointerAnalysis()
                          .getHeapModel()
                          .getPointerKeyForLocal(node, object)));
      if (objects == null || objects.isEmpty()) return false;
      for (InstanceKey ik : objects) if (!receivers.contains(ik)) return false;
    }
    return true;
  }

  /**
   * Recursive-call helper for {@link #getGenerator(PointsToSetVariable,
   * PropagationCallGraphBuilder)} that swallows {@link IllegalArgumentException} and returns {@code
   * null} instead. Used at the inner walk sites that recurse into containers, return values, and
   * the objects of property reads: one unresolved branch should not abort dispatch for the whole
   * source. See wala/ML#363.
   */
  private static TensorGenerator tryGetGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, DispatchPath visited) {
    try {
      return getGenerator(source, builder, visited);
    } catch (IllegalArgumentException e) {
      LOGGER.log(
          Level.FINE, e, () -> "tryGetGenerator: swallowed IAE for source=" + describe(source));
      // An element of a list or tuple that holds it with no position, as a comprehension's list
      // holds what its body produces, `a, b = [tf.concat(...) for o in outputs]`, is read by the
      // allocations it points to (wala/ML#1478).
      return heldElementGenerator(source, builder);
    }
  }

  /**
   * Returns {@code true} iff {@code source}'s defining instruction is an {@link
   * SSABinaryOpInstruction} and none of its operands have any tensor evidence.
   *
   * <p>Used by {@link #getGeneratorBody} to gate the {@code ElementWiseOperation} dispatch for
   * binop-defined sources: the TF semantics of element-wise add/sub/mul/div only apply when at
   * least one operand is itself a tensor. Without this gate, expressions like {@code n - 1} on
   * Python ints (or comparisons / arithmetic at any non-tensor binop site that happens to also land
   * in {@link #getDataflowSources}'s {@code SSABinaryOpInstruction} branch) get spuriously
   * classified as scalar tensors via the operand-PTS Integer-constant → INT32-dtype path in {@link
   * TensorGenerator#getDTypesOfValue}; under recursion, the spurious type back-propagates to the
   * parameter via the PA assignment graph at the recursive-call edge.
   *
   * <p>Tensor evidence is checked along three axes (per operand):
   *
   * <ol>
   *   <li><b>Implicit PK.</b> Summary-method returns whose PTS hasn't been materialised manifest as
   *       implicit pointer keys. Treat as tensor-relevant — gating on these would over-reject
   *       legitimate tensor binops chained through summary-returning ops.
   *   <li><b>Structural ({@link #tryGetGenerator}).</b> If the operand's own dispatch resolves to a
   *       generator (its def is a TF call, an EachElementGet over a tensor iterable, etc.), the
   *       binop is tensor-relevant.
   *   <li><b>PTS content.</b> If the operand's PTS contains any non-{@link ConstantKey} instance
   *       key (i.e. anything beyond Python {@code int}/{@code float}/{@code bool}/{@code str}
   *       literals), treat as tensor-relevant. This catches parameters whose PTS contains a tensor
   *       allocation flowed in from the caller (e.g. {@code replica_fn(tf.constant(3.0))} makes
   *       {@code input}'s PTS the {@code constant_op}'s {@link AllocationSiteInNode}); also keeps
   *       list/tuple-wrapped tensor flows working without re-implementing the catalog walk here.
   * </ol>
   *
   * <p>Returns {@code false} (i.e. <i>does</i> dispatch to {@code ElementWiseOperation}) for
   * non-binop sources: those reach this gate via the {@code tf.add}/{@code tf.subtract}/etc. TF API
   * path (whose calls have ADD/SUB/MUL/DIV declaring classes), and that path is the pre-existing
   * positive-identification entry that should not be restricted by this fix.
   *
   * @param source The candidate {@link ElementWiseOperation} source.
   * @param builder The propagation call graph builder, used to materialise operand {@link
   *     PointsToSetVariable}s and recurse into their generator dispatch.
   * @param visited The dispatch path threaded through {@link #getGenerator}; passed unchanged to
   *     {@link #tryGetGenerator} so operand-side recursion participates in the same cycle guard as
   *     the parent dispatch.
   * @return {@code true} iff {@code source} is binop-defined and no operand has tensor evidence.
   * @apiNote Package-visible so {@link TensorGenerator}'s sequence-concatenation stage can require
   *     the same absence of tensor evidence before reading a {@code +} as Python's list or tuple
   *     concatenation (wala/ML#907): one definition of "no tensor operand" serves both the dispatch
   *     gate and the fallback it leaves behind.
   */
  static boolean isBinopWithoutTensorOperand(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, DispatchPath visited) {
    if (!(source.getPointerKey() instanceof LocalPointerKey)) return false;
    LocalPointerKey lpk = (LocalPointerKey) source.getPointerKey();
    CGNode node = lpk.getNode();
    SSAInstruction def = node.getDU().getDef(lpk.getValueNumber());
    if (!(def instanceof SSABinaryOpInstruction)) return false;
    for (int i = 0; i < def.getNumberOfUses(); i++) {
      int operandVn = def.getUse(i);
      if (operandHasTensorEvidence(operandVn, node, builder, visited, false)) return false;
    }
    return true;
  }

  /**
   * Whether a comparison operator's result is a Python {@code bool} rather than a tensor
   * (wala/ML#1074).
   *
   * <p>It is when an operand is {@code None}: TensorFlow answers {@code t == None} with {@code
   * False}, not a tensor, and the front end lowers {@code t is None} and {@code t is not None} as
   * {@code ==} and {@code !=}. Otherwise it is when no operand has tensor evidence, as {@link
   * #isBinopWithoutTensorOperand} decides for the arithmetic operators, with three differences,
   * each for a comparison that is common and gives a Python {@code bool}:
   *
   * <ul>
   *   <li>An allocation in an operand's points-to set counts only when it lies in a tensor-library
   *       namespace, so comparing two objects of the program's own classes is not typed.
   *   <li>A {@code tf.DType} or {@code tf.TensorShape} allocation does not count, so {@code x.dtype
   *       == tf.float32} is not typed.
   *   <li>An operand read from a tensor's non-tensor attribute ({@link #readsNonTensorAttribute})
   *       does not count, so {@code a.shape == (3, 4)} is not typed.
   * </ul>
   *
   * @param source The comparison's result.
   * @param builder The propagation call graph builder.
   * @param visited The dispatch path threaded through {@link #getGenerator}.
   * @return {@code true} iff {@code source} is defined by a binary operation whose result is not a
   *     tensor by the above.
   */
  private static boolean isComparisonWithoutTensorOperand(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, DispatchPath visited) {
    if (!(source.getPointerKey() instanceof LocalPointerKey)) return false;
    LocalPointerKey lpk = (LocalPointerKey) source.getPointerKey();
    CGNode node = lpk.getNode();
    SSAInstruction def = node.getDU().getDef(lpk.getValueNumber());
    if (!(def instanceof SSABinaryOpInstruction)) return false;
    SymbolTable symbolTable = node.getIR().getSymbolTable();
    for (int i = 0; i < def.getNumberOfUses(); i++)
      if (symbolTable.isNullConstant(def.getUse(i))) return true;
    for (int i = 0; i < def.getNumberOfUses(); i++) {
      int operandVn = def.getUse(i);
      if (readsNonTensorAttribute(builder, node, operandVn, NON_TENSOR_ATTRIBUTE_READ_HOPS))
        continue;
      if (operandHasTensorEvidence(operandVn, node, builder, visited, true)) return false;
    }
    return true;
  }

  /** How many callers deep {@link #neverRuns} looks for a call that may run. */
  private static final int NEVER_RUNS_CALLER_DEPTH = 3;

  /**
   * Whether a call-graph node never runs: every call of it is in a block the branch fold rules out
   * ({@link TensorGenerator#computeBlockFeasibility}), or in a caller that never runs, within
   * {@code depth} callers (wala/ML#1417). An edge that no invoke instruction of the caller makes,
   * such as the call a subscript makes of {@code __getitem__}, or that no call site of the caller
   * makes, may run, as may a node with no caller, and a node past the depth.
   *
   * @param builder The builder.
   * @param node The node.
   * @param depth How many callers deep to look.
   * @return {@code true} iff the node never runs by the above.
   */
  private static boolean neverRuns(PropagationCallGraphBuilder builder, CGNode node, int depth) {
    CallGraph cg = builder.getCallGraph();
    if (depth == 0 || cg.getPredNodeCount(node) == 0) return false;
    for (Iterator<CGNode> callers = cg.getPredNodes(node); callers.hasNext(); ) {
      CGNode caller = callers.next();
      IR ir = caller.getIR();
      if (ir == null) return false;
      Boolean callerNeverRuns = null;
      Iterator<CallSiteReference> sites = cg.getPossibleSites(caller, node);
      // An edge with no site of the caller may run, as the engine's dead-node pass reads it.
      if (!sites.hasNext()) return false;
      while (sites.hasNext()) {
        SSAAbstractInvokeInstruction[] calls = ir.getCalls(sites.next());
        if (calls.length == 0) return false;
        for (SSAAbstractInvokeInstruction call : calls) {
          if (Boolean.FALSE.equals(
              TensorGenerator.computeBlockFeasibility(
                  builder, caller, ir.getBasicBlockForInstruction(call)))) continue;
          if (callerNeverRuns == null) callerNeverRuns = neverRuns(builder, caller, depth - 1);
          if (!callerNeverRuns) return false;
        }
      }
    }
    return true;
  }

  /** How many property reads {@link #readsNonTensorAttribute} follows toward the receiver. */
  private static final int NON_TENSOR_ATTRIBUTE_READ_HOPS = 4;

  /**
   * A tensor's attributes whose values, and everything reachable from them, are never tensors: a
   * {@code TensorShape}, a {@code DType}, a string or an integer. A subset of {@link
   * #NON_TENSOR_ATTRIBUTES}, which also holds {@code op}, {@code graph} and {@code consumers}:
   * those are not tensors themselves, but a read further down can be one ({@code t.op.outputs[0]},
   * or a program's own {@code self.graph.adj}), so {@link #readsNonTensorAttribute} must not stop
   * on them.
   */
  private static final Set<String> NON_TENSOR_VALUE_ATTRIBUTES =
      Set.of("shape", "dtype", "ndim", "name", "device", "value_index");

  /**
   * Whether a value is read, directly or through further reads on the result, from one of a
   * tensor's attributes whose values are never tensors ({@link #NON_TENSOR_VALUE_ATTRIBUTES}):
   * {@code a.shape}, {@code a.dtype}, or {@code a.shape[0]}.
   *
   * <p>Such a value is no evidence of a tensor operand for a comparison, whatever its receiver is
   * (wala/ML#1074). The structural check in {@link #operandHasTensorEvidence} does not see this: it
   * resolves a generator for {@code a.shape} when {@code a} is an element of a {@code tf.unstack},
   * and so typed an assertion's {@code a.shape == (3, 4)} as a {@code bool} tensor.
   *
   * @param builder The propagation call graph builder.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @param hops How many reads to follow toward the receiver.
   * @return {@code true} iff a read within {@code hops} names such an attribute.
   */
  private static boolean readsNonTensorAttribute(
      PropagationCallGraphBuilder builder, CGNode node, int vn, int hops) {
    if (hops == 0) return false;
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof PythonInvokeInstruction call && call.getNumberOfUses() > 0) {
      // A method call's result is read off its receiver, as in `a.shape.as_list()`, and the
      // `slice` builtin's off the sequence it slices, as in `a.shape.as_list()[1:]`; the call's
      // other arguments are not followed, so `tf.zeros(a.shape)` is no such read (wala/ML#1084).
      SSAInstruction callee = node.getDU().getDef(call.getUse(0));
      // The receiver, not the method's own name: `tf.shape(x)` calls a function named `shape` off
      // the module, which is no read of a tensor's `shape`.
      if (callee instanceof PythonPropertyRead method)
        return readsNonTensorAttribute(builder, node, method.getObjectRef(), hops - 1);
      if (callee instanceof AstLexicalRead lexical
          && lexical.getAccessCount() == 1
          && "slice".equals(lexical.getAccess(0).getName().fst)
          && call.getNumberOfUses() > 1)
        return readsNonTensorAttribute(builder, node, call.getUse(1), hops - 1);
      return false;
    }
    if (!(def instanceof PythonPropertyRead read)) return false;
    String name = TensorGenerator.resolvePropertyName(builder, node, read);
    if (name != null && NON_TENSOR_VALUE_ATTRIBUTES.contains(name)) return true;
    return readsNonTensorAttribute(builder, node, read.getObjectRef(), hops - 1);
  }

  /**
   * Type-name roots of the modeled tensor-library namespaces, derived from the summary files
   * (`tensorflow.xml` declares the `tensorflow` and `keras` packages, `numpy.xml` and `scipy.xml`
   * their own): a value allocated under one of these is a library object, and a call on such a
   * value may produce a tensor even when the callee itself is unmodeled (wala/ML#911).
   */
  private static final String[] TENSOR_LIBRARY_TYPE_ROOTS = {
    "Ltensorflow", "Lkeras", "Lnumpy", "Lscipy"
  };

  /**
   * Whether a type is in a modeled tensor-library namespace ({@link #TENSOR_LIBRARY_TYPE_ROOTS}).
   *
   * @param type The type.
   * @return {@code true} iff the type's name is a root or lies under one.
   */
  private static boolean isInTensorLibrary(TypeReference type) {
    String name = type.getName().toString();
    for (String root : TENSOR_LIBRARY_TYPE_ROOTS)
      if (name.equals(root) || name.startsWith(root + "/")) return true;
    return false;
  }

  /**
   * Whether a value is the result of a call whose callee is an attribute read on a receiver that
   * the points-to analysis places in a tensor-library namespace (wala/ML#911): {@code
   * tf.some_unmodeled_op(...)}, where the receiver is the {@code tensorflow} module allocation, or
   * {@code tensor.some_unmodeled_method(...)}, where it is a tensor allocation. Such a result may
   * be a tensor although nothing in its own points-to set says so, because the callee is unmodeled
   * and the result has no allocation site.
   *
   * <p>This is a question about PROVENANCE ("might this be a tensor, given where it came from"),
   * deliberately distinct from {@link #operandHasTensorEvidence}'s question about EVIDENCE ("does
   * anything say this is a tensor"), and it must stay out of that gate. Folding provenance into the
   * evidence gate would dispatch an {@code ElementWiseOperation} on {@code [1] +
   * tf.unmodeled(...)}, whose dtype path reads the literal's {@code int} as the result's dtype (the
   * INT32 hazard the gate's own Javadoc records), replacing a confidently-wrong rank with a
   * confidently-wrong dtype. The only consumer, {@link TensorGenerator}'s sequence-concatenation
   * stage, uses it to DECLINE, which falls back to the prior bottom and asserts nothing; {@code
   * testExpandDimsOfListPlusLostTensor} pins both the unknown shape and the unknown dtype of that
   * outcome, so a merge of the two predicates would fail it.
   *
   * <p>The callee's attribute chain is walked to its root, because the summaries allocate a
   * submodule such as {@code tf.image} as a plain object rather than under the library's namespace:
   * {@code tf.image.rgb_to_grayscale} reads an attribute of an attribute of the {@code tensorflow}
   * module, and only the module carries the namespace. A lexical read at any hop, such as the name
   * a from-import binds ({@code from tensorflow import clip_by_norm}: the module body bound it to
   * an attribute read on the imported module), follows to its definers' written values through
   * {@link TensorGenerator#lexicalDefiners} (the wala/ML#796 walk). The walk is bounded.
   *
   * <p>The predicate is a negative filter over an open universe and never reaches zero: an
   * unmodeled library outside the modeled namespaces, a chain broken at an unmodeled hop ({@code x
   * = tf.unmodeled_a(); x.unmodeled_b()} has an empty points-to set for {@code x} and no attribute
   * chain past it), or a binding deeper than the walk's bound escapes it. It narrows the case
   * rather than closing it.
   *
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @param builder The propagation call graph builder, for the receiver's points-to set.
   * @return {@code true} iff the value is such a call result.
   */
  static boolean isTensorLibraryCallResult(
      CGNode node, int vn, PropagationCallGraphBuilder builder) {
    if (!(node.getDU().getDef(vn) instanceof SSAAbstractInvokeInstruction invoke)) return false;
    return chainRootsAtTensorLibrary(node, invoke.getUse(0), builder, CHAIN_WALK_BOUND);
  }

  /** Hops of attribute reads and lexical bindings {@link #chainRootsAtTensorLibrary} follows. */
  private static final int CHAIN_WALK_BOUND = 6;

  /**
   * Whether a value's attribute chain roots at a tensor-library allocation (the walking half of
   * {@link #isTensorLibraryCallResult}): the value's own points-to set holds such an allocation, or
   * the value is an attribute read whose receiver's chain does, or the value is a lexical read one
   * of whose definers' written values' chain does.
   *
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @param builder The propagation call graph builder, for the points-to sets.
   * @param hops The remaining walk budget.
   * @return {@code true} iff the chain roots at a tensor-library allocation within the budget.
   */
  private static boolean chainRootsAtTensorLibrary(
      CGNode node, int vn, PropagationCallGraphBuilder builder, int hops) {
    if (hops == 0) return false;
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    for (InstanceKey ik : excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key))) {
      TypeReference type = allocatedType(ik);
      if (type == null) continue; // A constant or an abstract key names no library object.
      if (isTensorLibraryType(type)) return true;
    }
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof PythonPropertyRead read)
      return chainRootsAtTensorLibrary(node, read.getObjectRef(), builder, hops - 1);
    if (def instanceof AstLexicalRead)
      for (Pair<CGNode, Integer> definer : TensorGenerator.lexicalDefiners(builder, node, vn))
        if (chainRootsAtTensorLibrary(definer.fst, definer.snd, builder, hops - 1)) return true;
    return false;
  }

  /**
   * Whether a type lies in one of the modeled tensor-library namespaces ({@link
   * #TENSOR_LIBRARY_TYPE_ROOTS}).
   *
   * @param type The type.
   * @return {@code true} iff the type's name is a library root or lies under one.
   */
  private static boolean isTensorLibraryType(TypeReference type) {
    String typeName = type.getName().toString();
    for (String root : TENSOR_LIBRARY_TYPE_ROOTS)
      if (typeName.equals(root) || typeName.startsWith(root + "/")) return true;
    return false;
  }

  /**
   * Whether a value is the result of a tensor method the summaries attach to no tensor, such as
   * {@code t.numpy()} (wala/ML#1105) or a ragged tensor's {@code t.to_tensor()} (wala/ML#1001): a
   * call whose function value is an attribute read of that name, with no points-to members of its
   * own since tensor allocations carry no method summaries, off a value that may be a tensor
   * allocation ({@link #TENSOR_VALUE_TYPES}).
   *
   * @param source The value.
   * @param builder The propagation call graph builder, for the points-to sets.
   * @param method The method's name.
   * @return Whether the value is the result of the tensor's method of that name.
   */
  private static boolean isTensorMethodCall(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, String method) {
    if (!(source.getPointerKey() instanceof LocalPointerKey local)) return false;
    CGNode node = local.getNode();
    if (node.getIR() == null
        || !(node.getDU().getDef(local.getValueNumber()) instanceof PythonInvokeInstruction call)
        || call.getNumberOfUses() < 1) return false;
    if (!(node.getDU().getDef(call.getUse(0)) instanceof PythonPropertyRead read)) return false;
    SymbolTable symtab = node.getIR().getSymbolTable();
    int member = read.getMemberRef();
    if (!symtab.isConstant(member) || !method.equals(symtab.getConstantValue(member))) return false;
    HeapModel heap = builder.getPointerAnalysis().getHeapModel();
    if (!excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(heap.getPointerKeyForLocal(node, call.getUse(0))))
        .isEmpty()) return false;
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(heap.getPointerKeyForLocal(node, read.getObjectRef())))) {
      TypeReference type = allocatedType(ik);
      if (type != null && TENSOR_VALUE_TYPES.contains(type)) return true;
    }
    return false;
  }

  /**
   * Whether a value holds only the flat values the summaries giving a ragged tensor store in its
   * {@code values} attribute (wala/ML#1368).
   *
   * @param source The value.
   * @param builder The propagation call graph builder, for the points-to set.
   * @return {@code true} iff the value holds at least one such allocation and nothing else.
   */
  private static boolean holdsRaggedValuesOnly(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    if (source.getPointerKey() == null) return false;
    boolean any = false;
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            builder.getPointerAnalysis().getPointsToSet(source.getPointerKey()))) {
      AllocationSiteInNode asin = findAllocationSiteInNode(ik);
      if (asin == null
          || !asin.getNode().getMethod().getDeclaringClass().getReference().equals(RAGGED_VALUES))
        return false;
      any = true;
    }
    return any;
  }

  /** The name of a tensor's method converting it to a NumPy array (wala/ML#1105). */
  private static final String TENSOR_NUMPY_METHOD = "numpy";

  /** The name of a ragged tensor's method converting it to a dense tensor (wala/ML#1001). */
  private static final String RAGGED_TO_TENSOR_METHOD = "to_tensor";

  /**
   * The type an instance key allocates, for the two key kinds that name one.
   *
   * @param ik The instance key.
   * @return The allocated type, or {@code null} for a constant or an abstract key.
   */
  private static TypeReference allocatedType(InstanceKey ik) {
    if (ik instanceof ConcreteTypeKey) return ((ConcreteTypeKey) ik).type().getReference();
    if (ik instanceof AllocationSiteInNode)
      return ((AllocationSiteInNode) ik).concreteType().getReference();
    return null;
  }

  /**
   * Returns {@code true} iff the operand at {@code operandVn} in {@code node} shows any sign of
   * being a tensor. Used by {@link #isBinopWithoutTensorOperand} to gate the binop → EWO dispatch.
   * See that method's Javadoc for the three-axis tensor-evidence definition.
   *
   * @param operandVn The operand SSA value number.
   * @param node The {@link CGNode} containing the binop.
   * @param builder The propagation call graph builder.
   * @param visited The dispatch path threaded through {@link #getGenerator}.
   * @param libraryAllocationsOnly Whether an allocation in the operand's points-to set counts only
   *     when it lies in a tensor-library namespace, rather than whenever it is not a constant.
   * @return {@code true} if the operand has tensor evidence; {@code false} otherwise.
   */
  private static boolean operandHasTensorEvidence(
      int operandVn,
      CGNode node,
      PropagationCallGraphBuilder builder,
      DispatchPath visited,
      boolean libraryAllocationsOnly) {
    // Python literal constant in the IR symbol table (e.g. `1` in `n - 1`,
    // `2.0` in `input * 2.0`) — not a tensor on its own. The companion operand
    // is what carries any tensor evidence. Check this BEFORE PTS-based
    // tensor-evidence inference: literals can have implicit/empty PTS
    // (depending on the substrate) that would otherwise be misread as
    // "summary-method return — conservatively a tensor."
    if (node.getIR().getSymbolTable().isConstant(operandVn)) return false;
    PointerKey pk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, operandVn);
    // Implicit pointer keys flag values whose PTS hasn't been materialised by
    // the propagation system — most commonly summary-method returns. Treat
    // those as potential tensors so legitimate chained tensor binops (e.g.
    // `tf.constant(...) - some_summary_op_result`) aren't over-rejected.
    // A bare Python `list`/`tuple` operand is not a tensor: a `*` binop over it is list repetition
    // (`[0] * 3`) and a `+` is concatenation, neither of which is a tensor op. A list literal's
    // local
    // pointer key is often implicit (its PTS isn't materialised), which the check below would
    // otherwise read as a summary-return tensor, so detect the container structurally from its
    // allocating `new`. Only the companion operand (a tensor or `np.ndarray`) carries tensor
    // evidence. wala/ML#653.
    SSAInstruction operandDef = node.getDU().getDef(operandVn);
    if (operandDef instanceof SSANewInstruction) {
      TypeReference allocated = ((SSANewInstruction) operandDef).getConcreteType();
      if (allocated.equals(PythonTypes.list) || allocated.equals(PythonTypes.tuple)) return false;
      // For a comparison, any literal that is no tensor value, such as the `{}` of `d == {}`, is no
      // evidence, although its key is implicit (wala/ML#1084).
      if (libraryAllocationsOnly && !TENSOR_VALUE_TYPES.contains(allocated)) return false;
    }
    // Implicit pointer keys flag values whose PTS hasn't been materialised by
    // the propagation system — most commonly summary-method returns. Treat
    // those as potential tensors so legitimate chained tensor binops (e.g.
    // `tf.constant(...) - some_summary_op_result`) aren't over-rejected.
    if (builder.getPropagationSystem().isImplicit(pk)) return true;
    PointsToSetVariable operandSrc = getPointsToSetVariable(pk, builder);
    if (operandSrc != null && tryGetGenerator(operandSrc, builder, visited) != null) return true;
    for (InstanceKey ik : excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk))) {
      if (ik instanceof ConstantKey) continue;
      // A Python `list`/`tuple` allocation in the operand's PTS is not tensor evidence: a `+` binop
      // over it is list/tuple concatenation and a `*` is repetition, neither a tensor op. The
      // structural check above only catches an operand whose own def is the allocating `new`; a
      // loop-carried container (a phi over the accumulator and the previous concatenation result)
      // reaches its allocation only through its PTS, so without this a `result_array += [...]`
      // accumulator is misread as a tensor, and the concatenation's result feeds back through the
      // loop into a self-reinforcing tensor type. Mirrors the structural exclusion so both the
      // direct and PTS-reached container operands gate identically. wala/ML#750.
      if (ik instanceof AllocationSiteInNode) {
        TypeReference allocated = ((AllocationSiteInNode) ik).getSite().getDeclaredType();
        if (allocated.equals(PythonTypes.list) || allocated.equals(PythonTypes.tuple)) continue;
        // A SciPy sparse matrix (`sp.diags(...)`, wala/ML#766) is a deliberately untyped SciPy
        // internal: a binop over it is sparse-matrix algebra, not a tensor op. Only its dense
        // `dot` product boundary is typed (`SparseMatrixDot`).
        if (allocated.equals(ScipyTypes.SPARSE_MATRIX_TYPE)) continue;
        // An allocation in a node that never runs, as a call in a store the branch fold rules out
        // makes, reaches the operand only through an edge the tensor analysis cuts, so the operand
        // it reaches reads as no tensor there (wala/ML#1417).
        if (neverRuns(builder, ((AllocationSiteInNode) ik).getNode(), NEVER_RUNS_CALLER_DEPTH))
          continue;
      }
      if (libraryAllocationsOnly) {
        // Only a tensor value counts. A library object that is not one, such as the class object
        // `tf.Tensor` in `type(x) == tf.Tensor`, a dtype in `x.dtype == tf.float32` or a static
        // shape, gives a Python `bool` (wala/ML#1074, wala/ML#1084).
        TypeReference allocated = allocatedType(ik);
        if (allocated == null || !TENSOR_VALUE_TYPES.contains(allocated)) continue;
      }
      return true;
    }
    return false;
  }

  /**
   * Returns a {@link TensorGenerator} instance for the given source and call graph builder.
   *
   * <p>This method identifies the specific TensorFlow function or operation that produced the value
   * represented by the source. It handles two main cases:
   *
   * <ul>
   *   <li><b>Function Calls (Invoke Instructions):</b> It inspects the call instruction to
   *       determine the invoked function (e.g., {@code tf.add}, {@code tf.constant}) and returns a
   *       corresponding generator. It also handles recursive resolution for return values of calls.
   *   <li><b>Iteration (EachElementGet Instructions):</b> If the source represents an element
   *       obtained from iterating over a collection (e.g., a loop variable), it traces back to the
   *       iterable object (e.g., a {@code tf.data.Dataset}) and delegates to its generator to
   *       determine the element type.
   * </ul>
   *
   * @param source the points-to set variable representing the source of the tensor
   * @param builder the propagation call graph builder used for the analysis
   * @return the corresponding {@link TensorGenerator} for the TensorFlow function
   * @throws IllegalArgumentException if the function call is unknown or not supported
   */
  static TensorGenerator getGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    return getGenerator(source, builder, new DispatchPath(UNMEMOIZED_WALKS.get() == 0));
  }

  /**
   * As {@link #getGenerator(PointsToSetVariable, PropagationCallGraphBuilder)}, but computing every
   * dispatch along the walk afresh, neither reading nor writing the per-builder memo.
   *
   * @param source the points-to set variable representing the source of the tensor
   * @param builder the propagation call graph builder used for the analysis
   * @return the corresponding {@link TensorGenerator} for the TensorFlow function
   * @throws IllegalArgumentException if the function call is unknown or not supported
   * @apiNote For comparing the memoized dispatch with the one it memoizes.
   */
  static TensorGenerator getUnmemoizedGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    UNMEMOIZED_WALKS.set(UNMEMOIZED_WALKS.get() + 1);
    try {
      return getGenerator(source, builder, new DispatchPath(false));
    } finally {
      UNMEMOIZED_WALKS.set(UNMEMOIZED_WALKS.get() - 1);
    }
  }

  /**
   * How many {@link #getUnmemoizedGenerator} walks are running on each thread. A dispatch can start
   * a walk of its own through {@link #getGenerator(PointsToSetVariable,
   * PropagationCallGraphBuilder)}, which inside one of these is unmemoized too.
   */
  private static final ThreadLocal<Integer> UNMEMOIZED_WALKS = ThreadLocal.withInitial(() -> 0);

  /**
   * A memoized dispatch: the generator, or the {@link IllegalArgumentException} the dispatch threw.
   *
   * @param generator The generator, never handed out itself, or {@code null} when there is none.
   * @param failure What the dispatch threw, or {@code null} when it returned.
   */
  private record Dispatch(TensorGenerator generator, IllegalArgumentException failure) {

    /**
     * Replays this dispatch.
     *
     * @return A copy of the generator, since callers bind arguments onto the one they are given.
     * @throws IllegalArgumentException The dispatch's failure, if it threw.
     */
    TensorGenerator replay() {
      if (this.failure != null) throw this.failure;
      return this.generator == null ? null : this.generator.copy();
    }
  }

  /**
   * The dispatches per builder that depended on their source alone (see {@link DispatchPath}),
   * keyed by the source {@link #findCreator} resolves. Each value holds the builder's points-to set
   * variables, which keep the weak key reachable, so {@link TensorGenerator#clearCaches} removes
   * the entry. Entries are written only while an analysis resolves for the builder (its {@link
   * WorklistTypeResolver} is active), so a query made after the analysis leaves none behind
   * (wala/ML#1170).
   */
  private static final Map<PropagationCallGraphBuilder, Map<PointsToSetVariable, Dispatch>>
      DISPATCHES = new WeakHashMap<>();

  /**
   * The memoized dispatches of a builder.
   *
   * @param builder The builder.
   * @return Its dispatches.
   */
  private static Map<PointsToSetVariable, Dispatch> dispatches(
      PropagationCallGraphBuilder builder) {
    synchronized (DISPATCHES) {
      return DISPATCHES.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    }
  }

  /**
   * Whether a builder has memoized dispatches, for tests of their release (wala/ML#1170).
   *
   * @param builder The builder.
   * @return {@code true} iff the builder has an entry.
   */
  static boolean hasDispatches(PropagationCallGraphBuilder builder) {
    synchronized (DISPATCHES) {
      return DISPATCHES.containsKey(builder);
    }
  }

  /**
   * Drops a builder's memoized dispatches, leaf readings and leaf scans.
   *
   * @param builder The builder.
   */
  static void clearDispatches(PropagationCallGraphBuilder builder) {
    synchronized (DISPATCHES) {
      DISPATCHES.remove(builder);
    }
    synchronized (LEAF_READINGS) {
      LEAF_READINGS.remove(builder);
    }
    synchronized (LEAF_SCANS) {
      LEAF_SCANS.remove(builder);
    }
  }

  /**
   * The generator a subscript of a container reads through: the container's, past each delegating
   * generator and each dataset transformation that passes its receiver's element through.
   *
   * @param container The container's generator, possibly {@code null}.
   * @param builder The builder.
   * @return The generator read through, {@code null} for a {@code null} container.
   */
  private static TensorGenerator effectiveContainer(
      TensorGenerator container, PropagationCallGraphBuilder builder) {
    TensorGenerator ret = container;
    boolean changed = true;
    while (changed) {
      changed = false;
      if (ret instanceof DelegatingTensorGenerator dtg) {
        TensorGenerator next = dtg.getUnderlying();
        if (next != null && next != ret) {
          ret = next;
          changed = true;
        }
      }
      // Only a pass-through (shuffle/map/repeat/prefetch/filter) is unwrapped, not every
      // DatasetGenerator: other subclasses have their own shape logic (e.g., DatasetBatchGenerator
      // prepends a batch dim) that would be skipped.
      if (!changed && ret instanceof DatasetGenerator dg && dg.passesReceiverThrough()) {
        TensorGenerator receiver = dg.getReceiverGenerator(builder);
        if (receiver != null && receiver != ret) {
          ret = receiver;
          changed = true;
        }
      }
    }
    return ret;
  }

  /**
   * Cycle-guarded internal version of {@link #getGenerator(PointsToSetVariable,
   * PropagationCallGraphBuilder)}. Threads a set of already-visited sources through the recursive
   * walk so that self-referential functions (e.g. a recursive Python function whose return value
   * flows back into itself) don't drive {@code getGenerator} into unbounded recursion via the
   * return-value follow-through in this method's {@code SSAAbstractInvokeInstruction} handling
   * branch and the assignment-graph predecessor walk (the {@code ReturnValueKey} fallback). When a
   * {@link PointsToSetVariable} is re-encountered along the current call chain, this method returns
   * {@code null} so the outer dispatch loop can try other candidate callees / predecessors. See
   * wala/ML#435.
   *
   * @implNote {@code visited} is the DFS path: a source is entered on entry and left in a {@code
   *     finally} block before returning. This means only true cycles on the current call path
   *     short-circuit; sibling sub-dispatches in the same top-level call can re-visit a source
   *     freely without losing precision. A dispatch during which no source being resolved was
   *     reached is memoized per builder and replayed for every later visit of its source, from any
   *     path; see {@link DispatchPath}.
   */
  private static TensorGenerator getGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, DispatchPath visited) {
    MirroredLeaves mirrored = mirroredLeaves(source, builder);
    if (mirrored == null) return getOrdinaryGenerator(source, builder, visited);
    // An operation's result that passes a mirrored leaf through, `tf.identity(v)`, is typed by the
    // operation, which reads its operand as a value; a generator carrying a comprehension's binding
    // then reads the bound key's leaf alone (wala/ML#1071). The leaves type it only when the
    // operation has no generator, as an iterator's `next` has none for a mirrored element.
    if (mirrored.only() && isCallResult(source)) {
      TensorGenerator operation = getOrdinaryGenerator(source, builder, visited);
      if (operation != null) return operation;
    }
    if (mirrored.only()) return mirrored.join(source);
    // The other keys' generator joins the leaves' parts, so neither side is dropped.
    TensorGenerator others = getOrdinaryGenerator(source, builder, visited);
    List<TensorGenerator> parts = new ArrayList<>(mirrored.parts());
    if (others != null) parts.add(others);
    return parts.size() == 1 ? parts.get(0) : new CreatorJoin(source, parts);
  }

  /**
   * Whether a value may be a leaf of a dataset's mirrored element (wala/ML#1190), a tensor.
   *
   * @param builder The propagation call graph builder.
   * @param value The value, possibly {@code null}.
   * @return {@code true} iff its points-to set holds a mirrored leaf.
   */
  private static boolean holdsMirroredLeaf(
      PropagationCallGraphBuilder builder, PointsToSetVariable value) {
    if (value == null || value.getPointerKey() == null) return false;
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(value.getPointerKey()))
      if (ik instanceof ElementMirrorKey mirror && mirror.isLeaf()) return true;
    return false;
  }

  /**
   * Whether a value is the result of a call in its node.
   *
   * @param source The value.
   * @return {@code true} iff the value's definition is an invoke.
   */
  private static boolean isCallResult(PointsToSetVariable source) {
    return source.getPointerKey() instanceof LocalPointerKey local
        && local.getNode().getDU() != null
        && local.getNode().getDU().getDef(local.getValueNumber())
            instanceof SSAAbstractInvokeInstruction;
  }

  /**
   * The dispatch of {@link #getGenerator(PointsToSetVariable, PropagationCallGraphBuilder,
   * DispatchPath)} for the keys of a value that are not mirrored leaves (wala/ML#1190).
   *
   * @param source the points-to set variable representing the source of the tensor
   * @param builder the propagation call graph builder used for the analysis
   * @param visited the dispatch path so far
   * @return the generator, or {@code null} when there is none
   */
  private static TensorGenerator getOrdinaryGenerator(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, DispatchPath visited) {
    // A constant-key read of a dict built by a comprehension over `items()` re-derives the value
    // written under the key (wala/ML#1071), before the creator walk: the read's creators are the
    // values written under every key, so following them joins the keys the read selects among.
    // The property-read arm below recognizes it too, where the walk stays at the read.
    // An index field of the list a function returns for a list or tuple of result types holds the
    // tensor the builder put at that position (wala/ML#1436).
    FunctionResultKey slot =
        source == null ? null : TensorGenerator.functionResultSlot(builder, source.getPointerKey());
    if (slot != null) return new FunctionResultSlot(slot);
    // An index field of the list a summary returns holding only the piece the summary writes there
    // is what the summary's manual generator describes (wala/ML#1437).
    if (source != null
        && TensorGenerator.isListPieceField(builder, source.getPointerKey())
        && ((InstanceFieldKey) source.getPointerKey()).getInstanceKey()
            instanceof AllocationSiteInNode list)
      return TensorGenerator.createManualGenerator(list.getNode(), builder);
    if (source != null && source.getPointerKey() instanceof LocalPointerKey local) {
      CGNode node = local.getNode();
      if (node.getDU() != null
          && node.getDU().getDef(local.getValueNumber()) instanceof PythonPropertyRead read) {
        DictComprehensionComponent.Read comprehensionRead =
            DictComprehensionComponent.recognizeRead(node, read, builder);
        if (comprehensionRead != null)
          return new DictComprehensionComponent(source, comprehensionRead);
        // A constant-index read of a list a comprehension builds re-derives the element at the
        // index (wala/ML#1486), falling back to every element, which the read otherwise reads.
        ListComprehensionElement.Read elementRead =
            ListComprehensionElement.recognizeRead(node, read, builder);
        if (elementRead != null)
          return new ListComprehensionElement(
              source, elementRead, heldElementGenerator(source, builder));
      }
    }
    // The data a Keras step is handed is the pack its summary makes or the element of the dataset
    // the pack holds, joined (wala/ML#1213), so its creator is no one allocation; read it as the
    // pack, whose dataset slot reads that element, before the creator walk picks one of the two.
    TensorGenerator stepData = stepDataGenerator(source, builder);
    if (stepData != null) return stepData;
    source = findCreator(source, builder);
    // `findCreator` can return null (an unresolvable points-to variable, e.g. a null source or a
    // null assignment-graph predecessor it skipped, wala/ML#613). There is no generator for a null
    // source, so return null here rather than dereferencing it in `getGeneratorBody`. wala/ML#614.
    if (source == null) return null;
    // Memoize only while an analysis is resolving for the builder. A query made after it, such as a
    // client's generator read, would refill the memo the analysis cleared, and the entries' values
    // keep the weak key reachable (wala/ML#1170).
    Map<PointsToSetVariable, Dispatch> dispatches =
        visited.memoizes() && WorklistTypeResolver.active(builder) != null
            ? dispatches(builder)
            : null;
    if (visited.cuts(source)) {
      final PointsToSetVariable cycleSource = source;
      LOGGER.log(
          Level.FINE,
          () ->
              "getGenerator: cycle detected at source="
                  + cycleSource
                  + "; returning null so dispatch can try other branches.");
      return null;
    }
    if (dispatches != null) {
      Dispatch memoized = dispatches.get(source);
      if (memoized != null) return memoized.replay();
    }
    long mark = visited.enter(source);
    TensorGenerator generator = null;
    IllegalArgumentException failure = null;
    boolean ownSourceOnly;
    try {
      generator = getGeneratorBody(source, builder, visited);
    } catch (IllegalArgumentException e) {
      failure = e;
    } finally {
      ownSourceOnly = visited.leave(source, mark);
    }
    if (dispatches != null && ownSourceOnly)
      dispatches.putIfAbsent(
          source, new Dispatch(generator == null ? null : generator.copy(), failure));
    if (failure != null) throw failure;
    return generator;
  }

  /**
   * Body of the cycle-guarded {@link #getGenerator(PointsToSetVariable,
   * PropagationCallGraphBuilder, DispatchPath)}, extracted so the cycle guard can wrap the entire
   * dispatch in a single {@code try}/{@code finally} (add on entry, remove on exit).
   */
  private static TensorGenerator getGeneratorBody(
      PointsToSetVariable source, PropagationCallGraphBuilder builder, DispatchPath visited) {
    PointerKey k = source.getPointerKey();
    // The data a Keras `fit`, `evaluate` or `predict` summary packs for the model's step, or an
    // `unpack_x_y_sample_weight` result, reaches a step as a parameter or an unpack result and is
    // read by constant index there; its provider is the allocation's own, whatever defined the
    // source (wala/ML#997). The manual registry in `createManualGenerator` is the other half
    // of the tandem registration. Only a source that IS the data (a parameter, or the allocation
    // itself) resolves here: a component read of it has the data in its points-to set too, since
    // the pointer analysis stores the packed value in the slot, and must dispatch below as the
    // read it is. And only when EVERY member is such an allocation: a step reached both through
    // `fit` and by a direct call with the user's own tuple has both in its parameter's set, and
    // typing it from the pack alone would drop the direct call's components; that set falls
    // through, and the step's reads type through the heap edges from both.
    if (k instanceof LocalPointerKey lpk) {
      SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
      if (def == null || def instanceof SSANewInstruction) {
        AllocationSiteInNode data = null;
        boolean allData = true;
        for (InstanceKey ik :
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(k))) {
          // The element a summary iterates the pack's dataset for is the same data, which the pack
          // reads through its dataset slot (wala/ML#1213).
          if (ik instanceof ElementMirrorKey mirror && !mirror.isLeaf()) continue;
          AllocationSiteInNode asin = getAllocationSiteInNode(ik);
          if (asin != null && FitDataGenerator.describes(asin.concreteType().getReference())) {
            if (data == null) data = asin;
          } else allData = false;
        }
        if (data != null && allData) return new FitDataGenerator(data.getNode(), data);
      }
    }
    // A summary's component read of that data is the component the step selected, read as a user's
    // `x, y = data` is (wala/ML#997).
    PackComponentRead packRead = packComponentRead(source, builder);
    if (packRead != null)
      return new DatasetTupleElementGenerator(
          packRead.object(),
          new FitDataGenerator(packRead.data().getNode(), packRead.data()),
          packRead.index());
    // A summary's field read of the element a dataset iterator allocates, or of its components,
    // as the inputs a Keras step unpacks from the element of the dataset `fit` iterates
    // (wala/ML#997), is typed as a loop variable bound to those allocations is.
    TensorGenerator elementRead = datasetElementFieldRead(source, builder);
    if (elementRead != null) return elementRead;
    // A program's read of a position of such an element or component, as a model's `a, b =
    // inputs` of the inputs a Keras step unpacks (wala/ML#997), reads the position below it.
    TensorGenerator memberRead = datasetElementMemberRead(source, builder);
    if (memberRead != null) return memberRead;
    // The dataset `Dataset.apply` hands the function it applies is the receiver's.
    if (isAppliedDatasetRead(source)) {
      TensorGenerator applied = appliedDatasetGenerator(source, builder);
      if (applied != null) return applied;
    }
    if (k instanceof LocalPointerKey) {
      LocalPointerKey lpk = (LocalPointerKey) k;
      CGNode node = lpk.getNode();
      int vn = lpk.getValueNumber();
      SSAInstruction def = node.getDU().getDef(vn);
      if (def instanceof SSAAbstractInvokeInstruction) {
        SSAAbstractInvokeInstruction call = (SSAAbstractInvokeInstruction) def;

        // Duck-typing fallback: dispatch by the property-read member name.
        TensorGenerator byPropertyName = dispatchByPropertyName(source, call, node, vn, builder);
        if (byPropertyName != null) return byPropertyName;

        for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, call.getCallSite())) {
          // If we're calling the `enumerate` builtin, we want to return the generator for the
          // underlying iterable (the second element of each tuple returned by the enumerator).
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(PythonTypes.ENUMERATE_BUILTIN)) {
            // A progress bar wrapping the iterable, `enumerate(tqdm(loader))`, yields the
            // iterable's elements, so the iterable is read through it.
            int iterableVn = progressBarIterable(node, call.getUse(1), builder);
            PointerKey iterableKey =
                builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, iterableVn);
            PointsToSetVariable iterableSrc = getPointsToSetVariable(iterableKey, builder);
            if (iterableSrc == null) return null;
            // An iterable read off an object's attribute, as `enumerate(self.loader)` reads a
            // dataset a trainer holds, is defined by the read, not by the call that made it, and
            // the assignment graph does not cross the field. Follow the attribute's writes to the
            // calls that made the values they store: the iterable is any of them, so its element
            // is the join of theirs.
            List<PointsToSetVariable> written =
                attributeCreators(node, node.getDU().getDef(iterableVn), builder);
            TensorGenerator underlying = null;
            if (written != null && written.size() == 1)
              underlying = tryGetGenerator(written.get(0), builder, visited);
            else if (written != null) {
              List<TensorGenerator> parts = new ArrayList<>();
              for (PointsToSetVariable creator : written) {
                TensorGenerator part = tryGetGenerator(creator, builder, visited);
                if (part == null) {
                  parts = null;
                  break;
                }
                parts.add(part);
              }
              if (parts != null) underlying = new DatasetCreatorJoin(iterableSrc, parts);
            }
            if (underlying == null) underlying = tryGetGenerator(iterableSrc, builder, visited);
            return new EnumerateGenerator(source, underlying);
          }

          // If we're calling `iter`, the result is an iterator over the collection.
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(PythonTypes.ITER_BUILTIN)) {
            // An iterator over `reversed(y)` yields the elements of `y` (wala/ML#1099).
            int iterableVn = reversedIterable(node, call.getUse(1), builder);
            PointerKey iterableKey =
                builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, iterableVn);
            PointsToSetVariable iterableSrc = getPointsToSetVariable(iterableKey, builder);
            return (iterableSrc != null)
                ? new IteratorGenerator(source, tryGetGenerator(iterableSrc, builder, visited))
                : null;
          }

          // If we're calling `numpy.ndarray.astype`, the result is a new tensor with the same
          // shape as the receiver but a different dtype. See wala/ML#356.
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(ASTYPE.getDeclaringClass())) {
            LOGGER.fine(
                () ->
                    "TensorGeneratorFactory: dispatching astype call at "
                        + describe(node)
                        + " v"
                        + vn
                        + " to AstypeOperation.");
            return new AstypeOperation(source);
          }

          // If we're calling `numpy.ndarray.reshape`, the result has the shape specified by the
          // shape argument (resolving `-1` via the receiver's size) and preserves the receiver's
          // dtype. Class-type dispatch rather than property-name dispatch keeps this disjoint
          // from {@code tf.reshape}.
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(RESHAPE_METHOD.getDeclaringClass())) {
            LOGGER.fine(
                () ->
                    "TensorGeneratorFactory: dispatching ndarray.reshape call at "
                        + describe(node)
                        + " v"
                        + vn
                        + " to NdarrayReshape.");
            return new NdarrayReshape(source);
          }

          // If we're calling `scipy.sparse`'s matrix `dot`, the result is a dense product whose
          // dtype follows the dense operand; the sparse receiver is never typed, so the shape is
          // unknown. See wala/ML#766.
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(ScipyTypes.SPARSE_MATRIX_DOT.getDeclaringClass())) {
            LOGGER.fine(
                () ->
                    TensorGeneratorFactory.class.getSimpleName()
                        + ": dispatching sparse-matrix dot call at "
                        + describe(node)
                        + " v"
                        + vn
                        + " to "
                        + SparseMatrixDot.class.getSimpleName()
                        + ".");
            return new SparseMatrixDot(source);
          }

          // If we're calling `scipy.sparse`'s matrix `todense`, the result is a rank-2 dense
          // matrix with unresolved extents. See wala/ML#768.
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(ScipyTypes.SPARSE_MATRIX_TODENSE.getDeclaringClass())) {
            LOGGER.fine(
                () ->
                    TensorGeneratorFactory.class.getSimpleName()
                        + ": dispatching sparse-matrix todense call at "
                        + describe(node)
                        + " v"
                        + vn
                        + " to "
                        + SparseDensify.class.getSimpleName()
                        + ".");
            return new SparseDensify(source);
          }

          // If we're calling `next`, the result is an element of the collection.
          if (callee
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(PythonTypes.NEXT_BUILTIN)) {
            // The element a dataset iterator's `__next__` allocates (wala/ML#1010): a result
            // holding that allocation is typed by the allocation's own generator, which reads the
            // dataset's element structure off the allocation, not by the iterated value.
            int iterableVn = call.getUse(1);
            TensorGenerator fromElement =
                datasetIteratorElement(
                    source, iterArgument(builder, node, iterableVn), builder, visited);
            if (fromElement != null) return fromElement;
            // A mirrored element is typed through the fields that hold it, not by a generator, so
            // the result has none (wala/ML#1190); reading the iterated dataset as a tensor and
            // peeling a dimension would type the batch's rows instead.
            boolean mirroredOnly = false;
            for (InstanceKey ik :
                builder.getPointerAnalysis().getPointsToSet(source.getPointerKey())) {
              if (ik instanceof ElementMirrorKey) mirroredOnly = true;
              else if (!isSuppressedElement(ik, builder)) {
                mirroredOnly = false;
                break;
              }
            }
            if (mirroredOnly) return null;
            PointerKey iterableKey =
                builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, iterableVn);
            PointsToSetVariable iterableSrc = getPointsToSetVariable(iterableKey, builder);
            if (iterableSrc == null) return null;
            TensorGenerator containerGenerator = tryGetGenerator(iterableSrc, builder, visited);

            while (containerGenerator instanceof DelegatingTensorGenerator) {
              containerGenerator = ((DelegatingTensorGenerator) containerGenerator).getUnderlying();
            }

            // When the iterable comes from a property read on a user-defined class (e.g.,
            // c.some_iter), the generator chain resolves to null. Chase the PA to find the
            // underlying iterator allocation, then resolve through iter()'s argument to the
            // dataset.
            if (containerGenerator == null) {
              OrdinalSet<InstanceKey> iterPTS =
                  excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(iterableKey));
              LOGGER.fine(
                  () -> "next() field-indirection fallback: iterPTS size=" + iterPTS.size());
              for (InstanceKey iterIK : iterPTS) {
                AllocationSiteInNode asin;
                try {
                  asin = getAllocationSiteInNode(iterIK);
                } catch (IllegalArgumentException e) {
                  continue;
                }
                if (asin != null) {
                  CGNode creatorNode = asin.getNode();
                  if (creatorNode
                      .getMethod()
                      .getReference()
                      .getDeclaringClass()
                      .equals(PythonTypes.ITER_BUILTIN)) {
                    PointerKey iterArgKey =
                        builder
                            .getPointerAnalysis()
                            .getHeapModel()
                            .getPointerKeyForLocal(creatorNode, 2);
                    PointsToSetVariable iterArgSrc = getPointsToSetVariable(iterArgKey, builder);
                    if (iterArgSrc != null) {
                      containerGenerator = tryGetGenerator(iterArgSrc, builder, visited);
                      if (containerGenerator != null) break;
                    }
                  }
                }
              }
            }

            // A loop lowers to `next(iter(x))` (wala/ML#1010), so the element kinds the element
            // read distinguished arrive here, decided by the iterated value's own generator: a
            // `tf.split` or `tf.unstack` result's generator, and a model's weights', describe one
            // element; a dataset's element is read within the element, so a subscript of it does
            // not read across the dataset; over a Python container with no generator of its own
            // the element is a stored value, which the pointer analysis carries to the result, and
            // peeling an axis would be a tensor's iteration, not a list's.
            PointsToSetVariable iterated = iterArgument(builder, node, iterableVn);
            TensorGenerator iteratedGenerator =
                iterated == null ? null : tryGetGenerator(iterated, builder, visited);
            if (iteratedGenerator instanceof Split
                || iteratedGenerator instanceof Unstack
                || iteratedGenerator instanceof ModelWeightsGenerator) return iteratedGenerator;
            if (iteratedGenerator == null
                && iteratesPythonContainersOnly(builder, node, iterableVn)) return null;
            // A `next` that yields a container the iterator stores yields that container, as a
            // Keras preprocessing iterator stores its `(images, labels)` batch in its content
            // field. The container is the element the iterator's summary allocated, typed by that
            // summary's own generator where it is a dataset's; an element of the iterated value's
            // generator would peel the batch axis off it.
            if (holdsContainersOnly(builder, source)) {
              TensorGenerator stored = storedElement(builder, source);
              if (stored != null) return stored;
            }
            // A dataset whose element is modeled yields its element's own objects, which the
            // dataflow types; an element of its generator would peel an axis off them
            // (wala/ML#164).
            if (iteratedGenerator instanceof DatasetGenerator
                && iteratesMirroredDatasetsOnly(builder, iterated)) return null;
            // Otherwise an element of the iterated value, over its own generator where it has
            // one, as the element read built it.
            if (iteratedGenerator != null)
              return new TensorElementGenerator(source, iteratedGenerator);
            return (containerGenerator instanceof DatasetGenerator)
                ? containerGenerator
                : new TensorElementGenerator(source, containerGenerator);
          }
          // The `slice` builtin's body returns nothing: its result is supplied at the call
          // (wala/ML#916), so its return value creates nothing, and a generator built on that
          // return has no call site of its own once the builtin's node serves several sites of one
          // caller. The call's own result dispatches to the slice generator below.
          if (callee.getMethod().getReference().getDeclaringClass().equals(SLICE_BUILTIN)) continue;
          PointerKey retKey =
              builder.getPointerAnalysis().getHeapModel().getPointerKeyForReturnValue(callee);
          PointsToSetVariable retSrc = getPointsToSetVariable(retKey, builder);
          if (retSrc != null) {
            // Recursive dispatch on the callee's return value. Swallow IAE so a single
            // unresolved callee doesn't abort dispatch for the whole source — the outer
            // loop should try the remaining candidate callees, and failing that fall through
            // to the `ReturnValueKey` / assignment-graph fallback below. See wala/ML#363.
            TensorGenerator fromRet = tryGetGenerator(retSrc, builder, visited);
            if (fromRet != null) return fromRet;
          }
        }
      } else if (def instanceof EachElementGetInstruction) {
        // We are iterating over a collection (e.g., for loop). Get the generator for the collection
        // itself.
        int iterableVn = def.getUse(0);
        PointerKey iterableKey =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, iterableVn);
        PointsToSetVariable iterableSrc = getPointsToSetVariable(iterableKey, builder);
        if (iterableSrc == null) return null;
        TensorGenerator containerGenerator = tryGetGenerator(iterableSrc, builder, visited);

        // We have a generator for the container (the object being iterated over).
        // If the container is a `Dataset` (e.g., `tf.data.Dataset`), its generator
        // (`DatasetGenerator`) is defined to return the shapes/dtypes of its *elements* (not the
        // dataset object itself). Therefore, we use it directly.
        //
        // For `Tensors` (e.g., `tf.range`, constants), the generator returns the tensor's own
        // shape. When iterating, we must peel off the first dimension to get the element shape.
        return (containerGenerator instanceof DatasetGenerator)
            ? new DatasetElementGenerator(iterableSrc, containerGenerator)
            : new TensorElementGenerator(source, containerGenerator);
      } else if (def instanceof PythonPropertyRead) {
        // Python iteration may also be translated into property reads (e.g., retrieving an element
        // from a dataset or tensor).
        PythonPropertyRead propRead = (PythonPropertyRead) def;
        int objRef = propRead.getObjectRef();

        // The retrieved value may itself be a dataset stored in a list/tuple (e.g. `[ds_a,
        // ds_b][0]`,
        // or unpacking a `(train, test)` pair the `fit`-loop iterates). The def-chain resolves the
        // container, not the dataset; recover the dataset's generator from the element at this
        // constant index, preserving its transformation chain. Done before the `objSrc` guard below
        // because a locally-built container often has an implicit (non-materialized) pointer key.
        // wala/ML#648.
        Integer listIndex = constantMemberIndex(node, propRead.getMemberRef(), builder);
        if (listIndex != null) {
          TensorGenerator elementDataset =
              containerElementDatasetGenerator(node, objRef, listIndex, builder, visited);
          if (elementDataset != null) return elementDataset;
          // A constant index into a tuple literal allocated in this node names the value written
          // at that index, and that value's own generator types the read: a shape element
          // unpacked through a tuple (`h, w = tf.shape(x)[-3], tf.shape(x)[-2]`) has an empty
          // points-to set, so the literal's field holds nothing to read through the heap, the
          // literal itself has no generator, and its points-to set is implicit, which the guard
          // below would decline (wala/ML#1027). A list literal is left to the guard, since a later
          // item assignment may rebind the index.
          if (listIndex >= 0) {
            TensorGenerator literal =
                literalElementGenerator(node, objRef, listIndex, builder, visited);
            if (literal != null) return literal;
            // The same read of a parameter the literal was passed to, as a model's `call` unpacks
            // the tuple its caller built, or of a call's result the literal was returned as, as
            // `a, b = crop(x)` unpacks the `return s[0], s[1]` of its callee (wala/ML#1261).
            SSAInstruction objDef = node.getDU().getDef(objRef);
            if (objDef == null || objDef instanceof SSAAbstractInvokeInstruction) {
              TensorGenerator passed =
                  passedLiteralElementGenerator(source, node, objRef, listIndex, builder, visited);
              if (passed != null) return passed;
            }
          }
        }

        // A constant-key read of a dict built by a comprehension over `items()` re-derives the
        // value written under the key (wala/ML#1071). Before the guard below, since a locally
        // built dict's pointer key is often implicit.
        DictComprehensionComponent.Read comprehensionRead =
            DictComprehensionComponent.recognizeRead(node, propRead, builder);
        if (comprehensionRead != null)
          return new DictComprehensionComponent(source, comprehensionRead);

        PointerKey objKey =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, objRef);
        PointsToSetVariable objSrc = getPointsToSetVariable(objKey, builder);
        if (objSrc == null) return null;
        // An integer subscript of a parameter reads an element of whatever any caller passed, so
        // the receiver is typed by the join of its creators' generators, not by the first creator
        // the walk reaches (wala/ML#1009). Other reads keep the single-creator dispatch, so the
        // ubiquitous `self.attr` read never pays the walk.
        // A Keras step's data is read as its pack, whatever its callers' creators (wala/ML#1213).
        TensorGenerator stepData = stepDataGenerator(objSrc, builder);
        TensorGenerator containerGenerator =
            stepData != null
                ? stepData
                : node.getDU().getDef(objRef) == null
                        && readsIntegerIndex(node, propRead.getMemberRef(), builder)
                    ? parameterGenerator(objSrc, builder, visited)
                    : tryGetGenerator(objSrc, builder, visited);

        // `np.where(condition)` returns a tuple of index arrays, so a subscript of it is one of
        // them, not an element of the call's result, which is no tensor (wala/ML#1550). The
        // summary's result also points to the array of the selecting form, a subscript of which
        // allocates a row, so the read is typed from the call rather than from its points-to set.
        if (containerGenerator instanceof NpWhere where && where.returnsIndices(builder))
          return new NpWhereIndices(source, true);

        TensorGenerator effectiveGenerator = effectiveContainer(containerGenerator, builder);

        Integer propertyIndex = null;
        String propertyName = null;
        int memberRef = propRead.getMemberRef();
        PointerKey memberRefKey =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, memberRef);
        for (InstanceKey ik :
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberRefKey))) {
          if (ik instanceof ConstantKey) {
            Object val = ((ConstantKey<?>) ik).getValue();
            LOGGER.fine(
                "Member ref constant key value: "
                    + val
                    + " (class: "
                    + (val != null ? val.getClass().getName() : "null")
                    + ")");
            if (val instanceof Integer) {
              propertyIndex = (Integer) val;
            } else if (val instanceof String) {
              propertyName = (String) val;
              // A name that is no int keeps the index an earlier member set.
              Integer parsed = parseIntOrNull((String) val);
              if (parsed != null) propertyIndex = parsed;
            } else if (val instanceof Long) {
              propertyIndex = ((Long) val).intValue();
            }
          }
        }

        if (effectiveGenerator instanceof Model
            && (propertyName != null
                && (propertyName.equals("trainable_weights")
                    || propertyName.equals("weights")
                    || propertyName.equals("non_trainable_weights")))) {
          return new ModelWeightsGenerator(source, (Model) effectiveGenerator);
        }

        // The `.T` attribute reverses the axes of a tensor or ndarray, the same operation as the
        // `transpose` method and function, which are already routed to `NpTranspose`. As a bare
        // property read it is not a call, so it would otherwise fall through to the element-read
        // path below and collapse the rank; route it to the transpose generator's attribute form
        // (wala/ML#880).
        if ("T".equals(propertyName) && containerGenerator != null) {
          return new NpTranspose(source, false, true);
        }

        // A ragged tensor's `values` is the object its summary stored in the attribute, typed in
        // the reading frame from the receiver's own reading; an element of the receiver would peel
        // its outer axis instead (wala/ML#1368).
        if ("values".equals(propertyName) && holdsRaggedValuesOnly(source, builder))
          return containerGenerator == null
              ? null
              : new RaggedValuesRead(source, containerGenerator);

        // The enumerated element itself, not a component already selected from it, whose read the
        // path below continues: `element[1][0]` reads the receiver's element at `[0]`, not the
        // index (wala/ML#1190).
        if (effectiveGenerator instanceof DatasetEnumerateGenerator
            && !(containerGenerator instanceof DatasetTupleElementGenerator selectedComponent
                && !selectedComponent.getPath().isEmpty())) {
          DatasetEnumerateGenerator enumGen = (DatasetEnumerateGenerator) effectiveGenerator;
          boolean isFirstElement = propertyIndex != null && propertyIndex == 0;
          boolean isSecondElement = propertyIndex != null && propertyIndex == 1;

          LOGGER.fine(
              "isFirstElement: " + isFirstElement + ", isSecondElement: " + isSecondElement);
          if (isFirstElement) {
            return enumGen.getIndexGenerator(objSrc);
          } else if (isSecondElement) {
            // A receiver that may be several datasets reads an element of each, so each element's
            // shape stays paired with its own dataset's dtype (wala/ML#1204).
            // A dataset that does not resolve contributes the element of no known dataset.
            DatasetEnumerateGenerator.Receivers receivers = enumGen.receivers(builder);
            List<TensorGenerator> elements = new ArrayList<>();
            for (TensorGenerator receiver : receivers.generators())
              elements.add(new DatasetElementGenerator(objSrc, receiver));
            if (receivers.partial()) elements.add(new DatasetElementGenerator(objSrc, null));
            if (elements.size() > 1) return new CreatorJoin(source, elements);
            return elements.isEmpty() ? new DatasetElementGenerator(objSrc, null) : elements.get(0);
          }
        }

        // A dataset element selected by a string KEY (a dict element, `source["ids"]`), or a
        // component of an element already selected (`element[0]["ids"]`): the selectors form a
        // path into the dataset's element structure (wala/ML#993). An element selected by a
        // single integer index keeps the tuple-element path below.
        List<Object> basePath =
            containerGenerator instanceof DatasetTupleElementGenerator selected
                ? selected.getPath()
                : List.of();
        // A named tuple's component read by its name, `tf.math.top_k(x, k).indices`, is the
        // component at the position the name stands for, as the destructuring read is
        // (wala/ML#480).
        if (propertyIndex == null
            && propertyName != null
            && effectiveGenerator instanceof TupleElementProvider named) {
          Integer position = named.fieldIndex(propertyName);
          if (position != null) propertyIndex = position;
        }
        Object selector = propertyIndex != null ? (Object) propertyIndex : (Object) propertyName;
        if (effectiveGenerator instanceof TupleElementProvider tep
            && selector != null
            && (!basePath.isEmpty() || propertyIndex == null)) {
          List<Object> path = new ArrayList<>(basePath);
          path.add(selector);
          // Gated on the path reaching a component of the element's structure: a string that
          // names no key, such as an attribute read on the dataset itself, is not a selector.
          if (tep.resolvesPath(builder, path)) {
            LOGGER.fine(() -> "Found a dataset element component at path " + path + ".");
            return new DatasetTupleElementGenerator(objSrc, tep, path);
          }
          // A component already selected that is a mirrored leaf, a tensor, is subscripted as a
          // tensor: an index reads a row of it, not the element's own position (wala/ML#164). So is
          // a component the provider resolves, as `tf.keras.backend.ctc_decode`'s log
          // probabilities are at `[1]` and its first sequence at `[0, 0]` (wala/ML#1468).
          if (!basePath.isEmpty()
              && propertyIndex != null
              && (holdsMirroredLeaf(builder, objSrc) || tep.resolvesPath(builder, basePath))
              && !tep.isStructureAt(builder, basePath))
            return new TensorElementGenerator(source, containerGenerator);
        }

        // A component already selected from an enumerated dataset's element, at a path the
        // element's structure does not continue, is read as what it holds rather than at the
        // element's own index: in `element[1][0]` over an enumerated dataset of tensors, `[0]`
        // subscripts the tensor at `[1]`, not the index (wala/ML#1190).
        if (effectiveGenerator instanceof TupleElementProvider tep
            && propertyIndex != null
            && (basePath.isEmpty() || !(effectiveGenerator instanceof DatasetEnumerateGenerator))) {
          if (tep.yieldsTuple(builder)) {
            LOGGER.fine(
                "Found "
                    + TupleElementProvider.class.getName()
                    + " during property read with index "
                    + propertyIndex
                    + "!");
            return new DatasetTupleElementGenerator(objSrc, tep, propertyIndex);
          }
        }

        // `tf.split` returns a list of same-shaped pieces, and its generator is defined to
        // describe one piece, so a subscript of the result is the piece itself; the generic
        // `TensorElementGenerator` fallthrough would peel a real dimension (wala/ML#717).
        // `tf.unstack` is modeled the same way: one fresh tensor stands for every piece.
        if (effectiveGenerator instanceof Split || effectiveGenerator instanceof Unstack)
          return effectiveGenerator;

        if (containerGenerator instanceof TensorElementGenerator
            && ((TensorElementGenerator) containerGenerator).getContainerGenerator()
                instanceof EnumerateGenerator) {
          EnumerateGenerator enumGen =
              (EnumerateGenerator)
                  ((TensorElementGenerator) containerGenerator).getContainerGenerator();
          memberRef = propRead.getMemberRef();
          memberRefKey =
              builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, memberRef);
          boolean isFirstElement = false;
          for (InstanceKey ik :
              excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberRefKey))) {
            if (ik instanceof ConstantKey) {
              // A `ConstantKey` can carry Python `None` as a null value (see the sibling loop
              // above); guard it rather than dereferencing.
              Object val = ((ConstantKey<?>) ik).getValue();
              if (val != null && val.equals(0)) {
                isFirstElement = true;
                break;
              }
            }
          }
          if (isFirstElement) {
            throw new IllegalArgumentException("First element of enumerate tuple is not a tensor.");
          }
          return enumGen
              .getUnderlying(); // Return the underlying dataset generator for the second element.
        }

        // Ndarray subscript with ellipsis/newaxis only (`x[..., None]`, `x[None, ...]`,
        // `x[None]`, etc.) — dim-adding patterns that preserve the receiver's tensor-ness.
        // Dispatches ahead of the generic `TensorElementGenerator` fallthrough, which would
        // incorrectly peel the receiver's first dimension for these patterns. See wala/ML#356.
        if (NdarraySubscriptOperation.isApplicable(source, builder)) {
          return new NdarraySubscriptOperation(source);
        }

        // The retrieved value may itself be a dataset stored in a list/tuple (e.g.
        // `[ds_a, ds_b][0]`, or unpacking a `(train, test)` pair the `fit`-loop iterates). The
        // def-chain resolves the container, not the dataset; recover the dataset's generator from
        // the element at this index, preserving its transformation chain. wala/ML#648.
        // Similar to `EachElementGet`, we check if the container generator represents elements
        // (`Dataset`) or the tensor itself (peeling needed).
        // Only treat a subscript/slice as a tensor-element extraction when the container is a
        // recognized tensor/dataset producer. A `null` container generator means the base is not a
        // tensor (e.g. a subscript-slice `x[1::2]` of an opaque `argparse` attribute), so the
        // result is not a tensor either; dispatching `TensorElementGenerator` here would over-type
        // it. wala/ML#656.
        // A string-keyed subscript on a dataset element (e.g. `batch["t"]` over a
        // dict-structured dataset) navigates the element's record structure rather than
        // extracting a positional slice of a tensor, so no dimension is peeled (wala/ML#673). The
        // path gate above types a key the element's structure resolves, so a key reaching here
        // is one it does not: the component is unknown, not the union of the element's
        // components. An element read off the iterator protocol's allocation (wala/ML#1010) is
        // the same element.
        if (propertyName != null
            && propertyIndex == null
            && !isNonTensorAttribute(propertyName)
            && (containerGenerator instanceof DatasetElementGenerator
                || containerGenerator instanceof DatasetIteratorElementGenerator)) {
          return new UnresolvedComponent(source);
        }

        // A non-constant subscript member with its own tensor-producing generator is a FANCY
        // index (integer-array or boolean-mask indexing), not an element read: `a[idx]` with
        // `idx` an ndarray replaces the receiver's leading axis with the index's shape rather
        // than peeling it (wala/ML#866). The scalar spelling `a[0]` keeps element semantics via
        // the constant `propertyIndex` above: the two spellings produce the same output on a
        // rank-2 receiver and only the peel is wrong for the array one, so the discrimination
        // must live here. A member with no tensor evidence also keeps element semantics: a
        // loop-counter subscript's index is int-valued and often carries no points-to evidence
        // at all (a binop-defined counter mints no instance keys, wala/ML#805), and peeling is
        // correct for it; this positive-evidence gate is therefore a deliberate residual, not an
        // oversight — an index that IS an array but resolves no generator stays wrongly peeled.
        if (propertyIndex == null
            && propertyName == null
            && containerGenerator != null
            && !(containerGenerator instanceof DatasetGenerator)) {
          PointsToSetVariable memberSrc = getPointsToSetVariable(memberRefKey, builder);

          // `a[idx,]` indexes as `a[idx]` does: a one-element tuple index selects as its element.
          // Read as an element read instead, the array index would peel the receiver's leading
          // axis (wala/ML#1008).
          int tupleElement = singleTupleElement(node, memberRef);
          if (tupleElement > 0) {
            PointsToSetVariable elementSrc =
                getPointsToSetVariable(
                    builder
                        .getPointerAnalysis()
                        .getHeapModel()
                        .getPointerKeyForLocal(node, tupleElement),
                    builder);
            if (elementSrc != null) memberSrc = elementSrc;
          }

          if (memberSrc != null) {
            TensorGenerator indexGenerator = tryGetGenerator(memberSrc, builder, visited);

            if (indexGenerator != null) {
              LOGGER.fine(
                  () ->
                      "Dispatching fancy-index generator for source: "
                          + describe(source)
                          + " with index generator: "
                          + indexGenerator
                          + " (wala/ML#866).");
              return new FancyIndexGenerator(source, containerGenerator, indexGenerator);
            }
          }
        }

        // A receiver typed by several creators reads an element of each, so the element's shape
        // stays paired with its own creator's dtype; an element of the join would pair every
        // creator's shape with every creator's dtype.
        if (containerGenerator instanceof CreatorJoin join
            && join.getSource() == objSrc
            && (propertyName == null || !isNonTensorAttribute(propertyName))) {
          List<TensorGenerator> elements = new ArrayList<>();
          for (TensorGenerator part : join.getParts()) {
            // A part that is a dataset's element is read at an index as its component there, as
            // it is when it types the receiver alone; read as a tensor, a subscript of it peels
            // the whole element (wala/ML#1467).
            if (propertyIndex != null
                && effectiveContainer(part, builder) instanceof TupleElementProvider tep
                && tep.yieldsTuple(builder))
              elements.add(new DatasetTupleElementGenerator(objSrc, tep, propertyIndex));
            else
              elements.add(
                  part instanceof DatasetGenerator
                      ? new DatasetElementGenerator(objSrc, part)
                      : new TensorElementGenerator(source, part, true));
          }
          return new CreatorJoin(source, elements);
        }

        if (containerGenerator != null
            && (propertyName == null || !isNonTensorAttribute(propertyName))) {
          return (containerGenerator instanceof DatasetGenerator)
              ? new DatasetElementGenerator(objSrc, containerGenerator)
              : new TensorElementGenerator(source, containerGenerator);
        }
      }
    }

    if (isTensorMethodCall(source, builder, TENSOR_NUMPY_METHOD))
      return new TensorNumpyMethod(source);
    if (isTensorMethodCall(source, builder, RAGGED_TO_TENSOR_METHOD))
      return new RaggedToTensor(source);

    // Python's unary `-` and `~` on a tensor are `tf.negative` and `tf.bitwise.invert`: the result
    // has the operand's shape and dtype. On an operand with no tensor evidence, such as a Python
    // number, the result is no tensor.
    if (k instanceof LocalPointerKey unaryKey) {
      CGNode unaryNode = unaryKey.getNode();
      SSAInstruction unaryDef = unaryNode.getDU().getDef(unaryKey.getValueNumber());
      if (UnaryOperation.isTensorUnaryOperator(unaryDef)) {
        if (!operandHasTensorEvidence(unaryDef.getUse(0), unaryNode, builder, visited, true))
          throw new IllegalArgumentException(
              "Unary operator with no tensor operand: " + describe(source) + ".");
        return new UnaryOperation(source);
      }
    }

    TypeReference calledFunction = getFunction(source, builder);
    LOGGER.fine("Getting tensor generator for call to: " + calledFunction + ".");

    // sanitize the type name by removing the artificial suffix that is added for synthetic
    // classes to facilitate trampoline generation.
    calledFunction = TensorFlowTypes.layerCallAsDunderCall(sanitize(calledFunction));

    LOGGER.fine("Getting tensor generator for sanitized call to: " + calledFunction + ".");

    TensorGenerator shared =
        dispatchShared(new GeneratorAnchor.SourceAnchor(source, calledFunction, builder, visited));
    if (shared != null) return shared;

    if (isType(calledFunction, ONES.getDeclaringClass())) return new Ones(source);
    else if (isType(calledFunction, RANGE.getDeclaringClass())) return new Range(source);
    else if (isType(calledFunction, UNIFORM.getDeclaringClass())
        || isType(calledFunction, UNIFORM_OP)) return new Uniform(source);
    else if (isType(calledFunction, RANDOM_NORMAL_INIT_CALL.getDeclaringClass()))
      return new RandomNormalCall(source);
    else if (isType(calledFunction, NORMAL.getDeclaringClass())
        || isType(calledFunction, NORMAL_OP)) return new Normal(source);
    else if (isType(calledFunction, TRUNCATED_NORMAL.getDeclaringClass())
        || isType(calledFunction, TRUNCATED_NORMAL_OP)) return new TruncatedNormal(source);
    else if (isType(calledFunction, ZEROS.getDeclaringClass())) return new Zeros(source);
    else if (isType(calledFunction, ARRAY_OPS_RESHAPE)
        || calledFunction.getName().equals(TF_RESHAPE)) return new Reshape(source);
    else if (isType(calledFunction, TensorFlowTypes.PAD.getDeclaringClass()))
      return new Pad(source);
    else if (isType(calledFunction, TensorFlowTypes.ENSURE_SHAPE.getDeclaringClass()))
      return new EnsureShape(source);
    else if (isType(calledFunction, FILL.getDeclaringClass())) return new Fill(source);
    else if (isType(calledFunction, SCATTER_ND.getDeclaringClass())) return new ScatterNd(source);
    else if (isType(calledFunction, CONVERT_TO_TENSOR.getDeclaringClass()))
      return new ConvertToTensor(source);
    else if (isType(calledFunction, ONE_HOT.getDeclaringClass())) return new OneHot(source);
    else if (isType(calledFunction, EYE.getDeclaringClass())) return new Eye(source);
    else if (isType(calledFunction, GAMMA.getDeclaringClass()) || isType(calledFunction, GAMMA_OP))
      return new Gamma(source);
    else if (isType(calledFunction, INPUT.getDeclaringClass())) return new Input(source);
    else if (isType(calledFunction, POISSON.getDeclaringClass())
        || isType(calledFunction, POISSON_OP)) return new Poisson(source);
    else if (isType(calledFunction, VARIABLE.getDeclaringClass())) return new Variable(source);
    else if (isType(calledFunction, VAR_LEN_FEATURE.getDeclaringClass()))
      return new VarLenFeature(source);
    else if (isType(calledFunction, FIXED_LEN_FEATURE.getDeclaringClass()))
      return new FixedLenFeature(source);
    else if (isType(calledFunction, MODEL.getDeclaringClass())) return new Model(source);
    else if (isType(calledFunction, TENSOR.getDeclaringClass())
        || isType(calledFunction, NDARRAY.getDeclaringClass())) return new TensorCall(source);
    else if (isType(calledFunction, NumpyTypes.ARRAY.getDeclaringClass())
        || isType(calledFunction, NumpyTypes.COPY.getDeclaringClass())) return new NpArray(source);
    else if (isType(calledFunction, NumpyTypes.ONES.getDeclaringClass())) return new NpOnes(source);
    else if (isType(calledFunction, NumpyTypes.CONCATENATE.getDeclaringClass()))
      return new NpConcatenate(source);
    else if (isType(calledFunction, NumpyTypes.VSTACK.getDeclaringClass()))
      return new NpVstack(source);
    else if (isType(calledFunction, NumpyTypes.HSTACK.getDeclaringClass()))
      return new NpHstack(source);
    else if (isType(calledFunction, NumpyTypes.ZEROS.getDeclaringClass()))
      return new NpZeros(source);
    else if (isType(calledFunction, NumpyTypes.FULL.getDeclaringClass())) return new NpFull(source);
    else if (isType(calledFunction, NumpyTypes.FULL_LIKE.getDeclaringClass()))
      return new NpFullLike(source);
    // `np.ndarray(shape, dtype, ...)` is an uninitialized allocation with the `zeros` typing
    // contract (shape from arg 0, dtype from the `dtype` argument), so it reuses `NpZeros`
    // (wala/ML#775).
    else if (isType(calledFunction, NumpyTypes.NDARRAY_CONSTRUCTOR.getDeclaringClass()))
      return new NpZeros(source);
    else if (isType(calledFunction, NumpyTypes.EYE.getDeclaringClass())) return new NpEye(source);
    else if (isType(calledFunction, NumpyTypes.UNIQUE_VALUES.getDeclaringClass()))
      return new NpUniqueValues(source);
    else if (isType(calledFunction, NumpyTypes.UNIQUE_INDICES.getDeclaringClass()))
      return new NpUniqueIndices(source);
    else if (isType(calledFunction, NumpyTypes.WHERE.getDeclaringClass()))
      return new NpWhere(source);
    else if (isType(calledFunction, NumpyTypes.WHERE_INDICES.getDeclaringClass()))
      return new NpWhereIndices(source);
    else if (isType(calledFunction, NumpyTypes.RESHAPE.getDeclaringClass()))
      return new NpReshape(source);
    else if (isType(calledFunction, DATASET_FROM_TENSOR_SLICES_TYPE))
      return new DatasetFromTensorSlicesGenerator(source);
    else if (isType(calledFunction, DATASET_FROM_TENSORS_TYPE))
      return new DatasetFromTensorsGenerator(source);
    else if (isType(calledFunction, DATASET_BATCH_TYPE)) return new DatasetBatchGenerator(source);
    else if (isType(calledFunction, DATASET_MAP_TYPE)) return new DatasetMapGenerator(source);
    else if (isType(calledFunction, DATASET_SCAN_TYPE)) return new DatasetScanGenerator(source);
    else if (isType(calledFunction, DATASET_PADDED_BATCH_TYPE))
      // `padded_batch` prepends a batch dimension like `batch`; the padded generator additionally
      // reads the declared `padded_shapes` element structure (wala/ML#673). The padded inner
      // dimensions remain an upper-bound approximation. wala/ML#623.
      return new DatasetPaddedBatchGenerator(source);
    else if (isType(calledFunction, DATASET_RANGE_TYPE)) return new DatasetRangeGenerator(source);
    else if (isType(calledFunction, TEXT_LINE_DATASET_TYPE))
      return new TextLineDatasetGenerator(source);
    else if (isType(calledFunction, TFRECORD_DATASET_TYPE))
      return new TFRecordDatasetGenerator(source);
    else if (isType(calledFunction, TFDS_DATASET_TYPE)) return new TfdsDatasetGenerator(source);
    else if (isType(calledFunction, DATASET_LIST_FILES_TYPE)
        || isType(calledFunction, LIST_FILES_DATASET_TYPE))
      return new ListFilesDatasetGenerator(source);
    else if (isType(calledFunction, UNPACK_X_Y_SAMPLE_WEIGHT.getDeclaringClass())) {
      // The unpack result's components are typed by the pack's own generator (wala/ML#997);
      // the source-based half of the tandem registration, the manual half being
      // `createManualGenerator`'s allocation-type prelude.
      for (InstanceKey ik :
          excludeClientOnlyKeys(
              builder.getPointerAnalysis().getPointsToSet(source.getPointerKey()))) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null && FitDataGenerator.describes(asin.concreteType().getReference()))
          return new FitDataGenerator(asin.getNode(), asin);
      }
      // Unreachable by construction: the source is the unpack call's own result variable, and the
      // summary allocates its result unconditionally, so the set is exactly that allocation. Kept
      // as a throw so a summary change that breaks the invariant surfaces in the caught-exception
      // census (wala/ML#925) rather than as a silent decline.
      throw new IllegalArgumentException(
          "No unpacked-data allocation in the points-to set of: " + describe(source) + ".");
    } else if (isType(calledFunction, DIRECTORY_ITERATOR_IMAGES_TYPE)
        || isType(calledFunction, DIRECTORY_ITERATOR_LABELS_TYPE)) {
      // A batch-tuple position of `flow_from_directory` (wala/ML#830), reached through its own
      // points-to membership when the container chase cannot resolve the tuple (a wrapper-plumbed
      // or attribute-stored batch). The per-position provider anchors on the allocating `do()`
      // node, recovered from the marker allocation itself. This is the source-based half of the
      // tandem-registration rule; the manual half is `createManualGenerator`'s allocation-type
      // prelude.
      int index =
          isType(calledFunction, DIRECTORY_ITERATOR_IMAGES_TYPE)
              ? FlowFromDirectoryGenerator.IMAGES_INDEX
              : FlowFromDirectoryGenerator.LABELS_INDEX;
      for (InstanceKey ik :
          excludeClientOnlyKeys(
              builder.getPointerAnalysis().getPointsToSet(source.getPointerKey()))) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null) {
          TypeReference alloc = sanitize(asin.concreteType().getReference());
          if (alloc.equals(DIRECTORY_ITERATOR_IMAGES_TYPE)
              || alloc.equals(DIRECTORY_ITERATOR_LABELS_TYPE))
            return TensorGenerator.batchTupleElementGenerator(
                builder, source, asin.getNode(), index);
        }
      }
      throw new IllegalArgumentException(
          "No batch-tuple marker allocation in the points-to set of: " + describe(source) + ".");
    } else if (isType(calledFunction, DATASET_RANDOM_TYPE))
      return new DatasetRandomGenerator(source);
    else if (isType(calledFunction, DATASET_FROM_GENERATOR_TYPE))
      return new DatasetFromGeneratorGenerator(source);
    else if (isType(calledFunction, DATASET_ZIP_TYPE)) return new DatasetZipGenerator(source);
    else if (isType(calledFunction, DATASET_CHOOSE_FROM_DATASETS_TYPE))
      return new DatasetChooseFromDatasetsGenerator(source);
    else if (isType(calledFunction, DATASET_SAMPLE_FROM_DATASETS_TYPE))
      return new DatasetSampleFromDatasetsGenerator(source);
    else if (isType(calledFunction, DATASET_SKIP_TYPE)) return new DatasetSkipGenerator(source);
    else if (isType(calledFunction, DATASET_SHARD_TYPE)) return new DatasetShardGenerator(source);
    // A take counts the elements it keeps (wala/ML#1216).
    else if (isType(calledFunction, DATASET_TAKE_TYPE)) return new DatasetTakeGenerator(source);
    // A filter keeps an uncounted number of its receiver's elements (wala/ML#1237).
    else if (isType(calledFunction, DATASET_FILTER_TYPE)) return new DatasetFilterGenerator(source);
    // The element of `flat_map` and `interleave` is any element of the datasets their function
    // returns, and that of `group_by_window` any element of the datasets its `reduce_func` returns
    // (wala/ML#1214).
    else if (isType(calledFunction, DATASET_FLAT_MAP_TYPE)
        || isType(calledFunction, DATASET_INTERLEAVE_TYPE)
        || isType(calledFunction, DATASET_GROUP_BY_WINDOW_TYPE))
      return new DatasetFlatMapGenerator(source);
    // A row of the receiver's element, so it takes the batch family's per-path reads
    // (wala/ML#1214).
    else if (isType(calledFunction, DATASET_UNBATCH_TYPE))
      return new DatasetUnbatchGenerator(source);
    else if (isType(calledFunction, DATASET_BUCKET_BY_SEQUENCE_LENGTH_TYPE))
      return new DatasetBucketBySequenceLengthGenerator(source);
    // A window of `group_by_window` holds some of the receiver's elements (wala/ML#1214).
    else if (isType(calledFunction, DATASET_GROUP_WINDOW_TYPE))
      return new DatasetGroupWindowGenerator(source);
    // A concatenation's element is either dataset's, so it follows both (wala/ML#1215).
    else if (isType(calledFunction, DATASET_CONCATENATE_TYPE))
      return new DatasetConcatenateGenerator(source);
    else if (isType(calledFunction, DATASET_SHUFFLE_TYPE)
        || isType(calledFunction, DATASET_WINDOW_TYPE)
        || isType(calledFunction, DATASET_MAP_TYPE)
        || isType(calledFunction, DATASET_REPEAT_TYPE)
        || isType(calledFunction, DATASET_PREFETCH_TYPE)
        || isType(calledFunction, DATASET_CACHE_TYPE)
        || isType(calledFunction, DATASET_WITH_OPTIONS_TYPE)
        || isType(calledFunction, DATASET_REDUCE_TYPE)
        || isType(calledFunction, DATASET)) return new DatasetGenerator(source);
    else if (isType(calledFunction, IMAGE_DATA_GENERATOR_FLOW_FROM_DIRECTORY_TYPE))
      return new FlowFromDirectoryGenerator(source);
    else if (isType(calledFunction, READ_DATA_SETS.getDeclaringClass()))
      return new ReadDataSets(source);
    else if (isType(calledFunction, PLACEHOLDER.getDeclaringClass()))
      return new Placeholder(source);
    else if (isTensorArrayRead(calledFunction)) return new TensorArrayRead(source);
    else if (isLookupTableRead(calledFunction)) return new LookupTableRead(source);
    else if (isType(calledFunction, MATMUL.getDeclaringClass())) {
      // The `@` operator reads its operands from the operator rather than from a call, and is no
      // tensor when neither operand is one, as the elementwise operators are not (wala/ML#1418).
      if (source.getPointerKey() instanceof LocalPointerKey product
          && MatMulOperator.isMatMulOperator(
              product.getNode().getDU().getDef(product.getValueNumber()))) {
        if (isBinopWithoutTensorOperand(source, builder, visited))
          throw new IllegalArgumentException(
              "Matrix product with no tensor operand: " + describe(source) + ".");
        return new MatMulOperator(source);
      }
      return new MatMul(source);
    } else if (isType(calledFunction, SIGMOID.getDeclaringClass())) return new Sigmoid(source);
    else if (isType(calledFunction, EXP.getDeclaringClass())) return new Exp(source);
    else if (isType(calledFunction, RSQRT.getDeclaringClass())) return new Rsqrt(source);
    else if (isType(calledFunction, TRANSPOSE.getDeclaringClass())) return new Transpose(source);
    else if (isType(calledFunction, TILE.getDeclaringClass())) return new Tile(source);
    else if (isType(calledFunction, EMBEDDING_LOOKUP.getDeclaringClass()))
      return new EmbeddingLookup(source);
    else if (isType(calledFunction, SQUEEZE.getDeclaringClass())) return new Squeeze(source);
    else if (isType(calledFunction, RNN_STEP.getDeclaringClass())) return new RnnStep(source);
    else if (isType(calledFunction, RNN_SEQUENCE.getDeclaringClass()))
      return new RnnSequence(source);
    else if (isType(calledFunction, RNN_CELL_STEP.getDeclaringClass()))
      // A built-in cell's step is the `Dense` transformation of the step input by the cell's
      // `units`, which the op takes as its first argument, where `DenseCall` reads the layer.
      return new DenseCall(source);
    else if (isType(calledFunction, REVERSE_SEQUENCE.getDeclaringClass()))
      return new ReverseSequence(source);
    else if (isType(calledFunction, SPLIT.getDeclaringClass())) return new Split(source);
    else if (isType(calledFunction, UNSTACK.getDeclaringClass())) return new Unstack(source);
    else if (isType(calledFunction, MAP_FN_ELEMENT.getDeclaringClass()))
      return new MapFnElement(source);
    else if (isType(calledFunction, SQUARE.getDeclaringClass())) return new Square(source);
    else if (isType(calledFunction, EINSUM.getDeclaringClass())) return new Einsum(source);
    else if (isType(calledFunction, RELU.getDeclaringClass())) return new Relu(source);
    else if (isType(calledFunction, CAST.getDeclaringClass())) return new Cast(source);
    else if (isType(calledFunction, TensorFlowTypes.NUMPY_FUNCTION.getDeclaringClass()))
      return new NumpyFunction(source);
    else if (isType(calledFunction, TensorFlowTypes.PY_FUNCTION.getDeclaringClass()))
      return new PyFunction(source);
    else if (isType(calledFunction, TensorFlowTypes.READ_FILE.getDeclaringClass()))
      return new ReadFile(source);
    else if (isType(calledFunction, TensorFlowTypes.DECODE_JPEG.getDeclaringClass()))
      return new DecodeJpeg(source);
    else if (isType(calledFunction, EXPAND_DIMS.getDeclaringClass())) return new ExpandDims(source);
    else if (isType(calledFunction, REPEAT.getDeclaringClass())) return new Repeat(source);
    else if (isType(calledFunction, CLIP_BY_VALUE.getDeclaringClass()))
      return new ClipByValue(source);
    else if (isType(calledFunction, CONCAT.getDeclaringClass())) return new Concat(source);
    else if (isType(calledFunction, ABS.getDeclaringClass())) return new Abs(source);
    else if (isType(calledFunction, SQRT.getDeclaringClass())) return new Sqrt(source);
    else if (isType(calledFunction, SIN.getDeclaringClass())) return new Sin(source);
    else if (isType(calledFunction, COS.getDeclaringClass())) return new Cos(source);
    else if (isType(calledFunction, GRADIENT.getDeclaringClass())) return new Gradient(source);
    else if (isType(calledFunction, SOFTMAX.getDeclaringClass())) return new Softmax(source);
    else if (isType(calledFunction, CONV2D_CALL.getDeclaringClass())) return new Conv2DCall(source);
    else if (isType(calledFunction, KERAS_APPLICATION_CALL.getDeclaringClass()))
      // Registered in tandem with the manual arm in `createManualGenerator` (wala/ML#896).
      return new KerasApplicationCall(source);
    else if (isType(calledFunction, CONV1D_CALL.getDeclaringClass())) return new Conv1DCall(source);
    else if (isType(calledFunction, DENSE_CALL.getDeclaringClass())) return new DenseCall(source);
    else if (isType(calledFunction, SPARSE_CATEGORICAL_CROSSENTROPY_CALL.getDeclaringClass()))
      return new SparseCategoricalCrossentropyCall(source);
    else if (isType(calledFunction, ADD_WEIGHT.getDeclaringClass())
        || isType(calledFunction, MODEL_ADD_WEIGHT.getDeclaringClass()))
      // Registered in tandem with the manual arm in `createManualGenerator` (wala/ML#938).
      return new AddWeight(source);
    else if (isType(calledFunction, TensorFlowTypes.EMBEDDING_WEIGHT.getDeclaringClass()))
      return new EmbeddingWeight(source);
    else if (isType(calledFunction, MODEL_CALL.getDeclaringClass())) return new ModelCall(source);
    else if (isType(calledFunction, FLATTEN_LAYER_CALL.getDeclaringClass()))
      return new FlattenCall(source);
    else if (isShapePreservingLayerCall(calledFunction))
      return new ShapePreservingLayerCall(source);
    else if (isPooling2DLayerCall(calledFunction)) return new Pooling2DCall(source);
    else if (isType(calledFunction, CONV2D_TRANSPOSE_CALL.getDeclaringClass()))
      return new Conv2DTransposeCall(source);
    else if (isType(calledFunction, ZERO_PADDING_2D_CALL.getDeclaringClass()))
      return new ZeroPadding2DCall(source);
    else if (isType(calledFunction, GLOBAL_MAX_POOLING_1D_CALL.getDeclaringClass()))
      return new GlobalMaxPoolingCall(source, GlobalMaxPoolingCall.INPUT_RANK_1D);
    else if (isType(calledFunction, GLOBAL_MAX_POOLING_2D_CALL.getDeclaringClass()))
      return new GlobalMaxPoolingCall(source, GlobalMaxPoolingCall.INPUT_RANK_2D);
    else if (isRecurrentLayerCall(calledFunction)) return new RecurrentLayerCall(source);
    else if (isType(calledFunction, BIDIRECTIONAL_LAYER_CALL.getDeclaringClass()))
      return new BidirectionalCall(source);
    else if (isType(calledFunction, CONCATENATE_LAYER_CALL.getDeclaringClass()))
      return new ConcatenateCall(source);
    else if (isType(calledFunction, KERAS_CONCATENATE.getDeclaringClass()))
      return new KerasConcatenate(source);
    else if (isType(calledFunction, GLOBAL_AVERAGE_POOLING_1D_CALL.getDeclaringClass()))
      return new GlobalAveragePooling1DCall(source);
    else if (isType(calledFunction, EMBEDDING_LAYER_CALL.getDeclaringClass()))
      return new EmbeddingCall(source);
    else if (isType(calledFunction, SLICE_BUILTIN)) return new SliceBuiltinOperation(source);
    else {
      if (source.getPointerKey() instanceof ReturnValueKey) {
        // A pruned return's local must not decide the dispatch: when the callee node's guard
        // folds (a per-call-site context makes the compared parameter a points-to singleton),
        // only the feasible returns' predecessors are candidates (wala/ML#746). The historical
        // first-match walk over all predecessors picked an arbitrary arm.
        CGNode calleeOfReturn = ((ReturnValueKey) source.getPointerKey()).getNode();
        Set<Integer> feasibleReturns =
            TensorGenerator.computeFeasibleReturnValueNumbers(
                builder, calleeOfReturn, Collections.emptyMap());
        Graph<PointsToSetVariable> assignmentGraph =
            builder.getPropagationSystem().getAssignmentGraph();
        // A return value is any of its feasible returns at run time, and a returned local the arms
        // of a conditional define is any of its creators, so the generator is the join of every
        // creator's (wala/ML#1009). Returning the first predecessor with a generator, resolved from
        // the first creator the walk reached, typed a function with several `return`s as whichever
        // the walk reached first, and a returned φ as whichever arm it visited first: for the
        // comprehension element `dynamic[i] if s is None else s` that was the Python integer arm,
        // which has no generator, so the value read nothing.
        List<TensorGenerator> returned = new ArrayList<>();
        // The dtypes each part's creator cannot bring where it reaches the return (wala/ML#1443).
        List<Set<DType>> exclusions = new ArrayList<>();
        for (Iterator<PointsToSetVariable> it =
                assignmentPredecessors(builder, assignmentGraph, source);
            it.hasNext(); ) {
          PointsToSetVariable pred = it.next();
          if (feasibleReturns != null
              && pred.getPointerKey() instanceof LocalPointerKey
              && ((LocalPointerKey) pred.getPointerKey()).getNode().equals(calleeOfReturn)
              && !feasibleReturns.contains(
                  ((LocalPointerKey) pred.getPointerKey()).getValueNumber())) continue;
          Map<PointsToSetVariable, Set<DType>> excludingCreators =
              findCreatorsExcluding(pred, builder);
          Set<PointsToSetVariable> creators = excludingCreators.keySet();
          LOGGER.fine(
              () ->
                  "Returned value "
                      + describe(pred)
                      + " of "
                      + describe(calleeOfReturn)
                      + " has "
                      + creators.size()
                      + " creator(s).");
          for (PointsToSetVariable creator : creators) {
            String outcome;
            try {
              TensorGenerator gen = getGenerator(creator, builder, visited);
              if (gen != null) {
                returned.add(gen);
                exclusions.add(excludingCreators.get(creator));
              }
              outcome = gen == null ? "no generator" : gen.getClass().getSimpleName();
            } catch (IllegalArgumentException ex) {
              // A creator with no generator contributes nothing; the others still decide.
              outcome = "unknown call";
            }
            String outcomeF = outcome;
            LOGGER.fine(() -> "  creator " + describe(creator) + ": " + outcomeF + ".");
          }
        }
        LOGGER.fine(
            () ->
                "Return value of "
                    + describe(calleeOfReturn)
                    + ": "
                    + returned.size()
                    + " creator generator(s).");
        boolean excluding = exclusions.stream().anyMatch(e -> !e.isEmpty());
        if (returned.size() == 1 && !excluding) return returned.get(0);
        if (returned.size() > 1 || excluding) return new CreatorJoin(source, returned, exclusions);
      }
      // Fallback for `read_data`-pattern XML classes (#437, #380): when the
      // dispatch chain above has no entry, check whether the call's
      // function-object came from a `PythonPropertyRead` whose member-name
      // matches the parent class of an `Ltensorflow/.../<name>/read_data`
      // trampoline. If so, classify as a generic ⊤-shape / UNKNOWN-dtype
      // tensor source — restoring pre-branch-267 identification semantics
      // for ops not yet ported to dedicated `TensorGenerator` subclasses.
      // Specific dispatch entries are checked first; this only fires when
      // nothing in the table matched.
      //
      // The trampolines searched are restricted to the `Ltensorflow/` namespace
      // so that `np.argmax(...)` and similar non-TF property reads aren't
      // misclassified even if a future numpy.xml ever introduces an
      // `argmax` class. All candidate constant-string member-names from the
      // points-to set are checked, not just the first, to avoid
      // iteration-order-dependent behavior on multi-candidate sites.
      //
      // That restricts the trampoline, not the callee: the match is by member name alone, so a
      // callee another library's summary models, such as `tf_sparse.eye`, would match `tf.eye`'s
      // trampoline. The callee must therefore be in a tensor-library namespace too
      // (wala/ML#1053), or unresolved: a `tf` the program imports through its own module reaches
      // its call as a generic code body, with no other library's summary behind it, and before
      // this restriction the fallback was all that typed it (wala/ML#1456).
      if (isInTensorLibrary(calledFunction) || calledFunction.equals(PythonTypes.CodeBody))
        for (String propertyName : getPropertyReadMemberNames(source, builder)) {
          if (!getTensorflowReadDataPropertyNames(builder).contains(propertyName)) continue;
          final String capturedName = propertyName;
          final TypeReference capturedFunction = calledFunction;
          LOGGER.fine(
              () ->
                  "TensorGeneratorFactory: dispatching `."
                      + capturedName
                      + "(...)` (calledFunction="
                      + capturedFunction
                      + ") via `read_data`-pattern trampoline-class lookup;"
                      + " no dispatch-table entry — falling back to generic ⊤-shape /"
                      + " UNKNOWN-dtype tensor source.");
          return new ReadDataFallback(source);
        }
      throw new IllegalArgumentException(
          "Unknown call: " + calledFunction + " for source: " + describe(source) + ".");
    }
  }

  /**
   * Returns the set of constant-string member-names that the call's function-object could resolve
   * to via a {@link PythonPropertyRead}. Empty if the call's function-object isn't a property read
   * or no constant strings are in the member-ref points-to set.
   *
   * <p>Used by the `read_data`-pattern fallback to walk back from a call site to the property-read
   * that resolved its function object. Returns all candidate names rather than just the first, so
   * downstream predicate checks are not iteration-order-dependent on multi-candidate sites.
   */
  private static Set<String> getPropertyReadMemberNames(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    PointerKey k = source.getPointerKey();
    if (!(k instanceof LocalPointerKey)) return Collections.emptySet();
    LocalPointerKey lpk = (LocalPointerKey) k;
    CGNode node = lpk.getNode();
    SSAInstruction def = node.getDU().getDef(lpk.getValueNumber());
    if (!(def instanceof SSAAbstractInvokeInstruction)) return Collections.emptySet();
    SSAAbstractInvokeInstruction call = (SSAAbstractInvokeInstruction) def;
    if (call.getNumberOfUses() == 0) return Collections.emptySet();
    SSAInstruction funcDef = node.getDU().getDef(call.getUse(0));
    if (!(funcDef instanceof PythonPropertyRead)) return Collections.emptySet();
    PythonPropertyRead funcRead = (PythonPropertyRead) funcDef;
    PointerKey memberKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, funcRead.getMemberRef());
    Set<String> names = HashSetFactory.make();
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey))) {
      if (!(ik instanceof ConstantKey)) continue;
      Object value = ((ConstantKey<?>) ik).getValue();
      if (value instanceof String) names.add((String) value);
    }
    return names;
  }

  /**
   * Per-{@link IClassHierarchy} memoized cache of property names whose {@code read_data} trampoline
   * classes exist in the {@code Ltensorflow/} namespace. Computed once per analysis builder via a
   * single class-hierarchy scan and reused thereafter so the {@code read_data}-pattern fallback's
   * predicate check is O(1) per call instead of O(|CHA|).
   */
  private static final WeakHashMap<IClassHierarchy, Set<String>>
      TENSORFLOW_READ_DATA_PROPERTY_NAMES_CACHE = new WeakHashMap<>();

  /**
   * Returns the set of property names whose {@code Ltensorflow/.../<name>/read_data} trampoline
   * class exists in the given {@link PropagationCallGraphBuilder}'s class hierarchy.
   *
   * <p>XML-registered helper methods like {@code read_data} get transformed by {@link
   * com.ibm.wala.cast.python.client.PythonAnalysisEngine#addSummaryBypassLogic} into synthetic
   * trampoline classes nested under the parent (per the {@code /class/}-namespace trampoline
   * pattern): {@code <class>.read_data} becomes a new {@code Ltensorflow/.../<class>/read_data}
   * class with a {@code do} method. So a class-hierarchy scan for a {@code read_data} method on the
   * parent class via {@link IClass#getDeclaredMethods()} returns nothing — we have to look for the
   * trampoline class instead.
   *
   * <p>Restricted to the {@code Ltensorflow/} namespace so non-TF property reads (e.g. {@code
   * np.argmax(...)}) aren't misclassified even if a future {@code numpy.xml} introduces a class
   * with the same simple name. Memoized via {@link #TENSORFLOW_READ_DATA_PROPERTY_NAMES_CACHE} to
   * avoid repeating the O(|CHA|) scan on every fallback check.
   */
  private static Set<String> getTensorflowReadDataPropertyNames(
      PropagationCallGraphBuilder builder) {
    IClassHierarchy cha = builder.getClassHierarchy();
    synchronized (TENSORFLOW_READ_DATA_PROPERTY_NAMES_CACHE) {
      Set<String> cached = TENSORFLOW_READ_DATA_PROPERTY_NAMES_CACHE.get(cha);
      if (cached != null) return cached;
    }
    String suffix = "/" + PythonTensorAnalysisEngine.TENSOR_GENERATOR_SYNTHETIC_FUNCTION_NAME;
    Set<String> names = HashSetFactory.make();
    for (IClass cls : cha) {
      String typeName = cls.getName().toString();
      if (!typeName.startsWith("Ltensorflow/")) continue;
      if (!typeName.endsWith(suffix)) continue;
      int suffixStart = typeName.length() - suffix.length();
      int sep = typeName.lastIndexOf('/', suffixStart - 1);
      if (sep < 0) continue;
      names.add(typeName.substring(sep + 1, suffixStart));
    }
    synchronized (TENSORFLOW_READ_DATA_PROPERTY_NAMES_CACHE) {
      TENSORFLOW_READ_DATA_PROPERTY_NAMES_CACHE.put(cha, names);
    }
    return names;
  }

  /**
   * Generic fallback {@link TensorGenerator} for XML-modeled tensor-producing APIs that follow the
   * {@code read_data} pattern but don't have a dedicated subclass yet (per #380). Returns ⊤ shape
   * and {@code UNKNOWN} dtype — the API is identified as a tensor source, but no precise type is
   * claimed.
   *
   * <p>Distinct from {@link Constant}, which inspects the call's value parameter to infer
   * shape/dtype: that inspection can return the input tensor's dimensions rather than the op's
   * actual output dimensions, giving misleading precision for ops where {@code Constant}'s value
   * model doesn't apply. Per-op subclasses with proper precision can replace this fallback as
   * they're added; the fallback is just the safety net during the migration.
   *
   * <p>TODO: remove this class (and its callers in {@link #getGeneratorBody}, plus the helper
   * methods {@link #getPropertyReadMemberNames} and {@link #getTensorflowReadDataPropertyNames})
   * once the {@code read_data} pattern is fully migrated out of {@code tensorflow.xml} — at that
   * point the {@code Ltensorflow/.../<op>/read_data} trampoline classes this fallback keys off
   * disappear from the class hierarchy and the predicate becomes a no-op anyway. Tracked in #380.
   */
  private static final class ReadDataFallback extends TensorGenerator {
    ReadDataFallback(PointsToSetVariable source) {
      super(source);
    }

    @Override
    protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
      return null;
    }

    @Override
    protected int getShapeParameterPosition() {
      return -1;
    }

    @Override
    protected String getShapeParameterName() {
      return null;
    }

    @Override
    protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
      return EnumSet.of(UNKNOWN);
    }

    @Override
    protected int getDTypeParameterPosition() {
      return -1;
    }

    @Override
    protected String getDTypeParameterName() {
      return null;
    }
  }
}
