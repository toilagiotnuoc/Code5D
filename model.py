"""DS-CNN (Zhang và cs., 2017) cho đầu vào log-mel (198 khung x 40 mel)."""
import config as C


def build_dscnn(input_shape, n_classes, ch=64, n_ds=4):
    import tensorflow as tf
    from tensorflow.keras import layers as L
    x_in = L.Input(shape=input_shape)                  # (T, n_mels, 1)
    x = L.Conv2D(ch, (10, 4), strides=(2, 2), padding="same", use_bias=False)(x_in)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    for _ in range(n_ds):                              # khối tách biệt theo chiều sâu
        x = L.DepthwiseConv2D((3, 3), padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.Conv2D(ch, (1, 1), use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(n_classes)(x)
    m = tf.keras.Model(x_in, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(C.LR),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
    return m
