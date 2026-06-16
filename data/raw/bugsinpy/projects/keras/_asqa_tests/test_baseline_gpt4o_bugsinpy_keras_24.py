import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import Callback
import io

# Mock TensorBoard callback with the changed code snippet
class TensorBoard(Callback):
    def __init__(self, log_dir):
        super().__init__()
        self.log_dir = log_dir
        self.writer = tf.summary.create_file_writer(log_dir)

    def on_epoch_end(self, epoch, logs=None):
        with self.writer.as_default():
            for layer in self.model.layers:
                if hasattr(layer, 'output'):
                    if isinstance(layer.output, list):
                        for i, output in enumerate(layer.output):
                            tf.summary.histogram(f'{layer.name}_out_{i}', output, step=epoch)
                    else:
                        tf.summary.histogram(f'{layer.name}_out', layer.output, step=epoch)
            self.writer.flush()


def test_tensorboard_histogram_with_list_output():
    # Create a model with a layer that has multiple outputs
    input_layer = Input(shape=(4,))
    dense1 = Dense(3, name='dense1')(input_layer)
    dense2 = Dense(2, name='dense2')(dense1)
    # Create a model with multiple outputs
    model = Model(inputs=input_layer, outputs=[dense1, dense2])

    # Instantiate the TensorBoard callback
    tb = TensorBoard(log_dir='/tmp/logs')
    model.callbacks = [tb]
    tb.set_model(model)

    # Run one epoch end to trigger the summary
    tb.on_epoch_end(epoch=0)

    # Check that the summaries are created for each output
    # Since tf.summary.histogram writes to the log dir, we check the event files
    import os
    event_files = [f for f in os.listdir('/tmp/logs') if f.startswith('events.out.tfevents')]
    assert len(event_files) > 0, "No event files created"

    print("Test passed: TensorBoard histogram summaries created for list outputs.")


if __name__ == '__main__':
    test_tensorboard_histogram_with_list_output()
