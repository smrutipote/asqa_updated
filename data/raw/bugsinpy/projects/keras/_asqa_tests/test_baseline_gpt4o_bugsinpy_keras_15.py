import os
import csv
import tempfile
import unittest
import sys
import io
from keras.callbacks import CSVLogger

class TestCSVLogger(unittest.TestCase):
    def setUp(self):
        # Create a temporary file
        self.temp_file = tempfile.NamedTemporaryFile(delete=False, mode='w+', newline='')
        self.temp_file.close()

    def tearDown(self):
        # Remove the temporary file
        if os.path.exists(self.temp_file.name):
            os.remove(self.temp_file.name)

    def test_csvlogger_writes_correctly(self):
        # Initialize CSVLogger with the temp file
        logger = CSVLogger(self.temp_file.name, separator=',')

        # Simulate training begin
        logger.on_train_begin()

        # Simulate epoch end with logs
        logs = {'loss': 0.5, 'accuracy': 0.8}
        logger.on_epoch_end(0, logs)
        logger.on_epoch_end(1, {'loss': 0.4, 'accuracy': 0.85})

        # Close the file to flush
        logger.csv_file.close()

        # Read the file and check contents
        with io.open(self.temp_file.name, 'r', newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Check header keys
        expected_keys = ['epoch', 'loss', 'accuracy']
        self.assertEqual(reader.fieldnames, expected_keys)

        # Check rows
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['epoch'], '0')
        self.assertEqual(rows[0]['loss'], '0.5')
        self.assertEqual(rows[0]['accuracy'], '0.8')
        self.assertEqual(rows[1]['epoch'], '1')
        self.assertEqual(rows[1]['loss'], '0.4')
        self.assertEqual(rows[1]['accuracy'], '0.85')

    def test_csvlogger_append_mode(self):
        # Write initial content
        with io.open(self.temp_file.name, 'w', newline='') as f:
            f.write('epoch,loss,accuracy\n0,0.5,0.8\n')

        # Initialize CSVLogger with append mode
        logger = CSVLogger(self.temp_file.name, separator=',')
        logger.on_train_begin()

        # Append new epoch
        logger.on_epoch_end(1, {'loss': 0.4, 'accuracy': 0.85})
        logger.csv_file.close()

        # Read file and check that header is not duplicated
        with io.open(self.temp_file.name, 'r', newline='') as f:
            lines = f.readlines()

        # Header should appear only once
        self.assertEqual(lines[0].strip(), 'epoch,loss,accuracy')
        self.assertEqual(lines[1].strip(), '0,0.5,0.8')
        self.assertEqual(lines[2].strip(), '1,0.4,0.85')

if __name__ == '__main__':
    unittest.main()
