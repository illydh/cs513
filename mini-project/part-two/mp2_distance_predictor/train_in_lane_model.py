"""
Model structure:
1. Normalization layer.
2. Hidden layer 1: 64 units, ReLU activation.
3. Hidden layer 2: 32 units, ReLU activation.
4. Output layer: 1 unit, sigmoid activation.

Data processing:
- Remove frames with no detected car.
- Label samples with a finite distance as 1, meaning in the ego lane.
- Label samples with an inf distance as 0, meaning not in the ego lane.
- Split the data by class ratio. 80% is used for training and 20% for validation.

Class imbalance:
- There are about 13 times more in-lane samples than out-of-lane samples.
- In-lane samples have a weight of 1.
- Out-of-lane samples have a weight of sqrt(in-lane count / out-of-lane count), about 3.6.
- This weight balances two errors: missing an out-of-lane car, and calling an in-lane car out of lane.
- The training set and the validation set use the same weights.

Training parameters:
- Loss: binary_crossentropy
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Up to 1000 epochs
- Early stopping: stop when the validation loss does not improve for 50 epochs,
  and restore the weights with the lowest validation loss
- Random seed: 0
"""

import ast

import numpy as np
import pandas as pd

import keras
from keras.models import Sequential, load_model
from keras.layers import Dense, Input, Normalization
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

SEED = 0
VAL_FRACTION = 0.2


def sample_weights(labels, out_weight):
	return np.where(labels == 1, 1.0, out_weight)


def report(model, X, y):
	pred_in = model.predict(X, verbose=0).reshape(-1) > 0.5
	true_in = y == 1
	height = X[:, 3] - X[:, 1]
	groups = [
		('far   (h < 15 px) ', height < 15),
		('mid   (15-30 px)  ', (height >= 15) & (height < 30)),
		('close (h >= 30 px)', height >= 30),
		('total             ', height >= 0),
	]
	for name, sel in groups:
		out_total = np.sum(~true_in[sel])
		out_caught = np.sum(~true_in[sel] & ~pred_in[sel])
		in_total = np.sum(true_in[sel])
		in_missed = np.sum(true_in[sel] & ~pred_in[sel])
		print(f'{name}: out-of-lane caught {out_caught}/{out_total}, in-lane missed {in_missed}/{in_total}')


def main():
	keras.utils.set_random_seed(SEED)

	df = pd.read_csv('../dataset/annotations.csv')
	df = df.dropna()

	X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df['bbox']], dtype=np.float32)
	y = np.isfinite(df['distance']).values.astype(np.float32)

	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=VAL_FRACTION, stratify=y, random_state=SEED)

	n_in = np.sum(y_train == 1)
	n_out = np.sum(y_train == 0)
	out_weight = np.sqrt(n_in / n_out)
	print(f'in-lane {n_in}, out-of-lane {n_out}, out-of-lane weight {out_weight:.2f}')

	normalizer = Normalization()
	normalizer.adapt(X_train)

	model = Sequential(
		[
			Input(shape=(4,)),
			normalizer,
			Dense(64, activation='relu'),
			Dense(32, activation='relu'),
			Dense(1, activation='sigmoid'),
		]
	)

	opt = keras.optimizers.Adam(learning_rate=0.001)
	model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
	modelname = "in_lane_model"

	early_stopping = EarlyStopping(monitor='val_loss', patience=50, mode='min', restore_best_weights=True)

	model.fit(
		X_train, y_train,
		sample_weight=sample_weights(y_train, out_weight),
		validation_data=(X_val, y_val, sample_weights(y_val, out_weight)),
		epochs=1000, batch_size=64,
		callbacks=[early_stopping], verbose=2)

	model.save(f'{modelname}.h5')

	loaded = load_model(f'{modelname}.h5')
	assert np.allclose(model.predict(X_val, verbose=0), loaded.predict(X_val, verbose=0), atol=1e-5)
	sample_box = np.array([[int(v) for v in X_val[0]]])
	print('simulator-style call:', sample_box.tolist(), '->', float(loaded(sample_box)[0, 0].numpy()))

	print('\nValidation set:')
	report(loaded, X_val, y_val)


if __name__ == '__main__':
	main()
