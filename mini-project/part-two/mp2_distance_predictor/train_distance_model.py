"""
Model structure:
1. Box geometry layer: a fixed Dense layer that is not trained.
   It turns the box [x1, y1, x2, y2] into [width, height, bottom edge y].
   The model does not see the left-right position of the box.
   The same car at the same distance gives the same estimate anywhere in the lane.
2. Normalization layer
3. Hidden layer 1: 64 units, ReLU activation.
4. Hidden layer 2: 32 units, ReLU activation.
5. Output layer: 1 unit, softplus activation.

Data processing:
- Remove frames with no detected car.
- Remove out-of-lane samples (inf distance).
- Remove samples with a distance of 0.
- Remove boxes that are 400 pixels wide or wider. This matches the logic in detect.py.
- Split the data at random. 80% is used for training and 20% for validation.

Training parameters:
- Loss: mean_squared_error
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Up to 2000 epochs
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
EGO_HOOD_MIN_WIDTH = 400

# Rows: x1, y1, x2, y2. Columns: width, height, bottom edge y.
BOX_GEOMETRY = np.array([
	[-1, 0, 0],
	[0, -1, 0],
	[1, 0, 0],
	[0, 1, 1],
], dtype=np.float32)


def report(model, X, y):
	pred = model.predict(X, verbose=0).reshape(-1)
	error = pred - y
	print(f'all: MAE {np.abs(error).mean():.2f} m, mean bias {error.mean():+.2f} m')
	for low, high in [(4, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 90)]:
		sel = (y >= low) & (y < high)
		print(f'  true {low:2d}-{high:2d} m (n={np.sum(sel):3d}): '
			  f'MAE {np.abs(error[sel]).mean():5.2f} m, '
			  f'bias {error[sel].mean():+6.2f} m, '
			  f'max overestimate {error[sel].max():+6.2f} m')


def main():
	keras.utils.set_random_seed(SEED)

	df = pd.read_csv('../dataset/annotations.csv')
	df = df.dropna()
	df = df[np.isfinite(df['distance'])]
	df = df[df['distance'] > 0]

	X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df['bbox']], dtype=np.float32)
	y = df['distance'].values.astype(np.float32)

	keep = (X[:, 2] - X[:, 0]) < EGO_HOOD_MIN_WIDTH
	X, y = X[keep], y[keep]

	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=VAL_FRACTION, random_state=SEED)

	geometry = Dense(BOX_GEOMETRY.shape[1], use_bias=False, trainable=False, name='box_geometry')
	normalizer = Normalization()
	normalizer.adapt(X_train @ BOX_GEOMETRY)

	model = Sequential(
		[
			Input(shape=(4,)),
			geometry,
			normalizer,
			Dense(64, activation='relu'),
			Dense(32, activation='relu'),
			Dense(1, activation='softplus'),
		]
	)
	geometry.set_weights([BOX_GEOMETRY])

	opt = keras.optimizers.Adam(learning_rate=0.001)
	model.compile(loss='mean_squared_error', optimizer=opt)
	modelname = "distance_model"

	early_stopping = EarlyStopping(monitor='val_loss', patience=50, mode='min', restore_best_weights=True)

	model.fit(
		X_train, y_train,
		validation_data=(X_val, y_val),
		epochs=2000, batch_size=64,
		callbacks=[early_stopping], verbose=2)

	model.save(f'{modelname}.h5')

	loaded = load_model(f'{modelname}.h5')
	assert np.allclose(model.predict(X_val, verbose=0), loaded.predict(X_val, verbose=0), atol=1e-3)
	sample_box = np.array([[int(v) for v in X_val[0]]])
	print('simulator-style call:', sample_box.tolist(), '->', float(loaded(sample_box)[0, 0].numpy()),
		  'm, true', float(y_val[0]), 'm')

	print('\nValidation set:')
	report(loaded, X_val, y_val)


if __name__ == '__main__':
	main()
