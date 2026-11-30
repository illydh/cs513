"""
Structure:
1. Two fixed layers, not trained: box -> [distance from box center to image center line, width, height, bottom edge y].
2. Normalization layer
3. Dense, 64 units, ReLU
4. Dense, 32 units, ReLU
5. Dense, 1 unit, sigmoid
"""

import ast

import numpy as np
import pandas as pd

import keras
from keras.models import Sequential, load_model
from keras.layers import Dense, Input, Normalization
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

SEED = 4
VAL_FRACTION = 0.2
IMAGE_SIZE = 600
EGO_HOOD_MIN_WIDTH = 400
SCALE_COPIES = 3
MAX_SCALE = 5.0

BOX_SIDES = np.array([
	[0.5, -0.5, -1, 0, 0],
	[0, 0, 0, -1, 0],
	[0.5, -0.5, 1, 0, 0],
	[0, 0, 0, 1, 1],
], dtype=np.float32)
BOX_SIDES_BIAS = np.array([-IMAGE_SIZE / 2, IMAGE_SIZE / 2, 0, 0, 0], dtype=np.float32)
BOX_FOLD = np.array([
	[1, 0, 0, 0],
	[1, 0, 0, 0],
	[0, 1, 0, 0],
	[0, 0, 1, 0],
	[0, 0, 0, 1],
], dtype=np.float32)


def box_features(X):
	return np.maximum(X @ BOX_SIDES + BOX_SIDES_BIAS, 0) @ BOX_FOLD


def add_scaled_copies(X, y, rng):
	center = IMAGE_SIZE / 2
	X_all, y_all = [X], [y]
	for _ in range(SCALE_COPIES):
		scale = np.exp(
			rng.uniform(0, np.log(MAX_SCALE), size=(len(X), 1))
		).astype(np.float32)
		X_scaled = center + scale * (X - center)
		keep = (
			(X_scaled[:, 0] >= 0)
			& (X_scaled[:, 2] <= IMAGE_SIZE)
			& (X_scaled[:, 3] <= IMAGE_SIZE)
			& (X_scaled[:, 2] - X_scaled[:, 0] < EGO_HOOD_MIN_WIDTH)
		)
		X_all.append(X_scaled[keep])
		y_all.append(y[keep])
	return np.concatenate(X_all), np.concatenate(y_all)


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
		print(
			f'{name}: out-of-lane caught {out_caught}/{out_total}, '
			f'in-lane missed {in_missed}/{in_total}'
		)


def main():
	keras.utils.set_random_seed(SEED)

	df = pd.read_csv('../dataset/annotations.csv')
	df = df.dropna()

	X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df['bbox']], dtype=np.float32)
	y = np.isfinite(df['distance']).values.astype(np.float32)

	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=VAL_FRACTION, stratify=y, random_state=SEED)
	rng = np.random.default_rng(SEED)
	X_train, y_train = add_scaled_copies(X_train, y_train, rng)
	X_val_aug, y_val_aug = add_scaled_copies(X_val, y_val, rng)

	n_in = np.sum(y_train == 1)
	n_out = np.sum(y_train == 0)
	out_weight = np.sqrt(n_in / n_out)
	print(f'in-lane {n_in}, out-of-lane {n_out}, out-of-lane weight {out_weight:.2f}')

	sides = Dense(BOX_SIDES.shape[1], activation='relu', trainable=False, name='box_sides')
	fold = Dense(BOX_FOLD.shape[1], use_bias=False, trainable=False, name='box_fold')
	normalizer = Normalization()
	normalizer.adapt(box_features(X_train))

	model = Sequential(
		[
			Input(shape=(4,)),
			sides,
			fold,
			normalizer,
			Dense(64, activation='relu'),
			Dense(32, activation='relu'),
			Dense(1, activation='sigmoid'),
		]
	)
	sides.set_weights([BOX_SIDES, BOX_SIDES_BIAS])
	fold.set_weights([BOX_FOLD])

	opt = keras.optimizers.Adam(learning_rate=0.001)
	model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
	modelname = "in_lane_model"

	early_stopping = EarlyStopping(
		monitor='val_loss', patience=50, mode='min', restore_best_weights=True
	)

	model.fit(
		X_train, y_train,
		sample_weight=sample_weights(y_train, out_weight),
		validation_data=(X_val_aug, y_val_aug, sample_weights(y_val_aug, out_weight)),
		epochs=1000, batch_size=64,
		callbacks=[early_stopping], verbose=2)

	model.save(f'{modelname}.h5')

	loaded = load_model(f'{modelname}.h5')
	assert np.allclose(
		model.predict(X_val, verbose=0),
		loaded.predict(X_val, verbose=0),
		atol=1e-5,
	)
	sample_box = np.array([[int(v) for v in X_val[0]]])
	print(
		'simulator-style call:',
		sample_box.tolist(),
		'->',
		float(loaded(sample_box)[0, 0].numpy()),
	)

	print('\nValidation set:')
	report(loaded, X_val, y_val)


if __name__ == '__main__':
	main()
