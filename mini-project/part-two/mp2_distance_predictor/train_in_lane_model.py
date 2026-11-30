"""
Model structure:
1. Box symmetry layers: two fixed Dense layers that are not trained.
   They turn the box [x1, y1, x2, y2] into
   [distance from the box center to the image center line, width, height, bottom edge y].
   The model cannot tell left from right, so it works like mirror augmentation built into the model:
   a car at the same offset on either side always gets the same answer.
2. Normalization layer.
3. Hidden layer 1: 64 units, ReLU activation.
4. Hidden layer 2: 32 units, ReLU activation.
5. Output layer: 1 unit, sigmoid activation.

Data processing:
- Remove frames with no detected car.
- Label samples with a finite distance as 1, meaning in the ego lane.
- Label samples with an inf distance as 0, meaning not in the ego lane.
- Split the data by class ratio. 80% is used for training and 20% for validation.
- Scale augmentation: the dataset has almost no boxes 20-70 pixels wide near the lane boundary,
  which is the 8-25 m range that matters most for following.
  Each sample gets 3 more copies, scaled about the image center by a random factor from 1 to 5.
  The camera looks straight ahead, so this moves the car closer at the same lateral offset,
  and the label stays the same.
  Copies that leave the image or are 400 pixels or wider (the ego hood filter in detect.py) are dropped.
  The training set and the validation set are augmented separately.

Class imbalance:
- After augmentation there are about 14 times more in-lane samples than out-of-lane samples.
- In-lane samples have a weight of 1.
- Out-of-lane samples have a weight of sqrt(in-lane count / out-of-lane count), about 3.8.
- This weight balances two errors: missing an out-of-lane car, and calling an in-lane car out of lane.
- The training set and the validation set use the same weights.

Training parameters:
- Loss: binary_crossentropy
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Up to 1000 epochs
- Early stopping: stop when the validation loss does not improve for 50 epochs,
  and restore the weights with the lowest validation loss
- Random seed: 4. The boundary for boxes 20-70 pixels wide still depends on the seed,
  from about 0.9 to 1.2 times the box width, and the validation loss does not show which is better.
  Seeds 0-4 were compared by replaying recorded simulator runs, where the true boundary is about 0.9-1.0.
  Seed 4 gives about 0.9 at every width; the others are looser at 37-54 pixels.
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

# Rows: x1, y1, x2, y2. Columns: center offset, -center offset, width, height, bottom edge y.
BOX_SIDES = np.array([
	[0.5, -0.5, -1, 0, 0],
	[0, 0, 0, -1, 0],
	[0.5, -0.5, 1, 0, 0],
	[0, 0, 0, 1, 1],
], dtype=np.float32)
BOX_SIDES_BIAS = np.array([-IMAGE_SIZE / 2, IMAGE_SIZE / 2, 0, 0, 0], dtype=np.float32)
# Rows: the columns above after ReLU. Columns: |center offset|, width, height, bottom edge y.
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
		scale = np.exp(rng.uniform(0, np.log(MAX_SCALE), size=(len(X), 1))).astype(np.float32)
		X_scaled = center + scale * (X - center)
		keep = ((X_scaled[:, 0] >= 0) & (X_scaled[:, 2] <= IMAGE_SIZE) & (X_scaled[:, 3] <= IMAGE_SIZE)
				& (X_scaled[:, 2] - X_scaled[:, 0] < EGO_HOOD_MIN_WIDTH))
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
		print(f'{name}: out-of-lane caught {out_caught}/{out_total}, in-lane missed {in_missed}/{in_total}')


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

	early_stopping = EarlyStopping(monitor='val_loss', patience=50, mode='min', restore_best_weights=True)

	model.fit(
		X_train, y_train,
		sample_weight=sample_weights(y_train, out_weight),
		validation_data=(X_val_aug, y_val_aug, sample_weights(y_val_aug, out_weight)),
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
